import torch
import torch.nn.functional as F
from torch import Tensor, nn

from infer.model import Transformer

# Symmetric quantization: levels run from -MAX_LEVEL to MAX_LEVEL, so 0.0 stays exactly 0.
MAX_LEVEL = {8: 127, 4: 7}


def quantize(weight: Tensor, bits: int, group_size: int) -> tuple[Tensor, Tensor]:
    """Split each row into groups and give every group its own scale (largest |w| / MAX_LEVEL)."""
    out_features, in_features = weight.shape
    groups = weight.float().view(out_features, in_features // group_size, group_size)
    scales = groups.abs().amax(dim=-1) / MAX_LEVEL[bits]
    # An all-zero group would give scale 0 and divide by zero below.
    scales = scales.clamp(min=1e-8)
    levels = torch.round(groups / scales[..., None]).clamp(-MAX_LEVEL[bits], MAX_LEVEL[bits])
    return levels.to(torch.int8).view(out_features, in_features), scales


def pack_int4(levels: Tensor) -> Tensor:
    # Shift -8..7 to 0..15 and store two values per byte: even columns low, odd columns high.
    unsigned = (levels + 8).to(torch.uint8)
    return unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)


def unpack_int4(packed: Tensor) -> Tensor:
    low = (packed & 0x0F).to(torch.int8) - 8
    high = (packed >> 4).to(torch.int8) - 8
    return torch.stack([low, high], dim=-1).view(packed.shape[0], -1)


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int, group_size: int):
        super().__init__()
        if linear.in_features % group_size != 0:
            raise ValueError(f"in_features {linear.in_features} not divisible by {group_size}")
        self.bits = bits
        self.group_size = group_size
        levels, scales = quantize(linear.weight.data, bits, group_size)
        self.register_buffer("qweight", pack_int4(levels) if bits == 4 else levels)
        self.register_buffer("scales", scales.to(linear.weight.dtype))
        self.bias = linear.bias

    def dequantize(self) -> Tensor:
        levels = unpack_int4(self.qweight) if self.bits == 4 else self.qweight
        out_features = levels.shape[0]
        groups = levels.view(out_features, -1, self.group_size).to(self.scales.dtype)
        return (groups * self.scales[..., None]).view(out_features, -1)

    def forward(self, x: Tensor) -> Tensor:
        # Weights are stored small but rebuilt in full for every matmul: saves memory, not time.
        return F.linear(x, self.dequantize(), self.bias)


def quantize_model(model: Transformer, bits: int, group_size: int = 128) -> Transformer:
    if bits not in MAX_LEVEL:
        raise ValueError(f"bits must be 8 or 4, got {bits}")
    # Only the linear layers inside the decoder blocks; the embedding stays as it is.
    for layer in model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, QuantLinear(child, bits, group_size))
    return model


def model_bytes(model: nn.Module) -> int:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors)
