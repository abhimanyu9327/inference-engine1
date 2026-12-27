import torch
from torch import Tensor

from infer.config import ModelConfig


class KVCache:
    def __init__(self, config: ModelConfig, max_len: int, dtype: torch.dtype, device: torch.device):
        shape = (config.num_layers, max_len, config.num_kv_heads, config.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.start = 0
        self.end = 0

    def begin_forward(self, positions: Tensor) -> Tensor:
        # The new tokens must continue the sequence: positions start..end-1, in order.
        self.start, self.end = int(positions[0]), int(positions[-1]) + 1
        if self.end > self.k.shape[1]:
            raise ValueError(f"position {self.end - 1} exceeds cache length {self.k.shape[1]}")
        key_positions = torch.arange(self.end, device=positions.device)
        return key_positions[None, :] <= positions[:, None]

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        self.k[layer, self.start : self.end] = k
        self.v[layer, self.start : self.end] = v
        return self.k[layer, : self.end], self.v[layer, : self.end]
