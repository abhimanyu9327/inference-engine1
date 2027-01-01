import pytest
import torch
from torch import nn

from infer.evaluate import load_wikitext2_test, perplexity
from infer.loader import load_model
from infer.quant import QuantLinear, model_bytes, pack_int4, quantize, quantize_model, unpack_int4


def dequantize_reference(levels, scales, group_size):
    rows = levels.shape[0]
    return (levels.view(rows, -1, group_size).float() * scales[..., None]).view(rows, -1)


def test_int4_pack_roundtrip():
    levels = torch.randint(-7, 8, (6, 16), dtype=torch.int8)
    packed = pack_int4(levels)
    assert packed.dtype == torch.uint8 and packed.shape == (6, 8)
    assert torch.equal(unpack_int4(packed), levels)


def test_quantization_error_within_half_a_step():
    torch.manual_seed(0)
    weight = torch.randn(8, 256)
    for bits in (8, 4):
        levels, scales = quantize(weight, bits, group_size=64)
        restored = dequantize_reference(levels, scales, 64)
        # Rounding to the nearest level can be off by at most half the step between levels.
        step = scales.repeat_interleave(64, dim=1)
        assert ((restored - weight).abs() <= step / 2 + 1e-6).all()


def test_quant_linear_uses_dequantized_weight():
    torch.manual_seed(0)
    linear = nn.Linear(256, 32, bias=True)
    x = torch.randn(5, 256)
    for bits in (8, 4):
        levels, scales = quantize(linear.weight.data, bits, group_size=64)
        restored = dequantize_reference(levels, scales, 64)
        expected = nn.functional.linear(x, restored, linear.bias)
        torch.testing.assert_close(QuantLinear(linear, bits, group_size=64)(x), expected)


@pytest.fixture(scope="module")
def wikitext_ids(tokenizer):
    return tokenizer(load_wikitext2_test()[:12000]).input_ids[:2048]


def test_quantized_models_shrink_and_keep_quality(model, model_dir, wikitext_ids):
    base_ppl = perplexity(model, wikitext_ids, window=512)
    base_bytes = model_bytes(model)
    results = {}
    for bits in (8, 4):
        quantized = quantize_model(load_model(model_dir), bits)
        results[bits] = (model_bytes(quantized), perplexity(quantized, wikitext_ids, window=512))
        del quantized
    assert base_bytes > results[8][0] > results[4][0]
    # Thresholds sit just above the measured values, so a real quality regression fails.
    assert results[8][1] < base_ppl * 1.01
    assert results[4][1] < base_ppl * 1.5
