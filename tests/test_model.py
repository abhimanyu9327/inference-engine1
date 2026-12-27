import torch
from transformers import Qwen2Config
from transformers.models.qwen2 import modeling_qwen2

from infer.kv_cache import KVCache
from infer.model import RMSNorm, apply_rope, rope_cos_sin


def test_rmsnorm_matches_hf():
    torch.manual_seed(0)
    x = torch.randn(5, 64)
    ours, ref = RMSNorm(64, 1e-6), modeling_qwen2.Qwen2RMSNorm(64, 1e-6)
    ours.weight.data = ref.weight.data = torch.randn(64)
    torch.testing.assert_close(ours(x), ref(x))


def test_rope_matches_hf():
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_dim, theta = 14, 2, 64, 1e6
    positions = torch.tensor([0, 1, 7, 300, 5000])
    q = torch.randn(len(positions), num_heads, head_dim)
    k = torch.randn(len(positions), num_kv_heads, head_dim)

    cos, sin = rope_cos_sin(positions, head_dim, theta, q.dtype)
    config = Qwen2Config(
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        rope_parameters={"rope_type": "default", "rope_theta": theta},
    )
    ref_cos, ref_sin = modeling_qwen2.Qwen2RotaryEmbedding(config)(q, positions[None])
    # HF works on [batch, heads, seq, head_dim]; ours is [seq, heads, head_dim].
    ref_q, ref_k = modeling_qwen2.apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], ref_cos, ref_sin
    )
    torch.testing.assert_close(apply_rope(q, cos, sin), ref_q[0].transpose(0, 1))
    torch.testing.assert_close(apply_rope(k, cos, sin), ref_k[0].transpose(0, 1))


@torch.inference_mode()
def test_logits_match_hf(model, hf_reference, prompt_ids):
    for ids, expected in zip(prompt_ids, hf_reference["logits"], strict=True):
        ids = torch.tensor(ids)
        torch.testing.assert_close(
            model(ids, torch.arange(len(ids))), expected, atol=1e-4, rtol=1e-4
        )


@torch.inference_mode()
def test_cached_decode_matches_full_forward(model, prompt_ids):
    ids = torch.tensor(prompt_ids[1])
    full = model(ids, torch.arange(len(ids)))

    # Prefill part of the prompt, then feed the rest one token at a time, like generation does.
    cache = KVCache(model.config, len(ids), torch.float32, ids.device)
    split = 6
    rows = [model(ids[:split], torch.arange(split), cache=cache)]
    for pos in range(split, len(ids)):
        rows.append(model(ids[pos : pos + 1], torch.tensor([pos]), cache=cache))
    torch.testing.assert_close(torch.cat(rows), full, atol=1e-4, rtol=1e-4)
