from collections import deque

import pytest
import torch

from infer.kv_cache import KVCache
from infer.paged import PagedBatch, PagedKVCache, SeqSlice


def make_cache(model, num_blocks=32, block_size=4):
    cache = PagedKVCache(model.config, num_blocks, block_size, torch.float32, torch.device("cpu"))
    # Hand out blocks in a scrambled order, so code that ignores the block table breaks.
    order = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(0)).tolist()
    cache.free_blocks = deque(order)
    return cache


def test_reserve_and_free(model):
    cache = PagedKVCache(model.config, 4, 4, torch.float32, torch.device("cpu"))
    table = []
    cache.reserve(table, 9)
    assert len(table) == 3 and len(cache.free_blocks) == 1
    with pytest.raises(RuntimeError):
        cache.reserve(table, 17)
    assert len(table) == 3 and len(cache.free_blocks) == 1
    cache.free(table)
    assert table == [] and len(cache.free_blocks) == 4


def test_slots_follow_block_table(model):
    cache = PagedKVCache(model.config, 4, 4, torch.float32, torch.device("cpu"))
    assert cache.slots([3, 0], 0, 6).tolist() == [12, 13, 14, 15, 0, 1]


@torch.inference_mode()
def test_paged_matches_contiguous(model, prompt_ids):
    ids = prompt_ids[1]
    contiguous = KVCache(model.config, len(ids), torch.float32, torch.device("cpu"))
    paged = make_cache(model)
    table = []
    split = 6
    for start, end in [(0, split)] + [(p, p + 1) for p in range(split, len(ids))]:
        tokens, positions = torch.tensor(ids[start:end]), torch.arange(start, end)
        expected = model(tokens, positions, cache=contiguous)
        paged.reserve(table, end)
        batch = PagedBatch(paged, [SeqSlice(table, start, end)])
        torch.testing.assert_close(model(tokens, positions, cache=batch), expected)


@torch.inference_mode()
def test_packed_batch_matches_separate_runs(model, prompt_ids):
    a, b = prompt_ids[0], prompt_ids[2]
    cache = make_cache(model)
    table_a, table_b = [], []
    cache.reserve(table_a, len(a) - 1)
    prefill = PagedBatch(cache, [SeqSlice(table_a, 0, len(a) - 1)])
    model(torch.tensor(a[:-1]), torch.arange(len(a) - 1), cache=prefill)

    # One forward pass: the last token of a (decode) followed by all of b (prefill).
    cache.reserve(table_a, len(a))
    cache.reserve(table_b, len(b))
    batch = PagedBatch(cache, [SeqSlice(table_a, len(a) - 1, len(a)), SeqSlice(table_b, 0, len(b))])
    ids = torch.tensor([a[-1]] + b)
    positions = torch.tensor([len(a) - 1] + list(range(len(b))))
    packed = model(ids, positions, logits_at=torch.tensor([0, len(b)]), cache=batch)

    alone_a = model(torch.tensor(a), torch.arange(len(a)))[-1]
    alone_b = model(torch.tensor(b), torch.arange(len(b)))[-1]
    torch.testing.assert_close(packed, torch.stack([alone_a, alone_b]), atol=1e-4, rtol=1e-4)
