import pytest
import torch

from infer.engine import Engine
from infer.generate import generate
from infer.paged import PagedKVCache
from infer.sampling import SamplingParams
from infer.scheduler import Scheduler, Sequence

GREEDY = SamplingParams(temperature=0, max_tokens=30)
SAMPLED = SamplingParams(temperature=0.8, top_p=0.9, seed=7, max_tokens=30)
TEXTS = [
    "The capital of France is Paris. The capital of Germany is",
    "List three primary colors:",
    "def add(a, b):",
    "Once upon a time, in a small village by the sea,",
    "Water boils at",
]


@pytest.fixture(scope="module")
def batch_prompts(tokenizer):
    return [tokenizer(t).input_ids for t in TEXTS]


def test_batched_matches_single(model, tokenizer, batch_prompts):
    for params in (GREEDY, SAMPLED):
        singles = [generate(model, tokenizer, ids, params) for ids in batch_prompts]
        engine = Engine(model, tokenizer, num_blocks=128, block_size=16)
        assert engine.generate(batch_prompts, params) == singles
        assert len(engine.cache.free_blocks) == 128


def test_preempted_matches_unpreempted(model, tokenizer, batch_prompts):
    for params in (GREEDY, SAMPLED):
        roomy = Engine(model, tokenizer, num_blocks=128, block_size=4)
        expected = roomy.generate(batch_prompts, params)
        assert roomy.scheduler.num_preemptions == 0

        tight = Engine(model, tokenizer, num_blocks=16, block_size=4)
        assert tight.generate(batch_prompts, params) == expected
        assert tight.scheduler.num_preemptions > 0
        assert len(tight.cache.free_blocks) == 16


def make_scheduler(model, num_blocks, max_num_seqs=8, max_num_batched_tokens=64):
    cache = PagedKVCache(model.config, num_blocks, 4, torch.float32, torch.device("cpu"))
    return Scheduler(cache, max_num_seqs, max_num_batched_tokens)


def add_seqs(scheduler, count, prompt_len=8):
    seqs = [Sequence([1] * prompt_len, SamplingParams(max_tokens=4)) for _ in range(count)]
    for seq in seqs:
        scheduler.add(seq)
    return seqs


def test_admission_limits(model):
    # Each 8-token prompt needs 2 blocks and 8 tokens of budget. Each limit below admits two.
    for limits in [
        dict(num_blocks=5),
        dict(num_blocks=100, max_num_seqs=2),
        dict(num_blocks=100, max_num_batched_tokens=20),
    ]:
        scheduler = make_scheduler(model, **limits)
        seqs = add_seqs(scheduler, 3)
        assert scheduler.schedule() == seqs[:2]
        assert list(scheduler.waiting) == seqs[2:]

    # 20 prompt + 4 new tokens can never fit, so these must be rejected instead of waiting forever.
    with pytest.raises(ValueError):
        add_seqs(make_scheduler(model, num_blocks=2), 1, prompt_len=20)
    with pytest.raises(ValueError):
        add_seqs(make_scheduler(model, num_blocks=100, max_num_batched_tokens=20), 1, prompt_len=20)


def test_newest_sequence_is_preempted(model):
    scheduler = make_scheduler(model, num_blocks=4)
    a, b = add_seqs(scheduler, 2)
    scheduler.schedule()
    # Pretend one step ran: both are cached and got a 9th token, which needs a third block.
    for seq in (a, b):
        seq.num_cached = len(seq.tokens)
        seq.output_ids.append(1)

    assert scheduler.schedule() == [a]
    assert list(scheduler.waiting) == [b]
    assert b.block_table == [] and b.num_cached == 0
