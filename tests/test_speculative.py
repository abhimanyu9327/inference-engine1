import pytest
import torch
import torch.nn.functional as F

from infer.generate import generate
from infer.loader import load_model
from infer.quant import quantize_model
from infer.sampling import SamplingParams
from infer.speculative import accept_tokens, speculative_generate


def test_accepted_tokens_follow_target_distribution():
    generator = torch.Generator().manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.1, 0.2, 0.3, 0.4])
    trials = 20000
    counts = torch.zeros(4)
    for _ in range(trials):
        proposal = [int(torch.multinomial(q, 1, generator=generator))]
        first = accept_tokens(proposal, q[None], torch.stack([p, p]), generator)[0]
        counts[first] += 1
    # The draft favours token 3, but the output must match the target's p, not q.
    torch.testing.assert_close(counts / trials, p, atol=0.015, rtol=0)


def test_greedy_acceptance_stops_at_first_mismatch():
    def one_hot(i):
        return F.one_hot(torch.tensor(i), 5).float()

    draft = torch.stack([one_hot(1), one_hot(2), one_hot(3)])
    target = torch.stack([one_hot(1), one_hot(2), one_hot(4), one_hot(0)])
    assert accept_tokens([1, 2, 3], draft, target, None) == [1, 2, 4]
    target[2] = one_hot(3)
    assert accept_tokens([1, 2, 3], draft, target, None) == [1, 2, 3, 0]


@pytest.fixture(scope="module")
def int4_draft(model_dir):
    # A cheap stand-in for a smaller model: same vocabulary, slightly different predictions.
    return quantize_model(load_model(model_dir), bits=4)


def test_greedy_speculative_matches_target_only(model, tokenizer, int4_draft, prompt_ids):
    params = SamplingParams(temperature=0, repetition_penalty=1.1, max_tokens=24)
    proposed = accepted = 0
    for ids in prompt_ids:
        expected = generate(model, tokenizer, ids, params)
        for num_draft in (2, 4):
            result = speculative_generate(model, int4_draft, tokenizer, ids, params, num_draft)
            assert (result.token_ids, result.text) == (expected.token_ids, expected.text)
            proposed += result.num_proposed
            accepted += result.num_accepted
    # Some proposals rejected, some accepted: both paths of the loop ran.
    assert 0 < accepted < proposed


def test_identical_draft_accepts_everything(model, tokenizer, prompt_ids):
    params = SamplingParams(temperature=0, max_tokens=20)
    result = speculative_generate(model, model, tokenizer, prompt_ids[0], params, num_draft=4)
    assert result.num_accepted == result.num_proposed
    assert result.token_ids == generate(model, tokenizer, prompt_ids[0], params).token_ids
