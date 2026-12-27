import pytest
import torch
from transformers import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from infer.sampling import (
    SamplingParams,
    apply_repetition_penalty,
    make_generator,
    probs_from_logits,
    sample,
)


def hf_probs(logits, history, params):
    processors = LogitsProcessorList(
        [
            RepetitionPenaltyLogitsProcessor(params.repetition_penalty),
            TemperatureLogitsWarper(params.temperature),
        ]
    )
    if params.top_k > 0:
        processors.append(TopKLogitsWarper(params.top_k))
    if params.top_p < 1.0:
        processors.append(TopPLogitsWarper(params.top_p))
    return processors(torch.tensor([history]), logits[None].clone())[0].softmax(-1)


@pytest.mark.parametrize(
    "params, use_history",
    [
        (SamplingParams(temperature=0.7), False),
        (SamplingParams(top_k=50), False),
        (SamplingParams(top_p=0.95), False),
        (SamplingParams(repetition_penalty=1.5), True),
        (SamplingParams(temperature=1.3, top_k=100, top_p=0.8, repetition_penalty=1.2), False),
    ],
)
def test_probs_match_hf(hf_reference, prompt_ids, params, use_history):
    logits = hf_reference["logits"][2][-1]
    # The prompt counts as history and has tokens with both positive and negative logits.
    history = prompt_ids[2] if use_history else []
    ours = probs_from_logits(
        apply_repetition_penalty(logits, history, params.repetition_penalty), params
    )
    # Compare log-probs: a wrong probability of 1e-7 is still far below the absolute tolerance.
    torch.testing.assert_close(ours.log(), hf_probs(logits, history, params).log())


def test_same_seed_gives_same_tokens(hf_reference):
    logits, params = hf_reference["logits"][2][-1], SamplingParams(seed=7)

    def draw(seed):
        generator = make_generator(seed)
        return [sample(logits, params, generator, []) for _ in range(20)]

    assert draw(7) == draw(7)
    assert draw(7) != draw(8)


def test_invalid_params_are_rejected():
    for bad in [
        dict(temperature=-0.5),
        dict(top_k=-1),
        dict(top_p=0.0),
        dict(top_p=1.5),
        dict(repetition_penalty=0.0),
        dict(max_tokens=0),
    ]:
        with pytest.raises(ValueError):
            SamplingParams(**bad)
