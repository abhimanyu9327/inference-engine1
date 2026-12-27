import pytest

from infer.generate import generate
from infer.sampling import SamplingParams


@pytest.mark.parametrize("key, penalty", [("greedy", 1.0), ("greedy_penalized", 1.1)])
def test_greedy_matches_hf_generate(model, tokenizer, hf_reference, prompt_ids, key, penalty):
    for ids, expected in zip(prompt_ids, hf_reference[key], strict=True):
        params = SamplingParams(temperature=0, repetition_penalty=penalty, max_tokens=len(expected))
        assert generate(model, tokenizer, ids, params).token_ids == expected


def test_no_cache_matches_cache(model, tokenizer, prompt_ids):
    params = SamplingParams(temperature=0, max_tokens=12)
    cached = generate(model, tokenizer, prompt_ids[0], params)
    uncached = generate(model, tokenizer, prompt_ids[0], params, use_cache=False)
    assert cached.token_ids == uncached.token_ids


def test_stops_at_eos(model, tokenizer):
    messages = [{"role": "user", "content": "Reply with only the word yes."}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=False
    )
    result = generate(model, tokenizer, ids, SamplingParams(temperature=0, max_tokens=20))
    assert result.finish_reason == "stop"
    assert result.token_ids[-1] in model.config.eos_token_ids


def test_stop_string_cuts_text(model, tokenizer):
    ids = tokenizer("Count: 1, 2, 3, 4, 5,").input_ids
    params = SamplingParams(temperature=0, max_tokens=30, stop=("8",))
    result = generate(model, tokenizer, ids, params)
    assert result.finish_reason == "stop"
    assert result.text.endswith("7, ")


def test_empty_prompt_is_rejected(model, tokenizer):
    with pytest.raises(ValueError):
        generate(model, tokenizer, [], SamplingParams())
