import gc
import os

import pytest
import torch
from transformers import AutoModelForCausalLM

from infer.config import ModelConfig
from infer.loader import load_model, load_tokenizer, resolve_model_dir

PROMPTS = [
    "The capital of France is Paris. The capital of Germany is",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "Explain in one sentence why the sky is blue.",
]
GREEDY_TOKENS = 40


@pytest.fixture(scope="session")
def model_dir():
    return resolve_model_dir(os.environ.get("ENGINE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))


@pytest.fixture(scope="session")
def tokenizer(model_dir):
    return load_tokenizer(model_dir)


@pytest.fixture(scope="session")
def prompt_ids(tokenizer):
    return [tokenizer(p).input_ids for p in PROMPTS]


@pytest.fixture(scope="session")
def hf_reference(model_dir, prompt_ids):
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    greedy = dict(
        do_sample=False,
        max_new_tokens=GREEDY_TOKENS,
        eos_token_id=list(ModelConfig.from_dir(model_dir).eos_token_ids),
        pad_token_id=hf.config.eos_token_id,
    )
    reference = {"logits": [], "greedy": [], "greedy_penalized": []}
    with torch.inference_mode():
        for ids in prompt_ids:
            ids = torch.tensor([ids])
            reference["logits"].append(hf(ids).logits[0])
            for key, penalty in [("greedy", 1.0), ("greedy_penalized", 1.1)]:
                out = hf.generate(ids, repetition_penalty=penalty, **greedy)
                reference[key].append(out[0, ids.shape[1] :].tolist())
    # Free HF before our model loads: two fp32 copies at once is ~4 GB.
    del hf
    gc.collect()
    return reference


@pytest.fixture(scope="session")
def model(model_dir, hf_reference):
    return load_model(model_dir)
