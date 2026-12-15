import gc
import os

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from infer.loader import load_model, resolve_model_dir

PROMPTS = [
    "The capital of France is Paris. The capital of Germany is",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "Explain in one sentence why the sky is blue.",
]


@pytest.fixture(scope="session")
def model_dir():
    return resolve_model_dir(os.environ.get("ENGINE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))


@pytest.fixture(scope="session")
def prompt_ids(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return [tokenizer(p).input_ids for p in PROMPTS]


@pytest.fixture(scope="session")
def hf_logits(model_dir, prompt_ids):
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    with torch.inference_mode():
        logits = [hf(torch.tensor([ids])).logits[0] for ids in prompt_ids]
    # Free HF before our model loads: two fp32 copies at once is ~4 GB.
    del hf
    gc.collect()
    return logits


@pytest.fixture(scope="session")
def model(model_dir, hf_logits):
    return load_model(model_dir)
