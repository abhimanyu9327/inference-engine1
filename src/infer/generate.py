from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

from infer.kv_cache import KVCache
from infer.model import Transformer
from infer.sampling import SamplingParams, make_generator, sample


@dataclass
class GenerationOutput:
    token_ids: list[int]
    text: str
    finish_reason: str


def find_stop(text: str, stop: tuple[str, ...]) -> int:
    hits = [i for i in (text.find(s) for s in stop) if i >= 0]
    return min(hits, default=-1)


@torch.inference_mode()
def generate(
    model: Transformer,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    params: SamplingParams,
    use_cache: bool = True,
) -> GenerationOutput:
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token")
    weight = model.embed_tokens.weight
    generator = make_generator(params.seed)
    tokens = list(prompt_ids)
    output: list[int] = []
    cache = None
    if use_cache:
        max_len = len(prompt_ids) + params.max_tokens
        cache = KVCache(model.config, max_len, weight.dtype, weight.device)

    start = 0
    while True:
        # tokens[start:] are the ones the model hasn't seen yet: the whole prompt on the first
        # step, then only the newest token when there is a cache.
        input_ids = torch.tensor(tokens[start:], device=weight.device)
        positions = torch.arange(start, len(tokens), device=weight.device)
        last_row = torch.tensor([len(tokens) - start - 1], device=weight.device)
        logits = model(input_ids, positions, logits_at=last_row, cache=cache)[0]

        token = sample(logits, params, generator, tokens)
        output.append(token)
        tokens.append(token)
        if cache is not None:
            start = len(tokens) - 1

        text = tokenizer.decode(output, skip_special_tokens=True)
        cut = find_stop(text, params.stop)
        if cut >= 0:
            return GenerationOutput(output, text[:cut], "stop")
        if token in model.config.eos_token_ids and not params.ignore_eos:
            return GenerationOutput(output, text, "stop")
        if len(output) == params.max_tokens:
            return GenerationOutput(output, text, "length")
