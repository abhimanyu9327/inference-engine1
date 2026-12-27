from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerBase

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
) -> GenerationOutput:
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token")
    device = model.embed_tokens.weight.device
    generator = make_generator(params.seed)
    tokens = list(prompt_ids)
    output: list[int] = []

    while True:
        # No cache yet: every step runs the whole sequence through the model again.
        input_ids = torch.tensor(tokens, device=device)
        positions = torch.arange(len(tokens), device=device)
        last_row = torch.tensor([len(tokens) - 1], device=device)
        logits = model(input_ids, positions, logits_at=last_row)[0]

        token = sample(logits, params, generator, tokens)
        output.append(token)
        tokens.append(token)

        text = tokenizer.decode(output, skip_special_tokens=True)
        cut = find_stop(text, params.stop)
        if cut >= 0:
            return GenerationOutput(output, text[:cut], "stop")
        if token in model.config.eos_token_ids and not params.ignore_eos:
            return GenerationOutput(output, text, "stop")
        if len(output) == params.max_tokens:
            return GenerationOutput(output, text, "length")
