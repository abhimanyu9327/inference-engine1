from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    max_tokens: int = 64
    stop: tuple[str, ...] = ()
    ignore_eos: bool = False

    def __post_init__(self):
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")


def make_generator(seed: int | None) -> torch.Generator | None:
    return None if seed is None else torch.Generator().manual_seed(seed)


def apply_repetition_penalty(logits: Tensor, token_ids: list[int], penalty: float) -> Tensor:
    if penalty == 1.0:
        return logits
    seen = torch.tensor(token_ids, dtype=torch.long, device=logits.device)
    scores = logits[seen]
    logits = logits.clone()
    # Divide positive scores and multiply negative ones, so both move towards "less likely".
    logits[seen] = torch.where(scores > 0, scores / penalty, scores * penalty)
    return logits


def probs_from_logits(logits: Tensor, params: SamplingParams) -> Tensor:
    logits = logits.float() / params.temperature
    if params.top_k > 0:
        kth_largest = torch.topk(logits, min(params.top_k, logits.shape[-1])).values[-1]
        logits = logits.masked_fill(logits < kth_largest, float("-inf"))
    if params.top_p < 1.0:
        sorted_probs, order = torch.sort(logits.softmax(-1), descending=True)
        # Drop tokens whose higher-ranked neighbours already cover top_p; the top token stays.
        mass_before = sorted_probs.cumsum(-1) - sorted_probs
        logits = logits.index_fill(0, order[mass_before >= params.top_p], float("-inf"))
    return logits.softmax(-1)


def sample(
    logits: Tensor, params: SamplingParams, generator: torch.Generator | None, token_ids: list[int]
) -> int:
    logits = apply_repetition_penalty(logits, token_ids, params.repetition_penalty)
    if params.temperature == 0:
        return int(logits.argmax())
    probs = probs_from_logits(logits.cpu(), params)
    return int(torch.multinomial(probs, 1, generator=generator))
