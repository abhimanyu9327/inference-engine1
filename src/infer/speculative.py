from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from infer.generate import GenerationOutput, check_stop
from infer.kv_cache import KVCache
from infer.model import Transformer
from infer.sampling import (
    SamplingParams,
    apply_repetition_penalty,
    make_generator,
    probs_from_logits,
)


@dataclass
class SpeculativeOutput(GenerationOutput):
    num_proposed: int
    num_accepted: int


def next_token_probs(logits: Tensor, params: SamplingParams, history: list[int]) -> Tensor:
    logits = apply_repetition_penalty(logits, history, params.repetition_penalty)
    if params.temperature == 0:
        # Greedy as a distribution: all probability on the argmax.
        return F.one_hot(logits.argmax(), logits.shape[-1]).float()
    return probs_from_logits(logits, params)


def draw(probs: Tensor, generator: torch.Generator | None) -> int:
    """Sample one token id from probs (which need not sum to 1)."""
    # Inverse-CDF sampling. torch.multinomial does the same job but over a 152k vocabulary it
    # takes 1-5 ms on the CPU, several times per round.
    cdf = probs.cumsum(0)
    u = torch.rand(1, generator=generator) * cdf[-1]
    # right=True: the first index with cdf > u, so a zero-probability token is never picked.
    return int(torch.searchsorted(cdf, u, right=True))


def accept_tokens(
    proposal: list[int],
    draft_probs: Tensor,
    target_probs: Tensor,
    generator: torch.Generator | None,
) -> list[int]:
    """Keep the longest prefix of the proposal the target agrees with, plus one target token.

    draft_probs has one row per proposed token; target_probs has one more row, for the token
    after the whole proposal. The result is distributed exactly as if the target sampled alone.
    """
    accepted = []
    for i, token in enumerate(proposal):
        # Accept with probability min(1, p/q): always when the target likes the token at least
        # as much as the draft did.
        if torch.rand(1, generator=generator) < target_probs[i, token] / draft_probs[i, token]:
            accepted.append(token)
            continue
        # Rejected: sample from where the target has more probability than the draft.
        residual = (target_probs[i] - draft_probs[i]).clamp(min=0)
        accepted.append(draw(residual, generator))
        return accepted
    # Everything accepted: the target's last row gives one extra token for free.
    accepted.append(draw(target_probs[-1], generator))
    return accepted


def forward(model: Transformer, cache: KVCache, tokens: list[int], num_cached: int, rows: int):
    """Feed the tokens the cache hasn't seen and return logits for the last `rows` of them."""
    device = model.embed_tokens.weight.device
    new = len(tokens) - num_cached
    logits = model(
        torch.tensor(tokens[num_cached:], device=device),
        torch.arange(num_cached, len(tokens), device=device),
        logits_at=torch.arange(new - rows, new, device=device),
        cache=cache,
    )
    return logits.float().cpu()


@torch.inference_mode()
def speculative_generate(
    target: Transformer,
    draft: Transformer,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: list[int],
    params: SamplingParams,
    num_draft: int = 4,
) -> SpeculativeOutput:
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token")
    generator = make_generator(params.seed)
    max_len = len(prompt_ids) + params.max_tokens + num_draft
    caches = []
    for model in (target, draft):
        weight = model.embed_tokens.weight
        caches.append(KVCache(model.config, max_len, weight.dtype, weight.device))
    target_cache, draft_cache = caches
    target_cached = draft_cached = 0
    tokens = list(prompt_ids)
    output: list[int] = []
    num_proposed = num_accepted = 0

    while True:
        # 1. The draft proposes num_draft tokens, one at a time.
        proposal, draft_probs = [], []
        for _ in range(num_draft):
            context = tokens + proposal
            logits = forward(draft, draft_cache, context, draft_cached, rows=1)
            draft_cached = len(context)
            q = next_token_probs(logits[0], params, context)
            proposal.append(draw(q, generator))
            draft_probs.append(q)

        # 2. The target scores all of them in one forward pass.
        context = tokens + proposal
        logits = forward(target, target_cache, context, target_cached, rows=num_draft + 1)
        target_cached = len(context)
        target_probs = [
            next_token_probs(row, params, context[: len(tokens) + i])
            for i, row in enumerate(logits)
        ]

        # 3. Keep what the target agrees with.
        new_tokens = accept_tokens(
            proposal, torch.stack(draft_probs), torch.stack(target_probs), generator
        )
        num_proposed += num_draft
        num_accepted += len(new_tokens) - 1

        for token in new_tokens:
            output.append(token)
            tokens.append(token)
            text = tokenizer.decode(output, skip_special_tokens=True)
            reason, text = check_stop(output, text, params, target.config.eos_token_ids)
            if reason is not None:
                return SpeculativeOutput(output, text, reason, num_proposed, num_accepted)

        # Cache entries past the accepted tokens belong to rejected proposals. Rewind so they
        # get overwritten; the newest token hasn't been fed to either model yet.
        target_cached = min(target_cached, len(tokens) - 1)
        draft_cached = min(draft_cached, len(tokens) - 1)
