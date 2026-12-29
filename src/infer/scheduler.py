from collections import deque
from dataclasses import dataclass, field

import torch

from infer.paged import PagedKVCache
from infer.sampling import SamplingParams


@dataclass
class Sequence:
    prompt_ids: list[int]
    params: SamplingParams
    generator: torch.Generator | None = None
    output_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    # How many of tokens already have their K/V in the cache.
    num_cached: int = 0
    text: str = ""
    finish_reason: str | None = None

    @property
    def tokens(self) -> list[int]:
        return self.prompt_ids + self.output_ids


class Scheduler:
    def __init__(self, cache: PagedKVCache, max_num_seqs: int, max_num_batched_tokens: int):
        self.cache = cache
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        # A preempted sequence is recomputed in one step, so its longest possible length must
        # fit in one step's token budget and in the pool, or it could wait forever.
        longest = len(seq.prompt_ids) + seq.params.max_tokens
        if longest > self.max_num_batched_tokens:
            raise ValueError(f"prompt + max_tokens = {longest} exceeds the per-step token budget")
        if self.cache.blocks_for(longest) > self.cache.num_blocks:
            raise ValueError(f"prompt + max_tokens = {longest} does not fit in the cache")
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[Sequence]:
        scheduled = []
        # Running sequences go first, oldest first. A sequence preempted earlier in this loop
        # is no longer in self.running and is skipped.
        for seq in list(self.running):
            if seq in self.running and self.make_room(seq):
                scheduled.append(seq)

        # Then admit waiting sequences in arrival order while there is room. Each running
        # sequence above costs one token of the budget; a new one costs its whole prompt.
        budget = self.max_num_batched_tokens - len(scheduled)
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            num_tokens = len(seq.tokens)
            needed = self.cache.blocks_for(num_tokens)
            if num_tokens > budget or needed > len(self.cache.free_blocks):
                break
            self.waiting.popleft()
            self.cache.reserve(seq.block_table, num_tokens)
            self.running.append(seq)
            scheduled.append(seq)
            budget -= num_tokens
        return scheduled

    def make_room(self, seq: Sequence) -> bool:
        """Reserve cache space for seq's next step, preempting the newest sequences if the pool
        is full. Returns False if seq itself had to be preempted."""
        missing = self.cache.blocks_for(len(seq.tokens)) - len(seq.block_table)
        while missing > len(self.cache.free_blocks):
            victim = self.running.pop()
            self.preempt(victim)
            if victim is seq:
                return False
        self.cache.reserve(seq.block_table, len(seq.tokens))
        return True

    def preempt(self, seq: Sequence) -> None:
        # Drop its cache and recompute it later from its tokens (prompt + output so far).
        self.cache.free(seq.block_table)
        seq.num_cached = 0
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.cache.free(seq.block_table)
