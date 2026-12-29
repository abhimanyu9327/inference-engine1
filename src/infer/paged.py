from collections import deque
from dataclasses import dataclass

import torch
from torch import Tensor

from infer.config import ModelConfig


class PagedKVCache:
    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.free_blocks = deque(range(num_blocks))
        # One pool of slots shared by all sequences. Slot s belongs to block s // block_size.
        shape = (config.num_layers, num_blocks * block_size, config.num_kv_heads, config.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    def blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def reserve(self, block_table: list[int], num_tokens: int) -> None:
        missing = self.blocks_for(num_tokens) - len(block_table)
        # Check first so a failed reserve doesn't leave half its blocks taken.
        if missing > len(self.free_blocks):
            raise RuntimeError(f"need {missing} blocks, only {len(self.free_blocks)} free")
        block_table.extend(self.free_blocks.popleft() for _ in range(missing))

    def free(self, block_table: list[int]) -> None:
        self.free_blocks.extend(block_table)
        block_table.clear()

    def slots(self, block_table: list[int], start: int, end: int) -> Tensor:
        positions = torch.arange(start, end)
        blocks = torch.tensor(block_table)[positions // self.block_size]
        return blocks * self.block_size + positions % self.block_size


@dataclass
class SeqSlice:
    block_table: list[int]
    start: int
    end: int


class PagedBatch:
    """Several sequences packed into one forward pass, each with its own block table.

    The new tokens of all sequences are concatenated; a token attends only to keys of its own
    sequence at positions up to its own.
    """

    def __init__(self, cache: PagedKVCache, seqs: list[SeqSlice]):
        self.cache = cache
        write, read, query_seq, key_seq, key_pos = [], [], [], [], []
        for i, s in enumerate(seqs):
            write.append(cache.slots(s.block_table, s.start, s.end))
            read.append(cache.slots(s.block_table, 0, s.end))
            query_seq.append(torch.full((s.end - s.start,), i))
            key_seq.append(torch.full((s.end,), i))
            key_pos.append(torch.arange(s.end))
        device = cache.k.device
        self.write_slots = torch.cat(write).to(device)
        self.read_slots = torch.cat(read).to(device)
        self.query_seq = torch.cat(query_seq).to(device)
        self.key_seq = torch.cat(key_seq).to(device)
        self.key_pos = torch.cat(key_pos).to(device)

    def begin_forward(self, positions: Tensor) -> Tensor:
        same_seq = self.query_seq[:, None] == self.key_seq[None, :]
        causal = self.key_pos[None, :] <= positions[:, None]
        return same_seq & causal

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        self.cache.k[layer, self.write_slots] = k
        self.cache.v[layer, self.write_slots] = v
        return self.cache.k[layer, self.read_slots], self.cache.v[layer, self.read_slots]
