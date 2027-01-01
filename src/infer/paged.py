from collections import deque
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from infer.config import ModelConfig
from infer.model import attention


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


@dataclass
class AttentionGroup:
    rows: Tensor  # where this group's new tokens sit in the packed batch
    read_slots: Tensor  # [sequences, keys]: cache slots of each sequence's keys
    mask: Tensor  # [sequences, new tokens, keys]


class PagedBatch:
    """Several sequences in one forward pass, each with its own block table.

    The new tokens of all sequences arrive concatenated. Attention runs once per group of
    sequences with the same number of new tokens (so all decoding sequences form one group), on
    a [sequences, tokens, ...] batch where each sequence reads only its own keys. One attention
    call over every key with a mask would score each token against all other sequences too, and
    a single padded batch would pad every decoding sequence to the length of a new prompt.
    """

    def __init__(self, cache: PagedKVCache, seqs: list[SeqSlice]):
        self.cache = cache
        device = cache.k.device
        slots = [cache.slots(s.block_table, s.start, s.end) for s in seqs]
        self.write_slots = torch.cat(slots).to(device)

        by_length: dict[int, list[int]] = {}
        for i, s in enumerate(seqs):
            by_length.setdefault(s.end - s.start, []).append(i)
        offsets = [0]
        for s in seqs:
            offsets.append(offsets[-1] + s.end - s.start)

        self.groups = []
        for n, members in by_length.items():
            group = [seqs[i] for i in members]
            num_keys = max(s.end for s in group)
            rows = torch.cat([torch.arange(offsets[i], offsets[i] + n) for i in members])
            # Shorter sequences are padded with slot 0; the mask never lets a query reach it.
            read = [
                F.pad(cache.slots(s.block_table, 0, s.end), (0, num_keys - s.end)) for s in group
            ]
            query_pos = torch.tensor([s.start for s in group])[:, None] + torch.arange(n)
            mask = torch.arange(num_keys) <= query_pos[..., None]
            self.groups.append(
                AttentionGroup(rows.to(device), torch.stack(read).to(device), mask.to(device))
            )

    def begin_forward(self, positions: Tensor) -> None:
        # The masks depend only on the sequence slices, so __init__ already built them.
        pass

    def attend(self, layer: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        self.cache.k[layer, self.write_slots] = k
        self.cache.v[layer, self.write_slots] = v
        if len(self.groups) == 1:
            # All sequences have the same number of new tokens, as in every step that only
            # decodes, so the tokens are already in group order.
            return self.group_attention(layer, q, self.groups[0])
        out = torch.empty_like(q)
        for g in self.groups:
            out[g.rows] = self.group_attention(layer, q[g.rows], g)
        return out

    def group_attention(self, layer: int, q: Tensor, g: AttentionGroup) -> Tensor:
        keys = self.cache.k[layer, g.read_slots]
        values = self.cache.v[layer, g.read_slots]
        q = q.view(*g.mask.shape[:2], *q.shape[1:])
        return attention(q, keys, values, g.mask).flatten(0, 1)
