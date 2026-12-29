import torch
from transformers import PreTrainedTokenizerBase

from infer.generate import GenerationOutput, check_stop
from infer.model import Transformer
from infer.paged import PagedBatch, PagedKVCache, SeqSlice
from infer.sampling import SamplingParams, make_generator, sample
from infer.scheduler import Scheduler, Sequence


class Engine:
    def __init__(
        self,
        model: Transformer,
        tokenizer: PreTrainedTokenizerBase,
        num_blocks: int = 512,
        block_size: int = 16,
        max_num_seqs: int = 16,
        max_num_batched_tokens: int = 2048,
    ):
        self.model = model
        self.tokenizer = tokenizer
        weight = model.embed_tokens.weight
        self.device = weight.device
        self.cache = PagedKVCache(model.config, num_blocks, block_size, weight.dtype, self.device)
        self.scheduler = Scheduler(self.cache, max_num_seqs, max_num_batched_tokens)

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> Sequence:
        if not prompt_ids:
            raise ValueError("prompt must contain at least one token")
        seq = Sequence(list(prompt_ids), params, make_generator(params.seed))
        self.scheduler.add(seq)
        return seq

    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        """Run one forward pass over every scheduled sequence and sample one token for each."""
        seqs = self.scheduler.schedule()
        if not seqs:
            return []

        input_ids, positions, last_rows, slices = [], [], [], []
        for seq in seqs:
            tokens = seq.tokens
            input_ids.extend(tokens[seq.num_cached :])
            positions.extend(range(seq.num_cached, len(tokens)))
            last_rows.append(len(input_ids) - 1)
            slices.append(SeqSlice(seq.block_table, seq.num_cached, len(tokens)))

        logits = self.model(
            torch.tensor(input_ids, device=self.device),
            torch.tensor(positions, device=self.device),
            logits_at=torch.tensor(last_rows, device=self.device),
            cache=PagedBatch(self.cache, slices),
        )

        for seq, row in zip(seqs, logits, strict=True):
            seq.num_cached = len(seq.tokens)
            seq.output_ids.append(sample(row, seq.params, seq.generator, seq.tokens))
            text = self.tokenizer.decode(seq.output_ids, skip_special_tokens=True)
            seq.finish_reason, seq.text = check_stop(
                seq.output_ids, text, seq.params, self.model.config.eos_token_ids
            )
            if seq.finish_reason is not None:
                self.scheduler.finish(seq)
        return seqs

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[GenerationOutput]:
        seqs = [self.add_request(ids, params) for ids in prompts]
        while self.scheduler.has_unfinished():
            # add() rejects requests that can never fit, so an empty step means a bug (such as
            # leaked blocks); fail instead of looping forever.
            if not self.step():
                raise RuntimeError("no request could be scheduled")
        return [GenerationOutput(s.output_ids, s.text, s.finish_reason) for s in seqs]
