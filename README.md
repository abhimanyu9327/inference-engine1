# infer

An LLM inference engine for Qwen2.5, written from scratch in PyTorch. It loads the model
weights straight from the safetensors files and implements the rest itself: the transformer
forward pass, sampling, a KV cache, a paged KV cache with continuous batching, INT8/INT4
weight quantization, speculative decoding, and an HTTP server with token streaming.

It does not use an inference library (no vLLM, no `transformers` model or `generate()`).
The Hugging Face tokenizer is used for text to token ids, and the `transformers` model is used
in the tests as the reference to check outputs against.

The design follows vLLM's at a much smaller scale; all of it is in about 1,000 lines
of code under [`src/infer/`](src/infer/).

## Quick start

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). The first run downloads
Qwen2.5-0.5B-Instruct (about 1 GB) from Hugging Face.

```
uv sync
uv run infer "What is the capital of France?"
```

`--model` takes a Hugging Face id or a local folder. Other options: `--temperature`,
`--top-k`, `--top-p`, `--repetition-penalty`, `--seed`, `--stop`, `--max-tokens`, `--raw`
(no chat template), `--device cpu|mps|cuda`, `--dtype`.

To run the server and send it a request:

```
uv run infer-server
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'
```

Add `"stream": true` to get tokens as server-sent events. FastAPI's interactive docs are at
http://127.0.0.1:8000/docs.

## How it works

```mermaid
flowchart LR
    C[HTTP clients] -->|requests| S[FastAPI server]
    S -->|queue| E
    subgraph E[Engine thread]
        direction TB
        SCH[Scheduler] --> FWD[One forward pass for all running requests]
        FWD --> SMP[Sample a token per request]
        SMP --> SCH
        FWD <--> KV[(Paged KV cache)]
    end
    E -->|tokens, streamed| S
```

- **Model** ([`model.py`](src/infer/model.py)): the Qwen2 transformer with RMSNorm, rotary
  position embeddings, grouped-query attention (14 query heads share 2 key/value heads) and a
  SwiGLU MLP. [`loader.py`](src/infer/loader.py) reads the safetensors checkpoint.
- **Sampling** ([`sampling.py`](src/infer/sampling.py)): greedy, temperature, top-k, top-p,
  repetition penalty, and per-request seeds.
- **KV cache** ([`kv_cache.py`](src/infer/kv_cache.py)): keeps each token's attention keys and
  values so a decode step only processes the new token. In fp16 this costs 12 KB per token for
  the 0.5B model.
- **Paged KV cache** ([`paged.py`](src/infer/paged.py)): one pool of 16-token blocks shared
  by all requests; each request has a block table mapping its positions to blocks, so memory
  is taken as a request grows instead of reserved up front. In a batched step, sequences with
  the same number of new tokens are attended together, each over its own keys only.
- **Continuous batching** ([`scheduler.py`](src/infer/scheduler.py),
  [`engine.py`](src/infer/engine.py)): every step runs all running requests in one forward
  pass. New requests join as soon as there is memory and token budget, finished ones leave at
  any step, and when the pool runs out the newest request is preempted and later recomputed
  from its tokens.
- **Quantization** ([`quant.py`](src/infer/quant.py)): symmetric per-group INT8 and INT4
  (two values packed per byte) for the linear layers, dequantized on the fly.
- **Speculative decoding** ([`speculative.py`](src/infer/speculative.py)): a small draft model
  proposes k tokens and the target checks them in one forward pass. Rejection sampling keeps
  the output distribution the same as the target's alone; with greedy decoding the tokens are
  identical.
- **Server** ([`server.py`](src/infer/server.py)): an OpenAI-style `/v1/completions`
  endpoint. The engine runs in its own thread and hands tokens back to the async handlers, so
  the model is only ever touched by one thread.

## Results

GPU numbers are from a Tesla T4 (Kaggle) in fp16, with Qwen2.5-0.5B-Instruct unless noted.
The quantization numbers are from an Apple M3 CPU. Timings are medians of 3 to 5 runs after a
warm-up; the server numbers are percentiles over requests. Every number below is read from a
JSON file in [`results/`](results/), which also records the commit and hardware it was
measured on.

### KV cache

![Time per output token with and without the KV cache](docs/kv_cache.png)

| Prompt length | No cache | KV cache | Speedup |
|---|---|---|---|
| 128 tokens | 28.12 ms | 27.43 ms | 1.0x |
| 512 tokens | 63.16 ms | 27.29 ms | 2.3x |
| 1024 tokens | 177.37 ms | 28.33 ms | 6.3x |

*Time per output token, 128 new tokens.*
*[`kv_cache_off.json`](results/kv_cache_off.json), [`kv_cache_on.json`](results/kv_cache_on.json)*

With the cache, the cost per token stays about the same as the context grows. At 128 tokens
there is no difference: a step of the 0.5B model takes ~27 ms either way, and that time
goes to per-layer overhead (Python and kernel launches), not to attention.

### Continuous batching

![Throughput by batch size and prompt length](docs/batching.png)

16 requests, each generating 128 tokens. Tokens per second counts generated tokens only.

| Prompt length | One at a time | Engine, batch 1 | Batch 4 | Batch 16 | Batch 16 vs one at a time |
|---|---|---|---|---|---|
| 128 tokens | 35.6 | 33.7 | 130.8 | 480.0 | 13.5x |
| 512 tokens | 35.8 | 33.6 | 125.5 | 358.3 | 10.0x |
| 1024 tokens | 34.8 | 32.7 | 113.5 | 202.1 | 5.8x |

Longer prompts reduce the gain because every decode step gathers and reads each request's
cached keys and values, which grows with batch size times context (at 12 KB per token, about
220 MB per step at batch 16 with 1024-token prompts). At batch size 1 the engine is 6% slower
than the plain `generate()` loop; that is the cost of the block tables and the scheduler.

An earlier version attended over all sequences' keys in one call, with a mask to keep them
apart. Every token then scored every key in the batch, and batch 16 fell to
143.6 tok/s at 512 tokens and 60.5 tok/s at 1024
([results at 23a332d](https://github.com/abhimanyu9327/inference-engine1/blob/23a332d/results/batching.json)).
Attending per group of sequences fixed that.

Requests with different output lengths show what continuous batching adds over static
batching. 32 requests with 128-token prompts and output lengths drawn between 16 and
256, with room for 16 at a time:

| | Tokens/s | Time |
|---|---|---|
| Static: groups of 16, each group runs until its longest request ends | 277.1 | 15.8 s |
| Continuous: a new request starts as soon as one finishes | 359.7 | 12.2 s |

Continuous batching is 1.30x faster here, on the same engine.

*[`batching.json`](results/batching.json)*

### Server under load

| Concurrent requests | Tokens/s | First token p50 | First token p95 | Full response p50 | Full response p95 |
|---|---|---|---|---|---|
| 1 | 33.4 | 33.2 ms | 34.9 ms | 3.84 s | 3.87 s |
| 4 | 127.7 | 76.0 ms | 106.5 ms | 4.01 s | 4.06 s |
| 16 | 462.3 | 106.5 ms | 112.0 ms | 4.43 s | 4.46 s |

*32 streamed requests of 128 tokens each, sent from a client on the same machine.*
*[`serve.json`](results/serve.json)*

With 16 requests at a time the server produces 13.8x the tokens per second of a
single request, and each request takes 15% longer to finish.

### Quantization

| Weights | Size (fp32 model) | Size (fp16 model) | Perplexity | Decode speed |
|---|---|---|---|---|
| float32 | 1884.6 MiB | 942.3 MiB | 22.011 | 29.55 tok/s |
| INT8, group 128 | 871.5 MiB | 606.4 MiB | 21.973 | 8.28 tok/s |
| INT4, group 128 | 700.9 MiB | 435.7 MiB | 31.318 | 4.84 tok/s |
| INT4, group 32 | 732.9 MiB | 451.7 MiB | 26.499 | 4.61 tok/s |

*Apple M3 CPU, float32 activations. Perplexity on 8192 tokens of the WikiText-2 test
set (lower is better). The fp16 column is the same quantization applied to the fp16 model,
which is how the model runs on the GPU.*
*[`quant.json`](results/quant.json)*

- INT8 keeps perplexity unchanged (22.01 vs 21.97) and cuts the model from 942.3 to
  606.4 MiB in fp16 (36% smaller; 54% smaller than fp32).
- The embedding table is not quantized: it holds 136M of the 494M parameters (259 MiB in
  fp16), so INT4 cannot get close to a quarter of the size.
- INT4 costs a lot of quality on a model this small. Groups of 32 instead of 128 recover
  about half of the loss.
- Quantized decoding is several times slower here, because each weight matrix is turned back
  into floats before every multiply. This saves memory, not time; a fused kernel would be
  needed for speed.

### Speculative decoding

Qwen2.5-3B-Instruct as the target, Qwen2.5-0.5B-Instruct as the draft, greedy, 64 new tokens.
Tokens per second, with the share of proposed tokens that were accepted in brackets.

| Prompt | Target only | k=2 | k=4 | k=6 |
|---|---|---|---|---|
| `def fibonacci(n):` | 23.87 | 26.14 (89%) | 24.06 (77%) | 21.86 (72%) |
| `Write a short story about a robot.` | 23.36 | 21.92 (68%) | 16.98 (46%) | 14.39 (39%) |
| `The history of the printing press` | 23.3 | 22.88 (68%) | 19.78 (55%) | 17.89 (50%) |

*[`speculative.json`](results/speculative.json)*

Only the code prompt gets faster (1.10x at k=2). The reason is that the draft is not
cheap enough: on the T4 a 0.5B step takes about 27 ms and a 3B step about
42 ms, because at these sizes both are dominated by per-step overhead rather than by
the amount of math. At k=2 with 89% acceptance a round yields about
2.8 tokens for two draft steps and one target step (~97 ms), which
predicts ~29 tok/s against the 26.14 measured; the rest goes to CPU work per
round, such as building probability vectors over the 152k-token vocabulary. Lower
acceptance or larger k loses. Reducing per-step overhead (CUDA graphs, `torch.compile`), or a
larger target, would make the trade work better.

The output matched the target-only run in 8 of 9 cases. fp16 is not exact: the
multi-token verification pass and the 1-token pass round slightly differently, which can flip
the choice between two nearly tied tokens. The tests check exact equality in fp32.

## Tests

```
uv run pytest -q
```

37 tests, run on CPU against the real 0.5B model (about 2 minutes; set `ENGINE_MODEL` to a
local model folder to skip the download):

- Logits match Hugging Face `transformers` within 1e-4, and greedy generation matches its
  `generate()` token for token.
- Sampling probabilities match Hugging Face's logits processors for temperature, top-k, top-p
  and repetition penalty.
- Cached, paged, batched and preempted generation produce the same tokens as the plain
  uncached loop.
- Speculative sampling follows the target's distribution over 20,000 trials, and greedy
  speculative output equals the target's.
- The server's streamed and non-streamed text equal `generate()`'s, and invalid requests get
  a 400.

## Benchmarks

Each script in [`benchmarks/`](benchmarks/) writes one JSON file. The GPU results came from:

```
uv run python benchmarks/decode.py --no-cache --out results/kv_cache_off.json
uv run python benchmarks/decode.py --out results/kv_cache_on.json
uv run python benchmarks/batch.py --out results/batching.json
uv run python benchmarks/speculative.py --out results/speculative.json
uv run infer-server --device cuda --dtype float16 &
uv run python benchmarks/serve.py --device 'Tesla T4' --out results/serve.json
```

and the quantization results from
`uv run python benchmarks/quant.py --out results/quant.json` on the Mac. The charts are drawn from
the JSON files with `uv run --with matplotlib python benchmarks/plot.py`.

## Limitations

- Attention over the paged cache first gathers each sequence's blocks into a contiguous
  tensor. A paged attention kernel, as in vLLM, would read the blocks in place.
- No CUDA graphs or compiled kernels, so small models are limited by per-step overhead.
- Quantized weights are dequantized before each matrix multiply, which saves memory but not
  time.
- A whole prompt is processed in one step (no chunked prefill), so prompt plus output must fit
  in the per-step token budget (2048 by default).
- Only the Qwen2 architecture is supported.
