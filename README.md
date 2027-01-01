# infer

A from-scratch LLM inference engine for Qwen2.5 in PyTorch. It takes the raw model
weights from Hugging Face and does everything else itself: runs the transformer,
samples tokens, caches attention state, batches many users together on one GPU,
shrinks the model with quantization, speeds up big models with a draft model, and
serves it all over a streaming HTTP API.

No inference libraries are used (no vLLM, no `transformers.generate`). Hugging Face
transformers appears only in the tests, as the reference the outputs are checked
against.

**Highlights, measured on a Tesla T4:**

- **6.1x** faster decoding at 1024 tokens of context with the KV cache
- **12.2x** more throughput with continuous batching (16 requests)
- **13.6x** server throughput at 16 concurrent users, for **17%** more time per request
- **54%** less memory with INT8 weights, with no loss in quality (perplexity)

Every number in this README comes from a file in [`results/`](results/) that records
the exact commit and hardware it was measured on.

## What's inside

| Part | What it does | Code |
|---|---|---|
| Model | The Qwen2 transformer: RMSNorm, rotary position embeddings (RoPE), grouped-query attention, SwiGLU MLP | [`model.py`](src/infer/model.py) |
| Loading | Reads the checkpoint's safetensors directly; builds the model without allocating memory first | [`loader.py`](src/infer/loader.py) |
| Sampling | Greedy, temperature, top-k, top-p, repetition penalty, seeds for reproducible output | [`sampling.py`](src/infer/sampling.py) |
| KV cache | Stores each token's attention keys and values so they are computed once, not every step | [`kv_cache.py`](src/infer/kv_cache.py) |
| Paged KV cache | One shared pool of small memory blocks for all requests, like virtual memory in an OS | [`paged.py`](src/infer/paged.py) |
| Continuous batching | Runs many requests in the same forward pass; requests join and leave at any step | [`scheduler.py`](src/infer/scheduler.py), [`engine.py`](src/infer/engine.py) |
| Quantization | Stores weights as 8-bit or 4-bit integers with per-group scales | [`quant.py`](src/infer/quant.py) |
| Speculative decoding | A small model guesses several tokens, the big model checks them all at once | [`speculative.py`](src/infer/speculative.py) |
| Server | OpenAI-style `/v1/completions` endpoint with token streaming | [`server.py`](src/infer/server.py) |

## How it fits together

```mermaid
flowchart LR
    C1[Client] -->|HTTP| S
    C2[Client] -->|HTTP| S
    C3[Client] -->|HTTP| S
    S["FastAPI server<br/>(async handlers)"] -->|request queue| E
    subgraph E["Engine thread"]
        direction TB
        SCH["Scheduler<br/>who runs this step?"] --> FWD["One forward pass<br/>for all running requests"]
        FWD --> SMP["Sample one token<br/>per request"]
        SMP --> SCH
        FWD <--> KV[("Paged KV cache")]
    end
    E -->|streamed tokens| S
```

The server never touches the model directly. Requests go into a queue, a single engine
thread runs the model in a loop, and each new token is sent back to its client as soon
as it exists. Only one thread uses the model, so no locks are needed.

## The ideas, in plain words

### 1. KV cache: don't redo work

To pick the next word, attention needs a "key" and a "value" vector for every earlier
token. Without a cache, every step recomputes them for the whole text, so step 1000
costs about 1000 times more than step 1. With a cache, each token's keys and values are
computed once and stored, and every step only processes the one new token.

With grouped-query attention (14 query heads share 2 key/value heads), the cache costs
12 KB per token in fp16 instead of 86 KB.

### 2. Paged KV cache: don't reserve memory you won't use

A simple cache reserves room for the longest possible answer for every request. Most
answers are short, so most of that memory sits unused. The paged cache splits memory
into 16-token blocks and gives a request a new block only when it needs one. Each
request keeps a small table of which blocks are its own:

```mermaid
flowchart LR
    subgraph A["Request A: block table"]
        A0["block 0 → slot 3"]
        A1["block 1 → slot 0"]
    end
    subgraph B["Request B: block table"]
        B0["block 0 → slot 1"]
    end
    subgraph P["Shared pool of blocks (16 tokens each)"]
        P0["slot 0"]
        P1["slot 1"]
        P2["slot 2 (free)"]
        P3["slot 3"]
    end
    A0 --> P3
    A1 --> P0
    B0 --> P1
```

A request wastes at most one partly filled block. The same structure lets several
requests share one forward pass: their new tokens are packed into one input, and an
attention mask stops them from seeing each other.

### 3. Continuous batching: keep the GPU busy

Generating one token for one user leaves a GPU mostly idle: the time goes into reading
the model's weights from memory, and that read costs the same for 1 user or 16. So every
step, the scheduler:

1. gives each running request room for one more token,
2. admits waiting requests while there is memory and compute budget,
3. if memory runs out, pauses the newest request, frees its blocks, and later recomputes
   its cache from its tokens.

Finished requests leave at any step and new ones take their place, without waiting for
the whole batch to end. Each request keeps its own random generator, so a paused and
resumed request produces exactly the same text.

### 4. Quantization: smaller weights

Each group of 128 weights is stored as small integers plus one float scale:
`weight ≈ integer × scale`. INT8 uses integers from -127 to 127. INT4 uses -7 to 7 and
packs two of them into each byte. Quality is measured with perplexity on WikiText-2
(how surprised the model is by real text; lower is better).

### 5. Speculative decoding: guess, then check

```mermaid
sequenceDiagram
    participant D as Draft model (0.5B)
    participant T as Target model (3B)
    D->>D: guess 4 tokens, one at a time (cheap)
    D->>T: "the cat sat on"
    T->>T: check all 4 in ONE forward pass
    T-->>D: keep "the cat sat", replace "on" with "down"
    Note over D,T: 4 tokens for 1 big-model step, when the guesses are good
```

A rejection-sampling rule decides which guesses to keep, and it is proven to give
exactly the same output distribution as running the big model alone. With greedy
decoding, the output is identical token for token.

## Results

GPU numbers are from a Tesla T4 in fp16 (on Kaggle). CPU numbers are from an Apple M3
laptop with 8 GB of RAM. Each timing is the median of 3-5 runs after a warm-up.

### KV cache

![KV cache: time per token vs prompt length](docs/kv_cache.png)

| Prompt length | No cache | KV cache | Speedup |
|---|---|---|---|
| 128 tokens | 28.40 ms | 27.80 ms | 1.0x |
| 512 tokens | 65.95 ms | 28.05 ms | 2.4x |
| 1024 tokens | 171.26 ms | 28.20 ms | 6.1x |

*Time per output token, 128 new tokens. [`kv_cache_off.json`](results/kv_cache_off.json), [`kv_cache_on.json`](results/kv_cache_on.json), same session.*

With the cache, a token costs the same at any context length. At 128 tokens there is no
gain because the ~28 ms step is fixed overhead (Python and GPU kernel launches), not
attention.

### Continuous batching

![Continuous batching throughput](docs/batching.png)

| | Tokens/s | vs one at a time |
|---|---|---|
| `generate()`, one request at a time | 32.7 | 1.0x |
| Engine, batch size 1 | 31.8 | 0.97x |
| Engine, batch size 4 | 122.3 | 3.7x |
| Engine, batch size 16 | 397.4 | 12.2x |

*16 requests, 128 prompt + 128 new tokens each. [`batching.json`](results/batching.json).*

At batch size 1 the engine is 3% slower than the plain loop: that is the price of the
paged cache and the scheduler. Batching pays it back many times over.

### HTTP server under load

![Server throughput and latency](docs/serve.png)

| Concurrent requests | Tokens/s | First token p50 | First token p95 | Full answer p50 | Full answer p95 |
|---|---|---|---|---|---|
| 1 | 33.4 | 33.6 ms | 36.5 ms | 3.83 s | 3.91 s |
| 4 | 126.4 | 68.8 ms | 118.1 ms | 4.03 s | 4.15 s |
| 16 | 455.8 | 89.5 ms | 99.2 ms | 4.49 s | 4.53 s |

*32 streamed requests of 128 tokens each. p95 = the slowest 5% of requests. [`serve.json`](results/serve.json).*

16 users at once get 13.6x the total throughput of one user, and each of them waits only
17% longer for a full answer.

### Quantization

![Quantization memory, quality and speed](docs/quant.png)

| Weights | Memory | Perplexity | Decode speed |
|---|---|---|---|
| float32 | 1884.6 MiB | 22.011 | 28.98 tok/s |
| INT8, group 128 | 871.5 MiB | 21.973 | 7.73 tok/s |
| INT4, group 128 | 700.9 MiB | 31.318 | 4.51 tok/s |
| INT4, group 32 | 732.9 MiB | 26.499 | 4.37 tok/s |

*M3 CPU, float32 activations, perplexity on 8192 WikiText-2 test tokens. [`quant.json`](results/quant.json).*

- INT8 halves memory with no measurable quality loss.
- It is also 3.7x slower, because the weights are turned back into floats in full before
  every matrix multiply. A kernel that does this inside the multiply would remove the cost.
- INT4 hurts a model this small a lot; smaller groups (32) recover about half of the loss.
- The embedding table (519 MiB in float32) is not quantized, so INT4 can't reach 1/8 size.

### Speculative decoding

![Speculative decoding speed vs target only](docs/speculative.png)

| Prompt | Target only | k=2 | k=4 | k=6 |
|---|---|---|---|---|
| `def fibonacci(n):` | 23.41 | 23.28 (89%) | 21.09 (77%) | 18.73 (72%) |
| Write a short story about a robot. | 23.52 | 19.54 (68%) | 15.04 (46%) | 12.54 (39%) |
| The history of the printing press | 23.71 | 19.86 (69%) | 17.34 (55%) | 15.49 (50%) |

*Tokens/s with the share of guesses accepted in brackets. Qwen2.5-3B target, 0.5B draft, greedy, 64 tokens. [`speculative.json`](results/speculative.json).*

No speedup on this setup, and the reason is measurable: the 0.5B draft costs about 28 ms
per token and the 3B target about 43 ms. The draft is 6x smaller but only 1.5x cheaper,
because at this size both are limited by fixed per-step overhead, not by math. Guessing
pays off only when the draft is much cheaper than the target, which here would mean
cutting that overhead (CUDA graphs, `torch.compile`) or using a much bigger target. The
output matched the target alone in 8 of 9 runs; the one difference is an fp16 rounding
tie between two equally likely tokens.

## Correctness

37 tests, run on CPU against the real model:

- Logits match Hugging Face transformers within 1e-4; greedy output matches token for token.
- Sampling matches Hugging Face's logits processors for temperature, top-k, top-p and
  repetition penalty.
- Cached, paged, batched and preempted generation all produce the same tokens as the
  simple uncached loop, for greedy and for seeded sampling.
- Speculative sampling is checked statistically: over 20,000 trials its output follows the
  target's distribution, not the draft's.
- The server's streamed text equals `generate()`'s, and bad requests get a 400 without
  stopping the engine.

Each test was also checked against a deliberately broken version of the code, to make
sure it actually fails when it should.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run infer "What is the capital of France?"
```

`--model` takes a Hugging Face id (default `Qwen/Qwen2.5-0.5B-Instruct`) or a local
folder. Other options: `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`,
`--seed`, `--stop`, `--max-tokens`, `--raw` (skip the chat template),
`--device cpu|mps|cuda`, `--dtype`.

Start the server:

```
uv run infer-server
```

Then open http://127.0.0.1:8000/docs to try it in the browser, or use curl:

```
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'
```

Run the tests (about 2.5 minutes; set `ENGINE_MODEL` to a local model folder to skip the
download):

```
uv run pytest -q
```

Benchmarks live in [`benchmarks/`](benchmarks/) and each writes one file in `results/`.
The charts above are drawn from those files by `benchmarks/plot.py`.

## Limitations

- Attention over the paged cache first copies the request's blocks into one tensor. A
  paged attention kernel (as in vLLM) would read the blocks in place.
- Small models are limited by per-step overhead; there are no CUDA graphs or compiled
  kernels.
- Quantized weights are converted back to floats before each matrix multiply, which saves
  memory but not time.
- An unexpected error inside an engine step stops the server's engine thread. Invalid
  requests are rejected with a 400 before they get that far.
- Only the Qwen2 architecture is supported.
