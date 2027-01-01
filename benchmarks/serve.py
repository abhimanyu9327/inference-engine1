import argparse
import asyncio
import json
import statistics
import subprocess
import time
from pathlib import Path

import httpx

TOPICS = [
    "a robot",
    "the ocean",
    "a lost key",
    "a storm",
    "a library",
    "a fox",
    "a garden",
    "a violin",
]


def git_commit():
    cmd = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or "unknown"


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, round(p / 100 * (len(values) - 1)))]


async def one_request(client, url, prompt, max_tokens):
    # ignore_eos makes every request produce exactly max_tokens, so runs are comparable.
    request = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
    }
    start = time.perf_counter()
    first = None
    async with client.stream("POST", url, json=request) as response:
        async for line in response.aiter_lines():
            is_chunk = line.startswith("data: {")
            if first is None and is_chunk and json.loads(line[6:])["choices"][0]["text"]:
                first = time.perf_counter() - start
    return first, time.perf_counter() - start


async def run_level(url, concurrency, num_requests, max_tokens):
    limit = asyncio.Semaphore(concurrency)
    prompts = [f"Write a short story about {TOPICS[i % len(TOPICS)]}." for i in range(num_requests)]

    async def limited(client, prompt):
        async with limit:
            return await one_request(client, url, prompt, max_tokens)

    async with httpx.AsyncClient(timeout=None) as client:
        start = time.perf_counter()
        results = await asyncio.gather(*(limited(client, p) for p in prompts))
        wall = time.perf_counter() - start
    ttft = [r[0] * 1000 for r in results]
    latency = [r[1] for r in results]
    return {
        "concurrency": concurrency,
        "tokens_per_s": round(num_requests * max_tokens / wall, 1),
        "ttft_ms_p50": round(statistics.median(ttft), 1),
        "ttft_ms_p95": round(percentile(ttft, 95), 1),
        "latency_s_p50": round(statistics.median(latency), 2),
        "latency_s_p95": round(percentile(latency, 95), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Load-test a running infer-server.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda", help="recorded in the results only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # Warm-up request, so one-off costs don't land in the first level.
    asyncio.run(run_level(args.url, 1, 1, 8))
    rows = []
    for concurrency in args.concurrency:
        row = asyncio.run(run_level(args.url, concurrency, args.num_requests, args.max_tokens))
        print(row)
        rows.append(row)

    result = {
        "commit": git_commit(),
        "device": args.device,
        "num_requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
