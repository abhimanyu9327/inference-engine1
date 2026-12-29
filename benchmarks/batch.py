import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from infer.engine import Engine
from infer.generate import generate
from infer.loader import load_model, load_tokenizer, resolve_model_dir
from infer.sampling import SamplingParams


def git_commit():
    cmd = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or "unknown"


def median_time(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--max-num-seqs", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    model = load_model(model_dir, getattr(torch, args.dtype), args.device)
    tokenizer = load_tokenizer(model_dir)
    rng = torch.Generator().manual_seed(0)
    shape = (args.num_requests, args.prompt_len)
    prompts = torch.randint(0, 150_000, shape, generator=rng).tolist()
    params = SamplingParams(temperature=0, max_tokens=args.new_tokens, ignore_eos=True)
    total_tokens = args.num_requests * args.new_tokens

    def sequential():
        for ids in prompts:
            generate(model, tokenizer, ids, params)

    def batched(max_num_seqs):
        engine = Engine(model, tokenizer, max_num_seqs=max_num_seqs)
        engine.generate(prompts, params)

    # Warm-up, so one-off CUDA costs don't land in the first measurement.
    generate(model, tokenizer, prompts[0], SamplingParams(temperature=0, max_tokens=8))
    Engine(model, tokenizer).generate(prompts[:2], SamplingParams(temperature=0, max_tokens=8))

    runs = [("sequential generate()", None, sequential)]
    for n in args.max_num_seqs:
        runs.append((f"engine, max_num_seqs={n}", n, lambda n=n: batched(n)))

    rows = []
    for name, max_num_seqs, fn in runs:
        seconds, times = median_time(fn, args.repeats)
        tok_s = round(total_tokens / seconds, 1)
        print(f"{name:26} {seconds:7.2f} s  {tok_s:8.1f} tok/s")
        rows.append(
            {
                "name": name,
                "max_num_seqs": max_num_seqs,
                "tokens_per_s": tok_s,
                "total_s": [round(t, 3) for t in times],
            }
        )

    result = {
        "commit": git_commit(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "num_requests": args.num_requests,
        "prompt_len": args.prompt_len,
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
