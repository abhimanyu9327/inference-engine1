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


def run_engine(engine, prompts, params_list):
    for ids, params in zip(prompts, params_list, strict=True):
        engine.add_request(ids, params)
    while engine.scheduler.has_unfinished():
        engine.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--max-num-seqs", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--mixed-requests", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    model = load_model(model_dir, getattr(torch, args.dtype), args.device)
    tokenizer = load_tokenizer(model_dir)
    rng = torch.Generator().manual_seed(0)
    params = SamplingParams(temperature=0, max_tokens=args.new_tokens, ignore_eos=True)

    # Warm-up, so one-off CUDA costs don't land in the first measurement.
    warm = SamplingParams(temperature=0, max_tokens=8)
    generate(model, tokenizer, [1, 2, 3, 4], warm)
    Engine(model, tokenizer).generate([[1, 2, 3, 4]] * 2, warm)

    rows = []
    for prompt_len in args.prompt_lens:
        shape = (args.num_requests, prompt_len)
        prompts = torch.randint(0, 150_000, shape, generator=rng).tolist()
        # Enough 16-token blocks for every request at full length, so nothing is preempted.
        num_blocks = args.num_requests * ((prompt_len + args.new_tokens) // 16 + 1)

        def sequential(prompts=prompts):
            for ids in prompts:
                generate(model, tokenizer, ids, params)

        def batched(n, prompts=prompts, num_blocks=num_blocks):
            engine = Engine(model, tokenizer, num_blocks=num_blocks, max_num_seqs=n)
            run_engine(engine, prompts, [params] * len(prompts))

        runs = [("sequential generate()", None, sequential)]
        for n in args.max_num_seqs:
            runs.append((f"engine, max_num_seqs={n}", n, lambda n=n: batched(n)))
        for name, max_num_seqs, fn in runs:
            seconds, times = median_time(fn, args.repeats)
            tok_s = round(args.num_requests * args.new_tokens / seconds, 1)
            print(f"prompt {prompt_len:5}  {name:26} {seconds:7.2f} s  {tok_s:8.1f} tok/s")
            rows.append(
                {
                    "prompt_len": prompt_len,
                    "name": name,
                    "max_num_seqs": max_num_seqs,
                    "tokens_per_s": tok_s,
                    "total_s": [round(t, 3) for t in times],
                }
            )

    # Requests that want different output lengths. Static batching runs them in fixed groups
    # and each group waits for its longest request; continuous batching refills freed slots.
    batch_size = max(args.max_num_seqs)
    lengths = torch.randint(16, 257, (args.mixed_requests,), generator=rng).tolist()
    prompts = torch.randint(0, 150_000, (args.mixed_requests, 128), generator=rng).tolist()
    params_list = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for n in lengths]

    def static():
        engine = Engine(model, tokenizer, max_num_seqs=batch_size)
        for i in range(0, len(prompts), batch_size):
            run_engine(engine, prompts[i : i + batch_size], params_list[i : i + batch_size])

    def continuous():
        engine = Engine(model, tokenizer, max_num_seqs=batch_size)
        run_engine(engine, prompts, params_list)

    mixed = {
        "num_requests": args.mixed_requests,
        "max_num_seqs": batch_size,
        "output_lens": lengths,
    }
    for name, fn in [("static", static), ("continuous", continuous)]:
        seconds, times = median_time(fn, args.repeats)
        tok_s = round(sum(lengths) / seconds, 1)
        print(f"mixed lengths  {name:10} {seconds:7.2f} s  {tok_s:8.1f} tok/s")
        mixed[f"{name}_tokens_per_s"] = tok_s
        mixed[f"{name}_s"] = [round(t, 3) for t in times]

    result = {
        "commit": git_commit(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "num_requests": args.num_requests,
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "rows": rows,
        "mixed": mixed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
