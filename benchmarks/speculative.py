import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from infer.generate import generate
from infer.loader import load_model, load_tokenizer, resolve_model_dir
from infer.sampling import SamplingParams
from infer.speculative import speculative_generate

PROMPTS = [
    "def fibonacci(n):",
    "Write a short story about a robot.",
    "The history of the printing press",
]


def git_commit():
    cmd = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or "unknown"


def median_time(fn, repeats):
    result = fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--num-draft", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    target_dir, draft_dir = resolve_model_dir(args.target), resolve_model_dir(args.draft)
    target = load_model(target_dir, dtype, args.device)
    draft = load_model(draft_dir, dtype, args.device)
    tokenizer = load_tokenizer(target_dir)
    params = SamplingParams(temperature=0, max_tokens=args.new_tokens, ignore_eos=True)

    rows = []
    for text in PROMPTS:
        ids = tokenizer(text).input_ids
        base_s, base = median_time(
            lambda ids=ids: generate(target, tokenizer, ids, params), args.repeats
        )
        row = {"prompt": text, "target_only_tokens_per_s": round(args.new_tokens / base_s, 2)}
        for k in args.num_draft:
            spec_s, spec = median_time(
                lambda k=k, ids=ids: speculative_generate(target, draft, tokenizer, ids, params, k),
                args.repeats,
            )
            row[f"k{k}"] = {
                "tokens_per_s": round(args.new_tokens / spec_s, 2),
                "acceptance": round(spec.num_accepted / spec.num_proposed, 3),
                # fp16 rounding can flip a near-tie, so record whether the output matched.
                "matches_target_only": spec.token_ids == base.token_ids,
            }
        print(row)
        rows.append(row)

    result = {
        "commit": git_commit(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "target": args.target,
        "draft": args.draft,
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
