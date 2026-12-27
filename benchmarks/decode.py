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


def time_runs(model, tokenizer, prompt_ids, max_tokens, repeats, use_cache):
    # ignore_eos makes every run produce exactly max_tokens, so runs are comparable.
    params = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        generate(model, tokenizer, prompt_ids, params, use_cache)
        times.append(time.perf_counter() - start)
    return times


def git_commit():
    # "-dirty" marks results produced from uncommitted code.
    cmd = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    model = load_model(model_dir, getattr(torch, args.dtype), args.device)
    tokenizer = load_tokenizer(model_dir)
    # Speed depends on length, not content, so fixed random token ids are fine as prompts.
    rng = torch.Generator().manual_seed(0)

    # The first CUDA calls pay one-off costs (kernel loading, allocator growth).
    use_cache = not args.no_cache
    time_runs(model, tokenizer, [1, 2, 3, 4], 8, 2, use_cache)

    rows = []
    for prompt_len in args.prompt_lens:
        prompt_ids = torch.randint(0, 150_000, (prompt_len,), generator=rng).tolist()
        first = time_runs(model, tokenizer, prompt_ids, 1, args.repeats, use_cache)
        full = time_runs(model, tokenizer, prompt_ids, args.new_tokens, args.repeats, use_cache)
        ttft = statistics.median(first)
        # Time per output token after the first one.
        tpot = (statistics.median(full) - ttft) / (args.new_tokens - 1)
        rows.append(
            {
                "prompt_len": prompt_len,
                "ttft_ms": round(ttft * 1000, 1),
                "tpot_ms": round(tpot * 1000, 2),
                "decode_tok_s": round(1 / tpot, 1),
                "total_s": [round(t, 3) for t in full],
            }
        )
        row = rows[-1]
        print(
            f"prompt {prompt_len:>5}  TTFT {row['ttft_ms']:>8} ms  "
            f"TPOT {row['tpot_ms']:>7} ms  {row['decode_tok_s']:>7} tok/s"
        )

    result = {
        "commit": git_commit(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "use_cache": use_cache,
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
