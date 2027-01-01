import argparse
import gc
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch

from infer.evaluate import load_wikitext2_test, perplexity
from infer.generate import generate
from infer.loader import load_model, load_tokenizer, resolve_model_dir
from infer.quant import model_bytes, quantize_model
from infer.sampling import SamplingParams

CONFIGS = [(None, None), (8, 128), (4, 128), (4, 32)]


def git_commit():
    cmd = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() or "unknown"


def decode_rate(model, tokenizer, new_tokens, repeats):
    ids = tokenizer("Write a short story about a lighthouse.").input_ids
    params = SamplingParams(temperature=0, max_tokens=new_tokens, ignore_eos=True)
    generate(model, tokenizer, ids, params)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        generate(model, tokenizer, ids, params)
        times.append(time.perf_counter() - start)
    return round(new_tokens / statistics.median(times), 2)


def fp16_mib(model_dir, bits, group_size):
    # Memory only: the same weights stored in float16 (what the GPU runs), as a second baseline.
    model = load_model(model_dir, torch.float16)
    if bits:
        quantize_model(model, bits, group_size)
    return round(model_bytes(model) / 2**20, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--ppl-tokens", type=int, default=8192)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    tokenizer = load_tokenizer(model_dir)
    eval_ids = tokenizer(load_wikitext2_test()[:60000]).input_ids[: args.ppl_tokens]

    rows = []
    for bits, group_size in CONFIGS:
        model = load_model(model_dir)
        if bits:
            quantize_model(model, bits, group_size)
        row = {
            "weights": f"int{bits}" if bits else "float32",
            "group_size": group_size,
            "memory_mib": round(model_bytes(model) / 2**20, 1),
            "memory_mib_fp16": fp16_mib(model_dir, bits, group_size),
            "perplexity": round(perplexity(model, eval_ids, window=512), 3),
            "tokens_per_s": decode_rate(model, tokenizer, args.new_tokens, args.repeats),
        }
        print(row)
        rows.append(row)
        # Free each model before loading the next; two at once is tight on 8 GB.
        del model
        gc.collect()

    result = {
        "commit": git_commit(),
        "device": "cpu",
        "machine": platform.platform(),
        "torch": torch.__version__,
        "activations": "float32",
        "perplexity_tokens": len(eval_ids),
        "perplexity_window": 512,
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
