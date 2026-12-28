import argparse
import sys
import time

import torch

from infer.generate import generate
from infer.loader import load_model, load_tokenizer, resolve_model_dir
from infer.sampling import SamplingParams

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a Qwen2.5 model.")
    parser.add_argument("prompt")
    parser.add_argument(
        "--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hub repo id or local directory"
    )
    parser.add_argument("--raw", action="store_true", help="skip the chat template")
    parser.add_argument("--max-tokens", type=int, default=128)
    # Sampling defaults are the ones in the model's generation_config.json.
    parser.add_argument("--temperature", type=float, default=0.7, help="0 means greedy")
    parser.add_argument("--top-k", type=int, default=20, help="0 disables")
    parser.add_argument("--top-p", type=float, default=0.8, help="1.0 disables")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="1.0 disables")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stop", action="append", default=[], help="stop string, repeatable")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--dtype", choices=DTYPES, default="float32")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()

    try:
        params = SamplingParams(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            max_tokens=args.max_tokens,
            stop=tuple(args.stop),
        )
    except ValueError as e:
        parser.error(str(e))

    model_dir = resolve_model_dir(args.model)
    model = load_model(model_dir, DTYPES[args.dtype], args.device)
    tokenizer = load_tokenizer(model_dir)
    if args.raw:
        prompt_ids = tokenizer(args.prompt).input_ids
    else:
        messages = [{"role": "user", "content": args.prompt}]
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False
        )

    start = time.perf_counter()
    result = generate(model, tokenizer, prompt_ids, params, use_cache=not args.no_cache)
    elapsed = time.perf_counter() - start
    print(result.text)
    # Stats go to stderr so the generated text can be piped on its own.
    print(
        f"[{len(prompt_ids)} prompt tokens, {len(result.token_ids)} generated, "
        f"{elapsed:.2f}s, finish_reason={result.finish_reason}]",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
