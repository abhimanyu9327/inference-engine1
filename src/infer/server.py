import argparse
import asyncio
import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from infer.engine import Engine
from infer.loader import load_model, load_tokenizer, resolve_model_dir
from infer.sampling import SamplingParams


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 16
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: list[str] = []
    ignore_eos: bool = False
    stream: bool = False


@dataclass
class Update:
    text: str = ""
    finish_reason: str | None = None
    num_tokens: int = 0
    error: str | None = None


def stable_text(text: str, stops: tuple[str, ...]) -> str:
    """The part of text that is safe to send now.

    Holds back a trailing half-decoded character ("\\ufffd") and any ending that could be the
    start of a stop string, since the next token may complete it and the text would be cut there.
    """
    text = text.rstrip("\ufffd")
    hold = 0
    for stop in stops:
        for n in range(min(len(stop) - 1, len(text)), hold, -1):
            if text.endswith(stop[:n]):
                hold = n
                break
    return text[: len(text) - hold]


class EngineWorker:
    """Runs the engine on one background thread. HTTP handlers talk to it through queues."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> asyncio.Queue:
        updates: asyncio.Queue = asyncio.Queue()
        self.inbox.put((prompt_ids, params, asyncio.get_running_loop(), updates))
        return updates

    def run(self) -> None:
        streams = {}
        while True:
            # Wait for work when idle; otherwise take whatever has arrived and keep stepping.
            while not self.engine.scheduler.has_unfinished() or not self.inbox.empty():
                prompt_ids, params, loop, updates = self.inbox.get()
                try:
                    seq = self.engine.add_request(prompt_ids, params)
                except ValueError as e:
                    loop.call_soon_threadsafe(updates.put_nowait, Update(error=str(e)))
                    continue
                streams[id(seq)] = [loop, updates, ""]

            for seq in self.engine.step():
                stream = streams[id(seq)]
                loop, updates, sent = stream
                done = seq.finish_reason is not None
                text = seq.text if done else stable_text(seq.text, seq.params.stop)
                update = Update(text[len(sent) :], seq.finish_reason, len(seq.output_ids))
                stream[2] = text
                # asyncio queues aren't thread-safe; hand the put to the event loop's thread.
                loop.call_soon_threadsafe(updates.put_nowait, update)
                if done:
                    del streams[id(seq)]


def create_app(worker: EngineWorker, model_name: str) -> FastAPI:
    app = FastAPI()
    tokenizer = worker.engine.tokenizer

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest):
        try:
            params = SamplingParams(
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                seed=request.seed,
                max_tokens=request.max_tokens,
                stop=tuple(request.stop),
                ignore_eos=request.ignore_eos,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        prompt_ids = tokenizer(request.prompt).input_ids
        updates = worker.submit(prompt_ids, params)
        # Wait for the first update before answering, so a rejected request gets a real 400.
        first = await updates.get()
        if first.error is not None:
            raise HTTPException(status_code=400, detail=first.error)

        completion_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def body(text: str, finish_reason: str | None) -> dict:
            return {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
            }

        async def all_updates():
            update = first
            yield update
            while update.finish_reason is None:
                update = await updates.get()
                yield update

        if request.stream:

            async def events():
                async for update in all_updates():
                    yield f"data: {json.dumps(body(update.text, update.finish_reason))}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        text = ""
        async for update in all_updates():
            text += update.text
        response = body(text, update.finish_reason)
        response["usage"] = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": update.num_tokens,
            "total_tokens": len(prompt_ids) + update.num_tokens,
        }
        return response

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve /v1/completions over HTTP.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    model = load_model(model_dir, getattr(torch, args.dtype), args.device)
    engine = Engine(model, load_tokenizer(model_dir))
    uvicorn.run(create_app(EngineWorker(engine), args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
