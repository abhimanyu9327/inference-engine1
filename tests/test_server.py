import json

import pytest
from fastapi.testclient import TestClient

from infer.engine import Engine
from infer.generate import generate
from infer.sampling import SamplingParams
from infer.server import EngineWorker, create_app, stable_text

PROMPT = "The three primary colors are"


@pytest.fixture(scope="module")
def client(model, tokenizer):
    engine = Engine(model, tokenizer, num_blocks=64, max_num_batched_tokens=256)
    with TestClient(create_app(EngineWorker(engine), "test-model")) as client:
        yield client


def test_stable_text_holds_back_unfinished_parts():
    assert stable_text("hello wor", ("world",)) == "hello "
    assert stable_text("caf\ufffd", ()) == "caf"
    assert stable_text("hello", ("xyz",)) == "hello"


def test_completion_matches_generate(client, model, tokenizer):
    request = {"prompt": PROMPT, "max_tokens": 20, "temperature": 0}
    body = client.post("/v1/completions", json=request).json()
    params = SamplingParams(temperature=0, max_tokens=20)
    expected = generate(model, tokenizer, tokenizer(PROMPT).input_ids, params)
    assert body["choices"][0]["text"] == expected.text
    assert body["choices"][0]["finish_reason"] == expected.finish_reason
    assert body["usage"]["completion_tokens"] == len(expected.token_ids)


def test_streaming_matches_generate(client, model, tokenizer):
    # ", and" spans two tokens, so the "," must be held back until " and" shows it's a stop.
    params = SamplingParams(temperature=0, max_tokens=30, stop=(", and",))
    expected = generate(model, tokenizer, tokenizer(PROMPT).input_ids, params)
    request = {"prompt": PROMPT, "max_tokens": 30, "temperature": 0, "stop": [", and"]}
    with client.stream("POST", "/v1/completions", json={**request, "stream": True}) as response:
        events = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e)["choices"][0] for e in events[:-1]]
    assert len(chunks) > 1
    assert "".join(c["text"] for c in chunks) == expected.text
    assert chunks[-1]["finish_reason"] == "stop"


def test_bad_requests_get_400(client):
    # Too long for the cache, invalid sampling value, empty prompt.
    for request in [
        {"prompt": PROMPT, "max_tokens": 1000},
        {"prompt": PROMPT, "top_p": 1.5},
        {"prompt": ""},
    ]:
        assert client.post("/v1/completions", json=request).status_code == 400
    # The engine thread survived and still serves normal requests.
    assert client.post("/v1/completions", json={"prompt": PROMPT}).status_code == 200
