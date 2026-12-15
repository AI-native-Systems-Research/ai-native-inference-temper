import json
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from canary_vllm.api import application
from canary_vllm.artifacts import Journal
from canary_vllm.benchmark import context_length_error
from canary_vllm.config import MODEL, Policy
from canary_vllm.gateway import Router

VLLM_MESSAGE = (
    "This model's maximum context length is 16384 tokens. However, you requested "
    "4096 output tokens and your prompt contains at least 12289 input tokens, "
    "for a total of at least 16385 tokens. Please reduce the length of the "
    "input prompt or the number of requested output tokens."
)
VLLM_ERROR = {
    "error": {
        "message": VLLM_MESSAGE,
        "type": "BadRequestError",
        "param": "input_tokens",
        "code": 400,
    }
}
PROMPT_ONLY_MESSAGE = (
    "This model's maximum context length is 16384 tokens. However, your prompt contains "
    "at least 16385 input tokens, which exceeds this limit even without any output tokens."
)
SUCCESS = [
    {"id": "completion", "choices": [{"index": 0, "delta": {"role": "assistant"}}]},
    {"id": "completion", "choices": [{"index": 0, "delta": {"content": "ok"}}]},
    {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
]


@asynccontextmanager
async def gateway(tmp_path, a, b=None, *, selected="a"):
    """Exercise real infer, Router and API against local fake upstreams."""
    journal = Journal(tmp_path, "context-errors")
    journal.state["serving"] = True
    received, captured = {}, []
    async with AsyncExitStack() as stack:
        session = await stack.enter_async_context(aiohttp.ClientSession())
        engines = {}
        for side, (status, body) in {"a": a, **({"b": b} if b else {})}.items():

            async def upstream(request, side=side, status=status, body=body):
                received[side] = await request.json()
                if status == 200:
                    stream = "".join("data: " + json.dumps(p) + "\n\n" for p in body)
                    return web.Response(
                        text=stream + "data: [DONE]\n\n", content_type="text/event-stream"
                    )
                return web.json_response(body, status=status)

            app = web.Application()
            app.router.add_post("/v1/chat/completions", upstream)
            server = await stack.enter_async_context(TestServer(app))
            engines[side] = SimpleNamespace(
                endpoint=str(server.make_url("")).rstrip("/"), release={"id": side}
            )
        router = Router(engines, session, journal, Policy())
        if b:
            router.mode, router.exposure = "mirror", 100 if selected == "b" else 0

        def capture(request, body):
            captured.append(json.loads(body))
            return len(captured) - 1

        client = await stack.enter_async_context(
            TestClient(
                TestServer(application(journal, router, recorder=SimpleNamespace(append=capture)))
            )
        )
        try:
            yield client, router, journal, received, captured
        finally:
            await router.drain()


async def complete(client, streaming):
    return await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "private prompt"}],
            "max_tokens": 4096,
            "stream": streaming,
        },
    )


@pytest.mark.parametrize("streaming", [False, True])
async def test_vllm_overflow_is_recoverable_and_preserves_failed_evidence(tmp_path, streaming):
    async with gateway(tmp_path, (400, VLLM_ERROR)) as (
        client,
        router,
        journal,
        received,
        captured,
    ):
        response = await complete(client, streaming)
        assert response.status == 400
        assert response.content_type == "application/json"
        error = (await response.json())["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == "context_length_exceeded"
        assert error["param"] == "input_tokens"
        assert all(value in error["message"] for value in ("16384", "at least 12289", "4096"))
        assert "private prompt" not in json.dumps(error)
        assert captured[0]["stream"] is streaming
        assert received["a"]["messages"] == captured[0]["messages"]
        assert received["a"]["max_tokens"] == 4096
        assert received["a"]["stream"] is True
        await router.drain()
        record = json.loads((tmp_path / "requests.jsonl").read_text())
        assert record["a"]["upstream_error"] == error
        assert record["a"]["upstream_status"] == 400
        assert record["a"]["error"] and record["a"]["first"] is None
        assert journal.state["counts"]["failures"] == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "status,body",
    [
        (500, VLLM_ERROR),
        (400, {"error": {"type": "BadRequestError", "message": "Invalid max_tokens: -1"}}),
        (400, {"error": {"type": "BadRequestError", "message": "tokens exceed a rate limit"}}),
        (400, {"error": {"type": "BadRequestError", "message": "Unsupported context format"}}),
        (400, {"error": VLLM_MESSAGE}),
        (400, [VLLM_ERROR]),
        (400, {"error": {"type": "BadRequestError", "message": {"text": VLLM_MESSAGE}}}),
        (400, {"error": {"type": "InternalServerError", "message": VLLM_MESSAGE}}),
        (200, [{"error": VLLM_ERROR["error"]}]),
    ],
)
async def test_unrelated_or_non_400_errors_stay_502(tmp_path, streaming, status, body):
    async with gateway(tmp_path, (status, body)) as (client, router, journal, _, _):
        response = await complete(client, streaming)
        assert response.status == 502
        assert isinstance((await response.json())["error"], str)
        await router.drain()
        record = json.loads((tmp_path / "requests.jsonl").read_text())
        assert "upstream_error" not in record["a"]
        assert record["a"]["error"]
        assert journal.state["counts"]["failures"] == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "selected,a,b,status,fallbacks",
    [
        ("b", (200, SUCCESS), (400, VLLM_ERROR), 200, 1),
        ("a", (200, SUCCESS), (400, VLLM_ERROR), 200, 0),
        ("a", (400, VLLM_ERROR), (200, SUCCESS), 400, 0),
        ("b", (400, VLLM_ERROR), (400, VLLM_ERROR), 400, 0),
        ("b", (400, VLLM_ERROR), (500, {"error": "failed"}), 502, 0),
        ("b", (500, {"error": "failed"}), (400, VLLM_ERROR), 400, 0),
    ],
)
async def test_selected_shadow_and_fallback_semantics(
    tmp_path, streaming, selected, a, b, status, fallbacks
):
    async with gateway(tmp_path, a, b, selected=selected) as (client, router, journal, _, _):
        response = await complete(client, streaming)
        assert response.status == status
        if status == 200:
            if streaming:
                text = await response.text()
                assert '"content": "ok"' in text and "[DONE]" in text
                assert "context_length_exceeded" not in text
            else:
                assert (await response.json())["choices"][0]["message"]["content"] == "ok"
        elif status == 400:
            assert (await response.json())["error"]["code"] == "context_length_exceeded"
        else:
            assert isinstance((await response.json())["error"], str)
        await router.drain()
        assert journal.state["counts"].get("fallbacks", 0) == fallbacks
        assert journal.state["counts"]["failures"] == 1
        pair = router.pairs[0]
        assert pair["selected"] == selected
        for side, upstream in (("a", a), ("b", b)):
            assert bool(pair[side]["error"]) == (upstream[0] != 200)
            assert ("upstream_error" in pair[side]) == (upstream == (400, VLLM_ERROR))


def test_context_error_is_bounded_and_does_not_echo_untrusted_fields():
    body = {
        "error": {
            **VLLM_ERROR["error"],
            "message": VLLM_MESSAGE + " secret=never-echo",
            "param": "secret=never-echo",
            "request": {"messages": ["secret=never-echo"]},
        }
    }
    error = context_length_error(400, json.dumps(body))
    assert error["param"] is None
    assert "secret" not in json.dumps(error)
    assert len(json.dumps(error)) < 512
    body["error"]["message"] = "secret=never-echo"
    body["error"]["code"] = "context_length_exceeded"
    error = context_length_error(400, json.dumps(body))
    assert error["code"] == "context_length_exceeded"
    assert "secret" not in json.dumps(error)
    assert context_length_error(400, json.dumps(body) + " " * 16384) is None
    assert context_length_error(400, VLLM_MESSAGE) is None
    assert context_length_error(400, "[") is None
    assert context_length_error(400, json.dumps(VLLM_ERROR).replace("16385", "16384")) is None


@pytest.mark.parametrize("streaming", [False, True])
async def test_sse_error_after_content_is_not_reclassified(tmp_path, streaming):
    packets = [*SUCCESS[:2], {"error": VLLM_ERROR["error"]}]
    async with gateway(tmp_path, (200, packets)) as (client, _, _, _, _):
        response = await complete(client, streaming)
        assert response.status == (200 if streaming else 502)
        text = await response.text()
        assert "context_length_exceeded" not in text
        if streaming:
            assert '"content": "ok"' in text and "[DONE]" in text


@pytest.mark.parametrize("streaming", [False, True])
async def test_prompt_only_vllm_034_error_is_recoverable(tmp_path, streaming):
    body = {"error": {**VLLM_ERROR["error"], "message": PROMPT_ONLY_MESSAGE + " secret"}}
    async with gateway(tmp_path, (400, body)) as (client, router, journal, _, _):
        response = await complete(client, streaming)
        assert response.status == 400
        error = (await response.json())["error"]
        assert error["code"] == "context_length_exceeded"
        assert "16384" in error["message"] and "at least 16385" in error["message"]
        assert "secret" not in json.dumps(error)
        await router.drain()
        record = json.loads((tmp_path / "requests.jsonl").read_text())
        assert record["a"]["upstream_error"] == error
        assert journal.state["counts"]["failures"] == 1
    body["error"]["message"] = PROMPT_ONLY_MESSAGE.replace("16385", "16384")
    assert context_length_error(400, json.dumps(body)) is None
