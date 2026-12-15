import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from canary_vllm.artifacts import Journal
from canary_vllm.config import Policy
from canary_vllm.gateway import Router
from canary_vllm.metrics import Observation


@pytest.mark.parametrize("selected", ["a", "b"])
@pytest.mark.parametrize(
    "case",
    [
        "retry",
        "recovering",
        "replacement",
        "different",
        "partial",
        "validation",
        "healthy",
        "capacity",
    ],
)
async def test_balanced_failover_is_bounded_and_preserves_evidence(
    tmp_path, monkeypatch, selected, case
):
    peer = "b" if selected == "a" else "a"
    engines = {side: SimpleNamespace(endpoint=side, release={"id": "same"}) for side in ("a", "b")}
    if case == "different":
        engines[peer].release = {"id": "different"}
    journal = Journal(tmp_path, "failover", "live")
    router = Router(engines, None, journal, Policy())
    router.mode = "balanced"
    monkeypatch.setattr(router, "selected", lambda user: selected)
    if case == "capacity":
        router.inflight[peer] = 64
    called, delivered = [], []

    async def infer(session, side, payload, request_id, stratum, sink, **kwargs):
        called.append(side)
        observation = Observation(request_id, stratum, time.monotonic())
        await asyncio.sleep(0.01)
        if side == selected and case != "healthy":
            if case in ("recovering", "replacement"):
                router.mode = (peer if case == "recovering" else selected) + "_only"
            observation.error = (
                "RuntimeError: HTTP 400: invalid input"
                if case == "validation"
                else "Connection failed"
            )
            if case == "partial":
                observation.first = observation.last = time.monotonic()
                observation.output_tokens = 2
                await sink(b"selected content", {"choices": [{"delta": {"content": "partial"}}]})
        else:
            observation.first = observation.last = time.monotonic()
            observation.output_tokens = 2
            await sink(b"peer content", {"choices": [{"delta": {"content": "response"}}]})
        observation.end = time.monotonic()
        return observation.as_dict()

    async def sink(raw, packet):
        delivered.append(raw)

    monkeypatch.setattr("canary_vllm.gateway.infer", infer)
    result = await router.dispatch({}, "user", "coding", sink)
    await asyncio.gather(*tuple(router.tasks))
    record = json.loads((tmp_path / "requests.jsonl").read_text())
    assert not router.pairs
    if case in ("retry", "recovering"):
        assert called == [selected, peer]
        assert delivered == [b"peer content"]
        assert result["error"] is None
        assert result["response_gpu"] == peer
        attempts = record[selected]["failover_attempts"]
        assert attempts[0]["error"] and attempts[1]["error"] is None
        assert result["latency"] > attempts[1]["latency"]
        assert result["ttft"] > attempts[1]["ttft"]
        assert journal.state["counts"]["fallbacks"] == 1
        events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert any(
            event["type"] == "request_dispatched"
            and event.get("retry")
            and event["sides"] == [peer]
            for event in events
        )
        assert any(
            event["type"] == "first_token" and event["gpu"] == peer and event["selected"]
            for event in events
        )
    else:
        assert called == [selected]
        assert "failover_attempts" not in record[selected]
        assert result["error"] is None if case == "healthy" else result["error"]
