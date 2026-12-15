import json
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer
from test_metrics import rejected_pair

from canary_vllm.api import application
from canary_vllm.artifacts import Journal, read_json
from canary_vllm.config import MODEL
from canary_vllm.traffic import TrafficRecorder, load_trace, seal_trace


@pytest.mark.replay
async def test_gateway_links_zero_sequence_to_outcome(tmp_path):
    recorder = TrafficRecorder(tmp_path, MODEL, link_outcomes=True)
    journal = Journal(tmp_path, "linked-capture")
    journal.state["serving"] = True
    seen = []

    class Router:
        async def dispatch(self, payload, user, stratum, sink, *, request_id):
            seen.append(request_id)
            return rejected_pair()["a"]

    async with TestClient(TestServer(application(journal, Router(), recorder=recorder))) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": MODEL, "messages": [{"role": "user", "content": "original"}]},
        )
        assert response.status == 400
    recorder.close()
    assert seen == ["trace-0"]


@pytest.mark.replay
def test_sealed_replay_excludes_only_observed_baseline_input_rejections(tmp_path):
    recorder = TrafficRecorder(tmp_path, MODEL, link_outcomes=True)
    start = time.monotonic_ns()
    for i in range(19):
        recorder.writer.append(
            received_unix_ns=time.time_ns(),
            received_monotonic_ns=start + i * 1_000_000,
            method="POST",
            target="/v1/chat/completions",
            http_version="HTTP/1.1",
            headers=[],
            body=json.dumps(
                {"model": MODEL, "messages": [{"role": "user", "content": str(i)}]}
            ).encode(),
            client=("localhost", 1),
        )
    recorder.close()
    rejected = rejected_pair()["a"]
    outcomes = [
        {
            "request_id": "trace-0",
            "baseline_release_id": "base",
            "releases": {"a": "base"},
            "a": rejected,
        },
        {
            "request_id": "trace-1",
            "baseline_release_id": "base",
            "releases": {"b": "new"},
            "b": rejected,
        },
        {
            "request_id": "trace-2",
            "baseline_release_id": "base",
            "releases": {"a": "base"},
            "a": {**rejected, "upstream_status": 500},
        },
    ]
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in outcomes))
    raw = (tmp_path / "traffic/live/requests.jsonl").read_bytes()
    identity = seal_trace(tmp_path)
    records = load_trace(tmp_path, identity)
    assert len(records) == 18
    assert records[0]["sequence"] == 1 and records[1]["sequence"] == 2
    assert (tmp_path / "traffic/live/requests.jsonl").read_bytes() == raw
    manifest = read_json(tmp_path / "traffic/sealed" / identity / "manifest.json")
    assert manifest["excluded_context_requests"] == 1
    with pytest.raises(ValueError, match="at least 16"):
        seal_trace(tmp_path, limit=15)
