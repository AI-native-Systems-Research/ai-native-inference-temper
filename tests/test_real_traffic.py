import asyncio
import json
import time
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from canary_vllm.api import application
from canary_vllm.artifacts import Journal, atomic_json, read_json
from canary_vllm.benchmark import infer
from canary_vllm.coding_workload import opencode_config, resolved_result, workload_status
from canary_vllm.config import MODEL, Policy
from canary_vllm.rollout import Controller
from canary_vllm.traffic import TrafficRecorder, load_trace, replay_trace, seal_trace


def test_coding_agent_budget_leaves_room_for_tool_output_and_compaction():
    config = opencode_config("http://gateway", "private", "task")
    limit = config["provider"]["canary"]["models"][MODEL]["limit"]
    assert limit["context"] == 16384 and limit["output"] == 4096
    assert limit["input"] + limit["output"] <= limit["context"]
    assert limit["input"] - config["compaction"]["reserved"] == 8192
    assert config["compaction"]["auto"] is True
    assert config["tool_output"] == {"max_lines": 100, "max_bytes": 4096}


def trace_fixture(root):
    recorder = TrafficRecorder(root, MODEL)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Fix the failing test"}],
        "tools": [
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
        ],
        "max_tokens": 512,
        "temperature": 0,
        "stream": True,
    }
    body = json.dumps(payload).encode()
    start = time.monotonic_ns()
    for i in range(16):
        recorder.writer.append(
            received_unix_ns=time.time_ns(),
            received_monotonic_ns=start + i * 1_000_000,
            method="POST",
            target="/v1/chat/completions",
            http_version="HTTP/1.1",
            headers=[("Authorization", "Bearer never-publish"), ("X-Canary-User", "coding-task")],
            body=body,
            client=("localhost", 1),
        )
    recorder.close()
    return seal_trace(root), payload


@pytest.mark.replay
async def test_plugin_capture_sealing_and_concurrent_replay(tmp_path, monkeypatch):
    identity, payload = trace_fixture(tmp_path)
    records = load_trace(tmp_path, identity)
    assert records[0]["headers"][0]["value"] is None
    assert records[0]["headers"][0]["redacted"]
    assert seal_trace(tmp_path) == identity
    seen = []

    async def fake_infer(session, endpoint, body, request_id, stratum, timeout):
        seen.append((time.monotonic(), body))
        await asyncio.sleep(0.03)
        return {"request_id": request_id, "error": None}

    monkeypatch.setattr("canary_vllm.traffic.infer", fake_infer)
    result = await replay_trace(tmp_path, identity, None, "http://localhost:9999")
    assert len(result) == 16 and seen[-1][0] - seen[0][0] < 0.2
    assert all(
        body["tools"] == payload["tools"] and body["max_tokens"] == 512 and "ignore_eos" not in body
        for _, body in seen
    )
    (tmp_path / "traffic/sealed" / identity / "requests.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="changed"):
        load_trace(tmp_path, identity)


async def test_tool_only_stream_and_scoped_traffic_token(tmp_path):
    packets = [
        {
            "id": "call-response",
            "choices": [{"index": 0, "delta": {"reasoning_content": "Inspect the file"}}],
        },
        {
            "id": "call-response",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call1",
                                "type": "function",
                                "function": {"name": "read", "arguments": '{"path":'},
                            }
                        ]
                    },
                }
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a.py"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 8}},
    ]

    async def upstream(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for p in packets:
            await response.write(("data: " + json.dumps(p) + "\n\n").encode())
            await asyncio.sleep(0.005)
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", upstream)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", 0)
    await site.start()
    endpoint = "http://localhost:" + str(site._server.sockets[0].getsockname()[1])
    async with aiohttp.ClientSession() as session:

        async def dispatch(payload, user, stratum, sink):
            return await infer(session, endpoint, payload, sink=sink)

        journal = Journal(tmp_path, "protocol")
        journal.state["serving"] = True
        gateway = web.AppRunner(
            application(
                journal,
                SimpleNamespace(dispatch=dispatch),
                token="control",
                traffic_token="inference",
            )
        )
        await gateway.setup()
        front = web.TCPSite(gateway, "localhost", 0)
        await front.start()
        url = "http://localhost:" + str(front._server.sockets[0].getsockname()[1])
        try:
            direct = await infer(session, endpoint, {"stream": True})
            assert direct["error"] is None and direct["tpot"] > 0 and direct["text"] == ""
            async with session.post(
                url + "/v1/chat/completions",
                headers={"Authorization": "Bearer inference"},
                json={"model": MODEL, "messages": [], "max_tokens": 512, "stream": False},
            ) as response:
                value = await response.json()
                assert response.status == 200
                assert (
                    value["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                    == '{"path":"a.py"}'
                )
                assert value["choices"][0]["finish_reason"] == "tool_calls"
            async with session.post(
                url + "/api/review", headers={"Authorization": "Bearer inference"}, json={}
            ) as response:
                assert response.status == 401
        finally:
            await gateway.cleanup()
    await runner.cleanup()


def test_real_benchmark_config_and_official_score_required(tmp_path):
    config = opencode_config("http://lsf:8765", "inference-only", "task1")
    assert config["enabled_providers"] == ["canary"]
    assert config["small_model"] == config["model"] == "canary/" + MODEL
    with pytest.raises(RuntimeError, match="not a score"):
        resolved_result(tmp_path, "real-task")
    report = tmp_path / "logs/run_evaluation/test/model/real-task/report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"real-task": {"resolved": False}}))
    assert resolved_result(tmp_path, "real-task")[0] is False


async def test_workload_reports_shutdown_and_controller_detects_expired_heartbeat(tmp_path):
    async with workload_status(tmp_path, {"status": "running"}):
        assert read_json(tmp_path / "benchmark.json")["status"] == "running"
    assert read_json(tmp_path / "benchmark.json")["status"] == "stopped"
    atomic_json(tmp_path / "benchmark.json", {"status": "running", "updated_at": time.time() - 100})
    journal = Journal(tmp_path, "expired-workload")
    controller = SimpleNamespace(
        policy=Policy(),
        simulate=False,
        stop=asyncio.Event(),
        abort=asyncio.Event(),
        journal=journal,
    )
    await asyncio.wait_for(Controller.load(controller), 1)
    assert controller.abort.is_set()
