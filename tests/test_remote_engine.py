import asyncio
import builtins
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from canary_vllm.artifacts import Journal
from canary_vllm.config import SNAPSHOT, Policy
from canary_vllm.engine import validate_model
from canary_vllm.remote_engine import RemoteEngine
from canary_vllm.rollout import Controller
from canary_vllm.serving_worker import application


@pytest.mark.parametrize("stale_release", [False, True])
async def test_controller_recovery_finishes_warmup_before_marking_ready(
    tmp_path, monkeypatch, stale_release
):
    journal = Journal(tmp_path, "recovery")
    journal.state["gpus"]["a"] = {}
    remote = RemoteEngine("a", "http://worker", "private", None, lambda **fields: None)
    release = {"id": "baseline"}
    remote.release = release
    controller = Controller({"a": remote}, SimpleNamespace(), journal, None, Policy(), release)
    warming, finish = asyncio.Event(), asyncio.Event()

    async def start(value):
        assert value == release
        remote.status = "warming"

    async def warm(side, name, rps, *, recovery=False):
        assert side == "a" and recovery
        assert remote.status == "warming"
        warming.set()
        await finish.wait()

    monkeypatch.setattr(remote, "start", start)
    monkeypatch.setattr(controller, "warm_direct", warm)
    response = AsyncMock(
        return_value={
            "info": {},
            "status": "offline",
            "release": release if stale_release else None,
        }
    )
    monkeypatch.setattr(remote, "request", response)
    assert (await remote.telemetry())["status"] == "loading"
    await warming.wait()
    assert remote.status == "warming"
    assert (await remote.telemetry())["status"] == "loading"
    recovery = remote.recovery
    assert recovery and not recovery.done()
    finish.set()
    await recovery
    response.return_value = {"info": {}, "status": "ready", "release": release}
    assert (await remote.telemetry())["status"] == "ready"
    assert journal.state["gpus"]["a"]["status"] == "ready"
    assert [e["type"] for e in journal.events] == [
        "gpu_recovery_started",
        "gpu_ready",
        "gpu_recovery_completed",
    ]


@pytest.mark.parametrize("worker_release", [None, {"id": "baseline"}])
async def test_worker_loading_does_not_start_competing_recovery(monkeypatch, worker_release):
    remote = RemoteEngine("a", "http://worker", "private", None, lambda **fields: None)
    remote.release = {"id": "baseline"}
    monkeypatch.setattr(
        remote,
        "request",
        AsyncMock(return_value={"info": {}, "status": "loading", "release": worker_release}),
    )
    assert (await remote.telemetry())["status"] == "loading"
    assert remote.recovery is None


async def test_child_death_with_retained_release_recovers_through_real_worker_rpc(monkeypatch):
    class ChildEngine(Engine):
        alive = True

        async def healthy(self):
            return self.alive and self.release is not None

        async def start(self, release):
            await super().start(release)
            self.alive = True

    state = {}
    engine = ChildEngine(state)
    monkeypatch.setattr("canary_vllm.serving_worker.telemetry", AsyncMock(return_value=Engine.info))
    async with aiohttp.ClientSession() as session:
        async with TestClient(TestServer(application(engine, session, "private", state))) as server:
            remote = RemoteEngine(
                "a", str(server.make_url("")), "private", session, lambda **fields: None
            )
            release = {"id": "baseline"}
            await remote.start(release)
            remote.mark_ready()
            engine.alive = False  # A dead child retains Engine.release in production.
            assert engine.release == release
            assert (await remote.telemetry())["status"] == "loading"
            recovery = remote.recovery
            assert recovery is not None
            await recovery
            assert engine.starts == [release, release]
            assert await remote.healthy()
            assert remote.status == "warming"
            remote.mark_ready()
            assert (await remote.telemetry())["status"] == "ready"


async def test_recovery_does_not_block_telemetry_and_is_cancelled_on_stop(monkeypatch):
    remote = RemoteEngine("a", "http://worker", "private", None, lambda **fields: None)
    remote.release = {"id": "baseline"}
    started, finish = asyncio.Event(), asyncio.Event()

    async def start(release):
        async with remote.lock:
            started.set()
            await finish.wait()

    monkeypatch.setattr(remote, "start", start)
    monkeypatch.setattr(
        remote,
        "request",
        AsyncMock(return_value={"info": {}, "status": "offline", "release": None}),
    )
    async with asyncio.timeout(1):
        assert (await remote.telemetry())["status"] == "loading"
        await started.wait()
        assert (await remote.telemetry())["status"] == "loading"
        await remote.stop()
    assert remote.recovery.cancelled()
    assert remote.release is None


async def test_explicit_candidate_start_cancels_queued_baseline_recovery(monkeypatch):
    state = {}
    engine = Engine(state)

    async def hardware(device):
        return {"uuid": "gpu"}

    monkeypatch.setattr("canary_vllm.serving_worker.telemetry", hardware)
    async with aiohttp.ClientSession() as session:
        async with TestClient(TestServer(application(engine, session, "private", state))) as server:
            remote = RemoteEngine(
                "a", str(server.make_url("")), "private", session, lambda **fields: None
            )
            baseline, candidate = {"id": "baseline"}, {"id": "candidate"}
            await remote.start(baseline)
            engine.release = None
            await remote.telemetry()
            recovery = remote.recovery
            await remote.start(candidate)
            assert recovery.cancelled()
            assert remote.release == engine.release == candidate
            assert engine.starts == [baseline, candidate]


async def test_explicit_start_cancels_controller_recovery_during_warmup(tmp_path, monkeypatch):
    state = {}
    engine = Engine(state)
    journal = Journal(tmp_path, "recovery-race")
    journal.state["gpus"]["a"] = {}
    warming = asyncio.Event()

    async def hardware(device):
        return {"uuid": "gpu"}

    async def warm(*args, **kwargs):
        warming.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("canary_vllm.serving_worker.telemetry", hardware)
    async with aiohttp.ClientSession() as session:
        async with TestClient(TestServer(application(engine, session, "private", state))) as server:
            remote = RemoteEngine(
                "a", str(server.make_url("")), "private", session, lambda **f: None
            )
            baseline, candidate = {"id": "baseline"}, {"id": "candidate"}
            controller = Controller(
                {"a": remote}, SimpleNamespace(), journal, session, Policy(), baseline
            )
            monkeypatch.setattr(controller, "warm_direct", warm)
            await remote.start(baseline)
            engine.release = None
            await remote.telemetry()
            await warming.wait()
            recovery = remote.recovery
            await remote.start(candidate)
            assert recovery.cancelled()
            assert remote.release == engine.release == candidate
            assert engine.starts == [baseline, baseline, candidate]


class Engine:
    device = "0"
    info = {"name": "NVIDIA H100", "memory_total_mb": 81920}

    def __init__(self, state):
        self.release = None
        self.state = state
        self.starts = []
        self.endpoint = ""

    async def start(self, release):
        self.starts.append(release)
        self.release = release
        self.state["status"] = "warming"

    async def stop(self):
        self.release = None

    async def healthy(self):
        return self.release is not None


async def test_independent_replicas_and_recovery_preserve_loaded_release(monkeypatch):
    async def telemetry(device):
        return Engine.info

    monkeypatch.setattr("canary_vllm.serving_worker.telemetry", telemetry)
    state_a, state_b = {}, {}
    a, b = Engine(state_a), Engine(state_b)
    async with aiohttp.ClientSession(headers={"Authorization": "Bearer private"}) as session:
        async with (
            TestClient(TestServer(application(a, session, "private", state_a))) as server_a,
            TestClient(TestServer(application(b, session, "private", state_b))) as server_b,
        ):
            remote_a = RemoteEngine(
                "a", str(server_a.make_url("")), "private", session, lambda **value: None
            )
            remote_b = RemoteEngine(
                "b", str(server_b.make_url("")), "private", session, lambda **value: None
            )
            release = {"id": "approved-release"}
            await remote_a.start(release)
            await remote_b.start(release)
            assert (await remote_b.telemetry())["status"] == "warming"
            remote_b.mark_ready()
            assert (await remote_b.telemetry())["status"] == "ready"
            await remote_a.stop()
            assert not await remote_a.healthy()
            assert await remote_b.healthy()
            b.release = None
            info = await remote_b.telemetry()
            assert info["status"] == "loading"
            await remote_b.recovery
            info = await remote_b.telemetry()
            assert info["release"] == release
            assert b.starts == [release, release]


async def test_serving_control_and_inference_require_engine_credential():
    state = {}
    engine = Engine(state)
    async with aiohttp.ClientSession() as session:
        async with TestClient(TestServer(application(engine, session, "private", state))) as client:
            assert (await client.get("/healthz")).status == 200
            assert (
                await client.post("/engine/start", json={"release": {"id": "v1"}})
            ).status == 401
            assert (await client.post("/v1/chat/completions", json={})).status == 401
            assert engine.starts == []


async def test_retried_release_does_not_restart_a_healthy_replica():
    state = {}
    engine = Engine(state)
    async with aiohttp.ClientSession() as session:
        async with TestClient(TestServer(application(engine, session, "private", state))) as client:
            for _ in range(2):
                response = await client.post(
                    "/engine/start",
                    json={"release": {"id": "v1"}},
                    headers={"Authorization": "Bearer private"},
                )
                assert response.status == 200
            assert engine.starts == [{"id": "v1"}]


async def test_remote_inference_proxy_preserves_stream_and_upstream_errors():
    async def completion(request):
        payload = await request.json()
        if payload.get("bad"):
            return web.json_response({"error": {"code": "context_length_exceeded"}}, status=400)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", completion)
    async with TestServer(upstream) as server:
        engine = Engine({})
        engine.endpoint = str(server.make_url("")).rstrip("/")
        engine.release = {"id": "v1"}
        async with aiohttp.ClientSession() as session:
            async with TestClient(
                TestServer(application(engine, session, "private", {}))
            ) as client:
                headers = {"Authorization": "Bearer private"}
                async with client.post(
                    "/v1/chat/completions", json={}, headers=headers
                ) as response:
                    assert response.status == 200
                    assert "hello" in await response.text()
                async with client.post(
                    "/v1/chat/completions", json={"bad": True}, headers=headers
                ) as response:
                    assert response.status == 400
                    assert (await response.json())["error"]["code"] == "context_length_exceeded"


def test_cpu_coordinator_validates_model_without_importing_gpu_registries(tmp_path, monkeypatch):
    model = tmp_path / SNAPSHOT
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "text_config": {"num_experts": 128}})
    )
    monkeypatch.setattr("canary_vllm.engine.parameter_count", lambda path: 27_000_000_000)
    original = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name.startswith("vllm"):
            raise AssertionError("CPU validation imported vLLM")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_module)
    assert validate_model(model, "h100-80gb") == 27_000_000_000
