import json
import time

import aiohttp
import pytest
from aiohttp import web

from canary_vllm.artifacts import atomic_json
from canary_vllm.hub import RunHub, application
from canary_vllm.lsf_probe import collect, control, startup_status


def item(name, created, *, status="finished", active=(), live=False):
    return {
        "id": name,
        "created_at": created,
        "jobs": {},
        "active_roles": list(active),
        "queued_roles": ["production"] if status == "queued" else [],
        "status": status,
        "production_live": live,
        "events": [],
        "state": {
            "run_id": name,
            "phase": "aa" if live else "baseline_unresolved",
            "counts": {"candidate_selected": 0},
            "research": {},
        },
    }


def test_latest_defaults_to_newest_active_and_selection_is_exact(tmp_path):
    hub = RunHub(tmp_path)
    hub.connected = True
    hub.data = {
        "observed_at": time.time(),
        "runs": [
            item("canary-old", 1),
            item("canary-running", 2, status="running", active=("production",), live=True),
            item("canary-queued", 3, status="queued"),
        ],
    }
    assert hub.catalog()["default_run"] == "canary-queued"
    assert hub.snapshot("canary-old")["phase"] == "baseline_unresolved"
    assert hub.snapshot("canary-running")["mode"] == "live"
    with pytest.raises(web.HTTPNotFound):
        hub.snapshot("../../secret")
    hub.connected = False
    assert all(r["status"] == "unknown" for r in hub.catalog()["runs"])
    assert hub.snapshot("canary-running")["mode"] == "recording"
    assert not hub.snapshot("canary-running")["hub"]["production_live"]


def test_research_activity_does_not_relabel_finished_production(tmp_path):
    hub = RunHub(tmp_path)
    hub.connected = True
    hub.data = {
        "observed_at": time.time(),
        "runs": [item("canary-research", 1, status="running", active=("research",))],
    }
    state = hub.snapshot()
    assert state["phase"] == "baseline_unresolved" and state["mode"] == "recording"
    assert state["hub"]["research_live"] and not state["hub"]["production_live"]
    assert hub.catalog()["runs"][0]["status"] == "running"


def test_probe_uses_lsf_and_keeps_tokens_out_of_results(tmp_path, monkeypatch):
    running = tmp_path / "canary-running"
    running.mkdir()
    atomic_json(running / "jobs.json", {"production": 1, "research": 2})
    atomic_json(
        running / "state.json",
        {"phase": "aa", "updated_at": time.time(), "counts": {"candidate_selected": 0}},
    )
    (running / "access.token").write_text("never-return-this-secret")
    queued = tmp_path / "canary-queued"
    queued.mkdir()
    atomic_json(queued / "jobs.json", {"production": 3})
    monkeypatch.setattr(
        "canary_vllm.lsf_probe.job_states", lambda ids: {1: "RUN", 2: "PEND", 3: "PEND"}
    )
    result = collect(tmp_path)
    by_id = {r["id"]: r for r in result["runs"]}
    assert by_id["canary-running"]["production_live"]
    assert by_id["canary-running"]["active_roles"] == ["production"]
    assert by_id["canary-queued"]["status"] == "queued"
    assert "never-return-this-secret" not in json.dumps(result)
    atomic_json(running / "state.json", {"phase": "aa", "updated_at": time.time() - 120})
    assert not next(r for r in collect(tmp_path)["runs"] if r["id"] == "canary-running")[
        "production_live"
    ]
    atomic_json(running / "production-complete.json", {"phase": "inconclusive"})
    atomic_json(
        running / "report.json",
        {"phase": "inconclusive", "gpus": {"a": {"release": {"id": "preserved-baseline"}}}},
    )
    atomic_json(running / "state.json", {"phase": "inconclusive", "gpus": {"a": {"release": None}}})
    saved = next(r for r in collect(tmp_path)["runs"] if r["id"] == "canary-running")
    assert saved["state"]["gpus"]["a"]["release"]["id"] == "preserved-baseline"
    assert not saved["production_live"]


def test_probe_rejects_traversal_and_controls_for_finished_runs(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Invalid run"):
        control(tmp_path, "../elsewhere", "abort")
    run = tmp_path / "canary-old"
    run.mkdir()
    atomic_json(run / "jobs.json", {"production": 10})
    atomic_json(run / "state.json", {"phase": "complete", "updated_at": time.time()})
    monkeypatch.setattr("canary_vllm.lsf_probe.job_states", lambda ids: {10: "DONE"})
    with pytest.raises(ValueError, match="verified live"):
        control(tmp_path, run.name, "abort")


async def test_hub_opens_without_token_and_controls_target_selected_run(tmp_path):
    hub = RunHub(tmp_path)
    hub.connected = True
    hub.data = {
        "observed_at": time.time(),
        "runs": [
            item("canary-old", 1),
            item("canary-new", 2, status="running", active=("production",), live=True),
        ],
    }
    calls = []

    async def probe(run=None, action=None):
        if run:
            calls.append((run, action))
            return {"ok": True}
        return hub.data

    hub.probe = probe
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("test")
    runner = web.AppRunner(application(hub, static))
    await runner.setup()
    site = web.TCPSite(runner, "localhost", 0)
    await site.start()
    url = "http://localhost:" + str(site._server.sockets[0].getsockname()[1])
    try:
        async with aiohttp.ClientSession() as session:
            assert (await session.get(url + "/api/runs")).status == 200
            headers = {}
            response = await session.get(url + "/api/state?run=canary-old", headers=headers)
            assert (await response.json())["phase"] == "baseline_unresolved"
            assert (
                await session.post(url + "/api/control/abort?run=canary-old", headers=headers)
            ).status == 409
            assert (
                await session.post(url + "/api/control/pause?run=canary-new", headers=headers)
            ).status == 200
            assert calls == [("canary-new", "pause")]
            assert (
                await session.post(
                    url + "/api/control/abort?run=canary-new",
                    headers={**headers, "Origin": "https://unrelated.example"},
                )
            ).status == 403
            assert (
                await session.get(url + "/api/state?run=missing", headers=headers)
            ).status == 404
            assert (
                await session.get(url + "/api/runs", headers={"Host": "unrelated.example"})
            ).status == 403
    finally:
        await runner.cleanup()


def test_cpu_research_and_ephemeral_gpu_are_visible_before_production(tmp_path, monkeypatch):
    run = tmp_path / "canary-batch"
    run.mkdir()
    atomic_json(run / "jobs.json", {"research": 1})
    atomic_json(
        run / "research.json",
        {"compute": "cpu", "status": "warming", "started_at": 123, "gpu": {"status": "warming"}},
    )
    atomic_json(run / "gpu-job.json", {"job_id": 2, "status": "RUN"})
    monkeypatch.setattr("canary_vllm.lsf_probe.job_states", lambda ids: {1: "RUN", 2: "RUN"})
    result = collect(tmp_path)["runs"][0]
    assert result["status"] == "running"
    assert result["active_roles"] == ["research", "research_gpu"]
    assert result["state"]["phase"] == "research"
    assert result["state"]["gpus"]["a"]["status"] == "unallocated"
    assert "production" not in result["jobs"]
    assert result["state"]["research"]["gpu"]["job_id"] == 2
    assert (
        result["created_at"] == 123
    )  # Later research files must not make an old run look newly created.


def test_completed_rollout_still_has_live_serving_and_request_animation(tmp_path, monkeypatch):
    run = tmp_path / "canary-serving"
    run.mkdir()
    atomic_json(run / "jobs.json", {"production": 1})
    atomic_json(
        run / "state.json", {"phase": "complete", "serving": True, "updated_at": time.time()}
    )
    atomic_json(run / "rollout-complete.json", {"phase": "complete", "serving": True})
    monkeypatch.setattr("canary_vllm.lsf_probe.job_states", lambda ids: {1: "RUN"})
    observed = collect(tmp_path)["runs"][0]
    assert observed["production_live"] and observed["status"] == "running"
    assert observed["active_roles"] == ["production"]


def test_loading_engine_progress_does_not_claim_readiness(tmp_path, monkeypatch):
    run = tmp_path / "canary-startup"
    run.mkdir()
    (run / "logs").mkdir()
    log = run / "logs" / f"a-baseline-{time.time_ns()}.log"
    log.write_text("")
    atomic_json(run / "jobs.json", {"production": 1})
    atomic_json(
        run / "state.json",
        {
            "phase": "baseline",
            "updated_at": time.time(),
            "gpus": {"a": {"status": "loading", "release": None}},
        },
    )
    monkeypatch.setattr("canary_vllm.lsf_probe.job_states", lambda ids: {1: "RUN"})
    gpu = collect(tmp_path)["runs"][0]["state"]["gpus"]["a"]
    assert "first startup output" in gpu["startup"]["detail"]
    assert gpu["release"] is None and gpu["status"] == "loading"
    log.write_text("Loading safetensors checkpoint shards: 50%\n")
    assert "loading model weights" in startup_status(run, "a")["detail"]
    log.write_text("Application startup complete.\n")
    assert "waiting for the readiness check" in startup_status(run, "a")["detail"]
