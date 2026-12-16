import asyncio
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from canary_vllm.artifacts import atomic_json, read_json
from canary_vllm.config import Policy
from canary_vllm.gpu_jobs import BatchExecutor, submit_script, worker_script
from canary_vllm.gpu_worker import measurements


class Scheduler:
    def __init__(self):
        self.status = "PEND"
        self.calls = []
        self.environments = []

    def run(self, command, **kw):
        self.calls.append(command)
        if command[0] == "bsub":
            self.environments.append(kw["env"])
            return SimpleNamespace(
                returncode=0, stdout="Job <123> is submitted to default queue <normal>.", stderr=""
            )
        if command[0] == "bjobs":
            return SimpleNamespace(returncode=0, stdout=self.status, stderr="")
        if command[0] == "bkill":
            self.status = "EXIT"
            return SimpleNamespace(returncode=0)
        raise AssertionError(command)


async def submitted(executor):
    async with asyncio.timeout(2):
        while (
            not executor.active
            or not (executor.active / "submission.json").exists()
            or not read_json(executor.active / "submission.json", {}).get("job_id")
        ):
            await asyncio.sleep(0.001)
    return executor.active


def test_submission_receipt_reuses_id_without_duplicate_allocation(tmp_path, monkeypatch):
    scheduler = Scheduler()
    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", scheduler.run)
    script, receipt = tmp_path / "production.lsf", tmp_path / "production-job.json"
    script.write_text("reviewed script")
    assert submit_script(script, receipt) == submit_script(script, receipt) == 123
    assert len(scheduler.calls) == 1


def test_lsf_submissions_do_not_inherit_claude_configuration(tmp_path, monkeypatch):
    scheduler = Scheduler()
    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", scheduler.run)
    names = (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_OAUTH_TOKEN",
    )
    for name in names:
        monkeypatch.setenv(name, "private")
    script = tmp_path / "worker.lsf"
    script.write_text("reviewed script")
    submit_script(script, tmp_path / "receipt.json")
    assert not set(names).intersection(scheduler.environments[0])


def test_ambiguous_submission_is_not_retried(tmp_path, monkeypatch):
    script, receipt = tmp_path / "job.lsf", tmp_path / "receipt.json"
    script.write_text("run")
    calls = []

    def ambiguous(*args, **kw):
        calls.append(args)
        return SimpleNamespace(stdout="", stderr="transport interrupted", returncode=1)

    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", ambiguous)
    with pytest.raises(RuntimeError, match="No confirmed"):
        submit_script(script, receipt)
    with pytest.raises(RuntimeError, match="reconciliation"):
        submit_script(script, receipt)
    assert len(calls) == 1


def test_worker_request_is_single_gpu_bounded_and_shell_valid(tmp_path):
    text = worker_script(tmp_path, tmp_path / "batch", "80GB", 30)
    assert "num=1/host:mode=exclusive_process:gmodel=NVIDIAA100_SXM4_80GB" in text
    assert "#BSUB -W 30" in text and "#BSUB -q" not in text
    assert "codex exec" not in text and "unset CODEX_HOME" in text
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    with pytest.raises(ValueError):
        worker_script(tmp_path, tmp_path / "batch", "80GB", 121)


def test_reservation_reaches_production_and_worker_but_not_cpu_agent(tmp_path):
    import runpy

    render = runpy.run_path(str(Path(__file__).resolve().parents[1] / "lsf/submit.py"))["render"]
    args = (tmp_path, tmp_path / "run", tmp_path / "env", "commit")
    production = render(
        *args, "production", "a100-80gb", "/codex", "/model", reservation="team-capacity"
    )
    researcher = render(
        *args, "research", "a100-80gb", "/codex", "/model", reservation="team-capacity"
    )
    worker = worker_script(
        tmp_path, tmp_path / "batch", "a100-80gb", 30, reservation="team-capacity"
    )
    assert "#BSUB -U team-capacity" in production and "#BSUB -U team-capacity" in worker
    assert "#BSUB -U" not in researcher and "--reservation team-capacity" in researcher
    assert "#BSUB -gpu" not in researcher
    assert "num=2/host" in production and "num=1/host" in worker
    for script in (production, researcher, worker):
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    with pytest.raises(ValueError, match="reservation"):
        worker_script(
            tmp_path, tmp_path / "batch", "a100-80gb", 30, reservation="team-capacity\n#BSUB -n 128"
        )


async def test_completed_artifact_waits_for_gpu_release_and_serializes_jobs(tmp_path, monkeypatch):
    scheduler = Scheduler()
    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", scheduler.run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CANARY_LAB_TOKEN", "private")
    monkeypatch.setenv("CODEX_HOME", "/private/credential-dir")
    executor = BatchExecutor(tmp_path, "/model", Policy(), poll_seconds=0.002)
    status = []
    executor.on_status = lambda **value: status.append(value)
    task = asyncio.create_task(executor.run({"kind": "baseline"}))
    directory = await submitted(executor)
    scheduler.status = "RUN"
    atomic_json(
        directory / "complete.json",
        {"status": "complete", "records": [], "gpu": {"uuid": "card-one"}},
    )
    await asyncio.sleep(0.02)
    assert not task.done()  # Completion data cannot free the slot before LSF exits.
    with pytest.raises(RuntimeError, match="already"):
        await executor.run({"kind": "experiment"})
    scheduler.status = "DONE"
    assert (await task)["gpu"]["uuid"] == "card-one"
    assert status[-1]["status"] == "unallocated"
    assert executor.active is None
    assert "CANARY_LAB_TOKEN" not in scheduler.environments[0]
    assert "CODEX_HOME" not in scheduler.environments[0]
    assert "CUDA_VISIBLE_DEVICES" not in scheduler.environments[0]
    assert not any(c[0] == "bkill" for c in scheduler.calls)


async def test_controller_cancellation_kills_child_before_releasing_slot(tmp_path, monkeypatch):
    scheduler = Scheduler()
    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", scheduler.run)
    executor = BatchExecutor(tmp_path, "/model", Policy(), poll_seconds=0.002)
    task = asyncio.create_task(executor.run({"kind": "baseline"}))
    await submitted(executor)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ["bkill", "123"] in scheduler.calls
    assert read_json(tmp_path / "gpu-job.json")["status"] == "EXIT"
    assert executor.active is None


async def test_cancellation_during_submission_does_not_lose_job_id(tmp_path, monkeypatch):
    scheduler = Scheduler()
    entered, release = threading.Event(), threading.Event()

    def delayed(command, **kw):
        if command[0] == "bsub":
            entered.set()
            release.wait(2)
        return scheduler.run(command, **kw)

    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", delayed)
    executor = BatchExecutor(tmp_path, "/model", Policy(), poll_seconds=0.002)
    task = asyncio.create_task(executor.run({"kind": "baseline"}))
    while not entered.is_set():
        await asyncio.sleep(0.001)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ["bkill", "123"] in scheduler.calls
    assert read_json(tmp_path / "gpu-job.json")["status"] == "EXIT"


async def test_scheduler_failure_cannot_be_accepted_as_success(tmp_path, monkeypatch):
    scheduler = Scheduler()
    monkeypatch.setattr("canary_vllm.gpu_jobs.subprocess.run", scheduler.run)
    executor = BatchExecutor(tmp_path, "/model", Policy(), poll_seconds=0.002)
    task = asyncio.create_task(executor.run({"kind": "baseline"}))
    directory = await submitted(executor)
    atomic_json(directory / "complete.json", {"status": "complete"})
    scheduler.status = "EXIT"
    with pytest.raises(RuntimeError, match="EXIT"):
        await task
    assert executor.active is None


async def test_trial_uses_same_engine_and_abba_order(tmp_path, monkeypatch):
    engine = object()
    seen = []

    async def measured(
        root, current_engine, session, policy, release, split, index, progress, trace_id=None
    ):
        assert current_engine is engine
        seen.append((release["id"], split, policy.warmup_seconds))
        return {
            "release": release,
            "metrics": {"e2e_tps": 100 if release["id"] == "baseline" else 120},
        }

    monkeypatch.setattr("canary_vllm.gpu_worker.measure", measured)
    result = await measurements(
        tmp_path,
        engine,
        None,
        Policy(),
        {
            "kind": "trial",
            "index": 1,
            "baseline": {"id": "baseline"},
            "candidate": {"id": "candidate"},
        },
        lambda **kw: None,
    )
    assert len(result) == 4
    assert seen == [
        ("baseline", "validation", 180),
        ("candidate", "validation", 180),
        ("candidate", "confirmation", 180),
        ("baseline", "confirmation", 180),
    ]


async def test_warmup_completes_before_any_correctness_or_performance_measurement(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    from canary_vllm.gpu_worker import measure

    order = []

    async def warming(*args, **kw):
        assert kw["seconds"] == 180
        order.append("warmup")
        return {"status": "complete", "elapsed": 180, "samples": []}

    async def checks(*args, **kw):
        assert order == ["warmup"]
        order.append("correctness")
        return []

    async def replayed(*args, **kw):
        assert order == ["warmup", "correctness"]
        order.append("measure")
        return []

    monkeypatch.setattr("canary_vllm.gpu_worker.warmup", warming)
    monkeypatch.setattr("canary_vllm.gpu_worker.correctness", checks)
    monkeypatch.setattr("canary_vllm.gpu_worker.replay", replayed)
    engine = SimpleNamespace(
        start=AsyncMock(), stop=AsyncMock(), endpoint="local", info={"uuid": "same-card"}
    )
    await measure(
        tmp_path, engine, None, Policy(), {"id": "baseline"}, "validation", 1, lambda **kw: None
    )
    assert order == ["warmup", "correctness", "measure"]
    assert (tmp_path / "research/1-baseline-validation-warmup.json").exists()
    engine.stop.assert_awaited_once()


async def test_stale_controller_lease_cancels_gpu_work(tmp_path, monkeypatch):
    from canary_vllm.gpu_worker import run

    directory = tmp_path / "job"
    directory.mkdir()
    atomic_json(
        directory / "request.json",
        {"kind": "baseline", "gpu_kind": "a100-40gb", "policy": Policy().as_dict()},
    )
    atomic_json(directory / "lease.json", {"time": 0})

    async def slow_probe(kind):
        await asyncio.sleep(10)

    monkeypatch.setattr("canary_vllm.gpu_worker.one_gpu", slow_probe)
    # Do not replace pytest's process-wide signal handlers.
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *args: None)
    async with asyncio.timeout(1):
        with pytest.raises(asyncio.CancelledError):
            await run(tmp_path, directory)
    result = read_json(directory / "complete.json")
    assert result["status"] == "failed" and result["error"] == "Controller heartbeat expired"
