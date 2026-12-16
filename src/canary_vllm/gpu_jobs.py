"""CPU-side scheduler ownership: one bounded research allocation at a time."""

from __future__ import annotations

import asyncio
import fcntl
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Protocol

from .artifacts import atomic_json, read_json
from .hardware import gpu_kind, gpu_request

TERMINAL = {"DONE", "EXIT"}


class ResearchScheduler(Protocol):
    """Runtime adapter contract; job handles are opaque to the executor."""

    filename: str

    def render(self, root: Path, directory: Path, gpu: str, minutes: int) -> str: ...

    def submit(self, script: Path, receipt: Path) -> int | str: ...

    def status(self, job: int | str) -> str: ...

    def cancel(self, job: int | str) -> str | None: ...


def submission_environment():
    return {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "CUDA_VISIBLE_DEVICES",
            "CODEX_HOME",
            "CLAUDE_CONFIG_DIR",
            "OPENAI_API_KEY",
            "CANARY_GATEWAY_API_KEY",
            "CANARY_LAB_URL",
            "CANARY_LAB_TOKEN",
        }
        and not k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))
    }


def submit_script(script: Path, receipt: Path) -> int:
    # Persist intent first. An ambiguous submission must never be blindly retried.
    if receipt.exists():
        old = read_json(receipt, {})
        if old.get("job_id"):
            return int(old["job_id"])
        raise RuntimeError(f"Submission needs reconciliation before retry: {receipt}")
    atomic_json(receipt, {"status": "submitting", "script": str(script), "time": time.time()})
    with script.open() as file:
        result = subprocess.run(
            ["bsub"],
            stdin=file,
            env=submission_environment(),
            text=True,
            capture_output=True,
            timeout=30,
        )
    match = re.search(r"Job <(\d+)>", result.stdout)
    if not match:
        atomic_json(
            receipt, {"status": "unknown", "error": result.stderr[-1000:], "time": time.time()}
        )
        raise RuntimeError(f"No confirmed job ID; inspect {receipt} and bjobs before retrying")
    job = int(match.group(1))
    atomic_json(receipt, {"status": "PEND", "job_id": job, "time": time.time()})
    return job


def job_status(job: int) -> str:
    result = subprocess.run(
        ["bjobs", "-a", "-noheader", "-o", "stat", str(job)],
        text=True,
        capture_output=True,
        timeout=15,
    )
    return (
        result.stdout.strip().split()[0]
        if result.returncode == 0 and result.stdout.strip()
        else "UNKNOWN"
    )


def record_job(root: Path, role: str, job: int):
    with (root / ".job-registry.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        jobs = read_json(root / "jobs.json", {})
        jobs[role] = job
        atomic_json(root / "jobs.json", jobs)


def reservation_directive(reservation: str | None) -> str:
    if reservation is None:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", reservation):
        raise ValueError("Invalid LSF reservation ID")
    return f"#BSUB -U {reservation}"


def worker_script(root: Path, directory: Path, gpu: str, minutes: int, *, reservation=None) -> str:
    kind = gpu_kind(gpu)
    if not 1 <= minutes <= 120:
        raise ValueError("Expected a bounded GPU wall time, 1–120 minutes")
    repo = Path(__file__).resolve().parents[2]
    q = shlex.quote
    return f'''#!/usr/bin/env bash
#BSUB -J canary-gpu-{directory.name}
#BSUB -n 8
#BSUB -M 64GB
#BSUB -hl
#BSUB -W {minutes}
#BSUB -R "span[hosts=1]"
#BSUB -gpu "{gpu_request(kind, 1)}"
{reservation_directive(reservation)}
#BSUB -oo {q(str(directory / "lsf.out"))}
#BSUB -eo {q(str(directory / "lsf.err"))}
set -euo pipefail
umask 077
cd {q(str(repo))}
export PATH={q(str(Path(sys.executable).parent))}:"$PATH"
export PYTHONPATH={q(str(repo / "src"))}
export CANARY_SCRATCH="${{TMPDIR:-/tmp}}/canary-gpu-${{LSB_JOBID}}"
mkdir -p "$CANARY_SCRATCH"
export TMPDIR="$CANARY_SCRATCH"
export XDG_CACHE_HOME="$CANARY_SCRATCH/cache"
export PIP_CACHE_DIR="$CANARY_SCRATCH/pip"
export UV_CACHE_DIR="$CANARY_SCRATCH/uv"
export FLASHINFER_WORKSPACE_BASE="$CANARY_SCRATCH/flashinfer"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
unset CODEX_HOME CANARY_LAB_URL CANARY_LAB_TOKEN OPENAI_API_KEY CANARY_GATEWAY_API_KEY
exec {q(sys.executable)} -m canary_vllm.gpu_worker --run-dir {q(str(root))} --job-dir {q(str(directory))}
'''


class LsfScheduler:
    filename = "worker.lsf"

    def __init__(self, reservation=None):
        reservation_directive(reservation)
        self.reservation = reservation

    def render(self, root, directory, gpu, minutes):
        return worker_script(root, directory, gpu, minutes, reservation=self.reservation)

    def submit(self, script, receipt):
        return submit_script(script, receipt)

    def status(self, job):
        return job_status(job)

    def cancel(self, job):
        subprocess.run(["bkill", str(job)], capture_output=True, timeout=20)


class BatchExecutor:
    """Engine-compatible measurement cache; the controller itself never opens CUDA."""

    def __init__(
        self,
        root,
        model_path,
        policy,
        gpu="40GB",
        *,
        poll_seconds=10,
        reservation=None,
        scheduler: ResearchScheduler | None = None,
    ):
        self.root, self.model_path, self.policy, self.gpu = root, model_path, policy, gpu_kind(gpu)
        reservation_directive(reservation)
        self.reservation = reservation
        self.scheduler = scheduler or LsfScheduler(reservation)
        self.poll_seconds = poll_seconds
        self.on_status = lambda **fields: None
        self.on_progress = lambda value: None
        self.info = {}
        self.cache = {}
        self.active = None
        self.lock = asyncio.Lock()

    async def run(self, request, *, minutes=90):
        if self.lock.locked():
            raise RuntimeError("One research GPU job is already queued or running")
        async with self.lock:
            previous = read_json(self.root / "gpu-job.json", {})
            if previous and previous.get("status") not in TERMINAL:
                raise RuntimeError(
                    "Previous GPU submission is unresolved; refusing to request another GPU"
                )
            directory = self.root / "gpu-jobs" / uuid.uuid4().hex[:12]
            directory.mkdir(parents=True)
            request = {
                **request,
                "model_path": self.model_path,
                "policy": self.policy.as_dict(),
                "gpu_kind": self.gpu,
                "reservation": self.reservation,
            }
            atomic_json(directory / "request.json", request)
            atomic_json(directory / "lease.json", {"time": time.time()})
            script = directory / self.scheduler.filename
            script.write_text(self.scheduler.render(self.root, directory, self.gpu, minutes))
            atomic_json(
                self.root / "gpu-job.json", {"status": "submitting", "directory": str(directory)}
            )
            self.active = directory
            # Shield the handoff so cancellation cannot lose an accepted job ID.
            submission = asyncio.create_task(
                asyncio.to_thread(self.scheduler.submit, script, directory / "submission.json")
            )
            try:
                job = await asyncio.shield(submission)
                await self.wait(directory, job)
                value = read_json(directory / "complete.json")
                if not value or value.get("status") != "complete":
                    raise RuntimeError(
                        (value or {}).get("error", f"GPU job {job} did not complete successfully")
                    )
                self.info = value.get("gpu", {})
                return value
            finally:
                await asyncio.gather(submission, return_exceptions=True)
                await self.stop()

    async def wait(self, directory, job):
        finished_at = None
        while True:
            atomic_json(directory / "lease.json", {"time": time.time()})
            status = await asyncio.to_thread(self.scheduler.status, job)
            receipt = {
                "job_id": job,
                "status": status,
                "directory": str(directory),
                "updated_at": time.time(),
            }
            atomic_json(self.root / "gpu-job.json", receipt)
            progress = read_json(directory / "progress.json", {})
            self.on_status(
                **{
                    **progress.get("gpu", {}),
                    "job_id": job,
                    "job_status": status,
                    "status": "queued"
                    if status == "PEND"
                    else progress.get("status", status.lower()),
                }
            )
            self.on_progress(progress)
            if status in TERMINAL:
                finished_at = finished_at or time.monotonic()
                if read_json(directory / "complete.json") or time.monotonic() - finished_at > 30:
                    if status != "DONE":
                        value = read_json(directory / "complete.json", {})
                        raise RuntimeError(
                            value.get(
                                "error", f"GPU job {job} ended with {status}; see {directory}"
                            )
                        )
                    return
            await asyncio.sleep(self.poll_seconds)

    async def stop(self):
        if not self.active:
            return
        receipt = read_json(self.active / "submission.json", {})
        job = receipt.get("job_id")
        if not job:
            # Keep unresolved intent on disk; never submit a second allocation.
            return
        status = await asyncio.to_thread(self.scheduler.status, job)
        if status not in TERMINAL:
            cancelled = await asyncio.to_thread(self.scheduler.cancel, job)
            status = cancelled if cancelled in TERMINAL else status
            deadline = time.monotonic() + 60
            while status not in TERMINAL and time.monotonic() < deadline:
                await asyncio.sleep(2)
                status = await asyncio.to_thread(self.scheduler.status, job)
        atomic_json(
            self.root / "gpu-job.json",
            {
                "job_id": job,
                "status": status,
                "directory": str(self.active),
                "updated_at": time.time(),
            },
        )
        if status not in TERMINAL:
            raise RuntimeError(
                f"GPU job {job} has not confirmed release ({status}); no more allocations allowed"
            )
        self.active = None
        self.on_status(
            status="unallocated",
            job_id=None,
            job_status=status,
            release=None,
            utilization=0,
            memory_used_mb=0,
        )

    async def prepare(self, baseline, candidate, index, trace_id=None):
        if self.policy.traffic_mode == "opencode" and not trace_id:
            from .traffic import seal_trace

            trace_id = await asyncio.to_thread(seal_trace, self.root)
        value = await self.run(
            {
                "kind": "trial",
                "baseline": baseline,
                "candidate": candidate,
                "index": index,
                "trace_id": trace_id,
            }
        )
        self.cache = {(r["release"]["id"], r["split"], index): r for r in value["records"]}

    async def measure(self, release, *, split, index):
        key = (release["id"], split, index)
        if key not in self.cache:
            if split != "baseline":
                raise RuntimeError("Missing measurement in completed GPU batch")
            value = await self.run({"kind": "baseline", "baseline": release, "index": index})
            self.cache[key] = value["records"][0]
        return self.cache[key]
