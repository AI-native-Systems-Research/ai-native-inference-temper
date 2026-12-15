"""Small stdlib-only probe executed on the LSF login node via authenticated SSH.

Reads task artifacts and LSF state; it never runs GPU work or returns access tokens.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TERMINAL = {"complete", "failed", "aborted", "inconclusive", "baseline_unresolved"}


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def tail(path, limit=100):
    try:
        with path.open("rb") as file:
            file.seek(0, 2)
            offset = max(0, file.tell() - 131072)
            file.seek(offset)
            lines = file.read().splitlines()
        if offset:
            lines = lines[1:]
        result = []
        for line in lines[-limit:]:
            try:
                result.append(json.loads(line))
            except ValueError:
                pass  # A concurrently written final line will arrive next time.
        return result
    except OSError:
        return []


def job_states(ids):
    if not ids:
        return {}
    result = subprocess.run(
        ["bjobs", "-noheader", "-o", "jobid stat", *map(str, sorted(ids))],
        capture_output=True,
        text=True,
        timeout=10,
    )
    states = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].isdigit():
            states[int(fields[0])] = fields[1]
    # Finished jobs may have aged out of bjobs. Other failures must mark data stale.
    if result.returncode and not states and "not found" not in result.stderr.lower():
        raise RuntimeError("Unable to read LSF job state")
    return states


def startup_status(directory, side):
    """Describe observed startup progress without treating allocation as readiness."""
    logs = sorted((directory / "logs").glob(f"{side}-*.log"))
    if not logs:
        return {"detail": "Waiting for the vLLM process to start."}
    # The launch timestamp is in the name; older processes can flush logs later.
    log = max(logs, key=lambda path: path.stem.rsplit("-", 1)[-1])
    try:
        started = int(log.stem.rsplit("-", 1)[1]) / 1e9
        with log.open("rb") as file:
            file.seek(0, 2)
            size = file.tell()
            file.seek(max(0, size - 16384))
            output = file.read().decode(errors="replace").lower()
        if not output.strip():
            detail = "vLLM process launched; waiting for its first startup output."
        elif "application startup complete" in output:
            detail = "vLLM started; waiting for the readiness check."
        elif "capturing cuda graphs" in output or "compilation" in output:
            detail = "vLLM is preparing GPU execution."
        elif "loading model weights" in output or "loading safetensors" in output:
            detail = "vLLM is loading model weights."
        else:
            detail = "vLLM initialization is in progress; the engine is not ready yet."
        return {"detail": detail, "elapsed_seconds": max(0, time.time() - started)}
    except (OSError, ValueError):
        return {"detail": "Waiting for vLLM startup progress."}


def collect(root):
    directories = [
        p
        for p in sorted(root.iterdir())
        if p.is_dir() and re.fullmatch(r"canary-[A-Za-z0-9_-]+", p.name)
    ]
    jobs = {p.name: read(p / "jobs.json", {}) for p in directories}
    for directory in directories:
        gpu = read(directory / "gpu-job.json", {})
        if gpu.get("job_id") and gpu.get("status") not in {"DONE", "EXIT"}:
            jobs[directory.name]["research_gpu"] = gpu["job_id"]
    ids = {int(value) for job in jobs.values() for value in job.values()}
    statuses = job_states(ids)
    result = []
    for directory in directories:
        finished = read(directory / "production-complete.json")
        state = (
            (read(directory / "report.json") if finished else None)
            or read(directory / "state.json")
            or read(directory / "report.json")
        )
        if not state and not jobs[directory.name]:
            continue
        state = state or {}
        state["hardware"] = read(directory / "hardware.json", state.get("hardware", {}))
        research = read(directory / "research.json", state.get("research", {}))
        context = read(directory / "optimization.json", {})
        mailbox = (
            directory / "rounds" / f"{int(context['round']):04d}" / "candidate.json"
            if context.get("continuous")
            else directory / "candidate.json"
        )
        candidate = read(mailbox, state.get("candidate"))
        job = {
            role: {"id": value, "status": statuses.get(int(value), "UNKNOWN")}
            for role, value in jobs[directory.name].items()
        }
        if not state.get("phase") and "production" in job:
            status = job["production"]["status"]
            state["gpus"] = {
                side: {
                    "label": f"Production {side.upper()}",
                    "status": "queued"
                    if status == "PEND"
                    else "loading"
                    if status == "RUN"
                    else "offline",
                    "release": None,
                }
                for side in ("a", "b")
            }
        if finished:
            job.setdefault("production", {})["finished"] = True
            state["serving"] = False
        if read(directory / "research-complete.json"):
            job.setdefault("research", {})["finished"] = True
        active = [
            role
            for role, value in job.items()
            if value.get("status") == "RUN" and not value.get("finished")
        ]
        queued = [role for role, value in job.items() if value.get("status") == "PEND"]
        live = (
            "production" in active
            and time.time() - state.get("updated_at", 0) < 45
            and (state.get("serving") or state.get("phase") not in TERMINAL)
        )
        if live:
            for side in ("a", "b"):
                gpu = state.get("gpus", {}).get(side, {})
                if gpu.get("status") == "loading":
                    gpu["startup"] = startup_status(directory, side)
        notes = []
        for path in sorted((directory / "notes-outbox").glob("*.json")):
            note = read(path)
            if note:
                notes.append(
                    {
                        **{k: note[k] for k in ("id", "status", "url", "error") if k in note},
                        "trial": note.get("evidence", {}).get("trial"),
                    }
                )
        if notes:
            research["notes"] = notes
        if not state.get("phase") and "production" not in job:
            state.update(
                phase="research",
                phase_detail="Astra prepares experiments on CPU. A/B are unallocated until a candidate is ready.",
            )
            if read(directory / "research-complete.json"):
                state.update(
                    phase="inconclusive",
                    phase_detail="Research ended without a production handoff; A/B were never allocated.",
                )
            state["gpus"] = {
                side: {
                    "label": f"Production {side.upper()}",
                    "status": "unallocated",
                    "release": None,
                }
                for side in ("a", "b")
            }
        if "research_gpu" in job:
            research.setdefault("gpu", {}).update(
                job_id=job["research_gpu"]["id"], job_status=job["research_gpu"]["status"]
            )
        events = tail(directory / "events.jsonl")
        if not state.get("metrics_window") and state.get("metrics"):
            gates = tail(directory / "gates.jsonl", 1)
            if gates and gates[-1].get("phase") == "aa":
                state["metrics_window"] = {
                    "phase": "aa",
                    "kind": "baseline",
                    "releases": {s: state.get("baseline", {}).get("id") for s in ("a", "b")},
                }
        state.update(research=research, candidate=candidate, recent_events=events[-30:])
        state["conversation"] = sorted(
            [read(p) for p in (directory / "conversation").glob("*.json")], key=lambda x: x["time"]
        )[-100:]
        state["benchmark"] = read(directory / "benchmark.json", {})
        state["traces"] = sorted(
            [read(p) for p in (directory / "traffic" / "sealed").glob("*/manifest.json")],
            key=lambda x: x["created_at"],
            reverse=True,
        )[:12]
        state["gpus"] = {
            **state.get("gpus", {}),
            "c": {"label": "Research", **research.get("gpu", {})},
        }
        result.append(
            {
                "id": directory.name,
                "created_at": state.get("started_at")
                or research.get("started_at")
                or directory.stat().st_mtime,
                "jobs": job,
                "active_roles": active,
                "queued_roles": queued,
                "production_live": live,
                "status": "running"
                if active
                else "queued"
                if queued
                else "finished"
                if state.get("phase") in TERMINAL
                else "unknown",
                "state": state,
                "events": events,
            }
        )
    return {"observed_at": time.time(), "runs": result}


def control(root, run_id, action, payload=None):
    if not re.fullmatch(r"canary-[A-Za-z0-9_-]+", run_id) or action not in {
        "pause",
        "resume",
        "abort",
        "chat",
        "review",
    }:
        raise ValueError("Invalid run or control")
    run = root / run_id
    jobs = read(run / "jobs.json", {})
    job = jobs.get("production")
    state = read(run / "state.json", {})
    if (
        not job
        or job_states({int(job)}).get(int(job)) != "RUN"
        or state.get("phase") in TERMINAL
        or time.time() - state.get("updated_at", 0) >= 45
    ):
        raise ValueError("This run has no verified live production controller")
    dashboard = read(run / "dashboard.json", {})
    host, port = dashboard.get("host", ""), int(dashboard.get("port", 0))
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host) or not 1 <= port <= 65535:
        raise ValueError("No valid dashboard address")
    token = (run / "access.token").read_text().strip()
    route = f"/api/{action}" if action in {"chat", "review"} else f"/api/control/{action}"
    request = urllib.request.Request(
        f"http://{host}:{port}" + route,
        data=json.dumps(payload or {}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=8) as response:
        return json.load(response)


if __name__ == "__main__":
    try:
        root = Path(sys.argv[1]).resolve()
        value = (
            collect(root)
            if len(sys.argv) == 2
            else control(
                root,
                sys.argv[2],
                sys.argv[3],
                json.loads(base64.b64decode(sys.argv[4], validate=True))
                if len(sys.argv) > 4
                else None,
            )
        )
        print(json.dumps(value))
    except Exception as exc:
        print(json.dumps({"error": str(exc)[:240]}))
        raise SystemExit(1)
