"""vllm-replay capture adapter and sealed real-request measurement windows."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from collections import deque
from pathlib import Path

from .artifacts import atomic_json, read_json
from .benchmark import infer, inference_payload
from .metrics import context_rejection


class TrafficRecorder:
    def __init__(self, root, model, *, link_outcomes=False):
        from vllm_replay.proxy import DEFAULT_REDACT_HEADERS, TraceWriter

        self.root = Path(root)
        self.link_outcomes = link_outcomes
        self.directory = self.root / "traffic" / "live"
        self.directory.mkdir(parents=True, mode=0o700)
        if (self.directory / "requests.jsonl").exists():
            raise ValueError("Refusing to append to an existing live trace")
        self.writer = TraceWriter(
            self.directory / "requests.jsonl", time.monotonic_ns(), DEFAULT_REDACT_HEADERS
        )
        atomic_json(
            self.directory / "manifest.json",
            dict(
                schema_version=1,
                kind="canary-gateway-capture",
                model=model,
                source="opencode",
                link_outcomes=link_outcomes,
                status="recording",
                started_at=time.time(),
                deployment=read_json(self.root / "run.json", {}),
                replay_scope="HTTP gateway requests; restore requires the matching canary release",
            ),
        )

    def append(self, request, body):
        peer = request.transport.get_extra_info("peername") if request.transport else None
        return self.writer.append(
            received_unix_ns=time.time_ns(),
            received_monotonic_ns=time.monotonic_ns(),
            method=request.method,
            target=request.path_qs,
            http_version="HTTP/" + str(request.version.major) + "." + str(request.version.minor),
            headers=list(request.headers.items()),
            body=body,
            client=(str(peer[0]), int(peer[1])) if peer else ("unknown", 0),
        )

    def close(self):
        self.writer.close()
        manifest = read_json(self.directory / "manifest.json")
        atomic_json(
            self.directory / "manifest.json",
            {**manifest, "status": "complete", "requests": self.writer.count},
        )


def seal_trace(root, *, limit=128, window_seconds=180):
    root = Path(root)
    source = root / "traffic" / "live" / "requests.jsonl"
    if not source.exists():
        raise ValueError("No real traffic recorded yet; wait for OpenCode requests")
    # Copy complete records only. The capture writer flushes one complete line per append.
    with source.open("rb") as stream:
        lines = deque(stream, maxlen=limit + 1)
    records = [json.loads(line) for line in lines if line.endswith(b"\n")]
    records = [
        r for r in records if r["method"] == "POST" and r["target"] == "/v1/chat/completions"
    ][-limit:]
    if records:
        cutoff = records[-1]["delta_ns"] - int(window_seconds * 1e9)
        records = [r for r in records if r["delta_ns"] >= cutoff]
    excluded = 0
    if read_json(source.parent / "manifest.json", {}).get("link_outcomes"):
        outcomes = {}
        journal = root / "requests.jsonl"
        if journal.exists():
            with journal.open("rb") as stream:
                for line in stream:
                    if line.endswith(b"\n"):
                        outcome = json.loads(line)
                        outcomes[outcome["request_id"]] = outcome
        selected = []
        for record in records:
            outcome = outcomes.get(f"trace-{record['sequence']}", {})
            baseline = outcome.get("baseline_release_id")
            invalid = baseline and any(
                release == baseline and context_rejection(outcome.get(side))
                for side, release in outcome.get("releases", {}).items()
            )
            if invalid:
                excluded += 1
            else:
                selected.append(record)
        records = selected
    if len(records) < 16:
        raise ValueError("Need at least 16 recorded coding requests before replay measurement")
    data = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in records)
    identity = hashlib.sha256(data).hexdigest()
    target = root / "traffic" / "sealed" / identity
    if not target.exists():
        target.mkdir(parents=True, mode=0o700)
        (target / "requests.jsonl").write_bytes(data)
        atomic_json(
            target / "manifest.json",
            dict(
                schema_version=1,
                id=identity,
                source="opencode",
                requests=len(records),
                excluded_context_requests=excluded,
                duration_seconds=(records[-1]["delta_ns"] - records[0]["delta_ns"]) / 1e9,
                created_at=time.time(),
                request_sha256=identity,
                model=read_json(source.parent / "manifest.json", {}).get("model"),
            ),
        )
    return identity


def traces(root):
    return sorted(
        [read_json(p) for p in (Path(root) / "traffic" / "sealed").glob("*/manifest.json")],
        key=lambda r: r["created_at"],
        reverse=True,
    )


def load_trace(root, identity):
    from vllm_replay.replay import load_requests

    if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("Invalid trace ID")
    directory = Path(root) / "traffic" / "sealed" / identity
    if hashlib.sha256((directory / "requests.jsonl").read_bytes()).hexdigest() != identity:
        raise ValueError("Sealed trace content changed")
    records = load_requests(directory)
    if not records:
        raise ValueError("Empty trace")
    for r in records:
        if r["method"] != "POST" or r["target"] != "/v1/chat/completions":
            raise ValueError("Research replay only accepts chat completion requests")
    return records


async def replay_trace(root, identity, session, endpoint, *, timeout=600, speed=1.0):
    records = load_trace(root, identity)
    if not 0 < speed <= 10:
        raise ValueError("Replay speed must be between 0 and 10")
    origin = records[0]["delta_ns"]
    if (records[-1]["delta_ns"] - origin) / 1e9 / speed > 1800:
        raise ValueError("Trace window exceeds 30 minutes; seal a shorter window")
    started = time.monotonic()
    pending = set()
    results = []

    async def dispatch(record, scheduled):
        payload = json.loads(base64.b64decode(record["body_base64"]))
        # Capture is byte-preserving; measured replay explicitly normalizes transport only.
        payload = inference_payload(payload)
        lag = max(0, time.monotonic() - scheduled)
        value = await infer(
            session, endpoint, payload, str(record["sequence"]), "coding", timeout=timeout
        )
        results.append(
            {
                **value,
                "dispatch_lag": lag,
                "trace_id": identity,
                "transport_normalization": "stream=true; include_usage=true; default max_tokens=4096 when absent; first arrival starts at zero",
            }
        )

    tasks = []
    try:
        for record in records:
            scheduled = started + (record["delta_ns"] - origin) / 1e9 / speed
            await asyncio.sleep(max(0, scheduled - time.monotonic()))
            if len(pending) >= 64:
                raise RuntimeError(
                    "Replay cannot maintain the recorded schedule: 64 requests in flight"
                )
            task = asyncio.create_task(dispatch(record, scheduled))
            pending.add(task)
            tasks.append(task)
            task.add_done_callback(pending.discard)
        await asyncio.gather(*tasks)
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return results


async def warm_trace(root, identity, session, endpoint, seconds, progress, *, timeout=600):
    started = time.monotonic()
    count = 0
    while time.monotonic() - started < seconds:
        samples = await replay_trace(root, identity, session, endpoint, timeout=timeout)
        count += len(samples)
        if any(s["error"] for s in samples):
            raise RuntimeError("Recorded-traffic warm-up failed")
        await progress(
            dict(
                status="warming",
                started_at=time.time() - (time.monotonic() - started),
                elapsed=time.monotonic() - started,
                seconds=seconds,
                requests=count,
                trace_id=identity,
            )
        )
    return dict(
        status="complete", elapsed=time.monotonic() - started, requests=count, trace_id=identity
    )
