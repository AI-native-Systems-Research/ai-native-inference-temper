"""Bounded GPU work. No agent process runs inside this allocation."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
import time
from pathlib import Path

import aiohttp

from .artifacts import RunLock, atomic_json, read_json
from .benchmark import correctness, replay, warmup
from .bundles import verified_bundle
from .config import MODEL, Policy
from .engine import Engine, allocated_gpus, telemetry
from .hardware import validate_gpu
from .metrics import summary


async def measure(root, engine, session, policy, release, split, index, progress, trace_id=None):
    await engine.start(release)

    async def warming(value):
        progress(
            status="warming",
            warmup={**value, "target": split},
            gpu={**engine.info, "release": release},
        )

    if trace_id:
        from .traffic import replay_trace, warm_trace

        warmed = await warm_trace(
            root,
            trace_id,
            session,
            engine.endpoint,
            policy.warmup_seconds,
            warming,
            timeout=policy.request_timeout,
        )
    else:
        warmed = await warmup(
            session,
            engine.endpoint,
            seconds=policy.warmup_seconds,
            rps=policy.live_rps,
            tokens=policy.output_tokens,
            timeout=policy.request_timeout,
            split=f"{split}_warmup",
            on_progress=warming,
        )
    atomic_json(root / "research" / f"{index}-{release['id']}-{split}-warmup.json", warmed)
    if warmed["status"] == "failed":
        raise RuntimeError("Research warm-up contained failed requests")
    progress(status="measuring", warmup=None)
    checks = await correctness(session, engine.endpoint, timeout=policy.request_timeout)
    if trace_id:
        samples = await replay_trace(
            root, trace_id, session, engine.endpoint, timeout=policy.request_timeout
        )
    else:
        samples = await replay(
            session,
            engine.endpoint,
            count=48,
            rps=policy.live_rps,
            tokens=policy.output_tokens,
            split=split,
            offset=index * 1000,
            timeout=policy.request_timeout,
        )
    record = {
        "release": release,
        "split": split,
        "samples": samples,
        "metrics": summary(samples),
        "correctness": checks,
        "gpu": engine.info,
        "trace_id": trace_id,
        "workload": "recorded OpenCode traffic" if trace_id else "startup probes",
    }
    atomic_json(root / "research" / f"{index}-{release['id']}-{split}.json", record)
    await engine.stop()
    return record


async def measurements(root, engine, session, policy, request, progress):
    baseline, index = request["baseline"], request["index"]
    if request["kind"] == "baseline":
        return [
            await measure(
                root,
                engine,
                session,
                policy,
                baseline,
                "baseline",
                index,
                progress,
                request.get("trace_id"),
            )
        ]
    candidate = request["candidate"]
    records = []
    for release in (baseline, candidate):
        records.append(
            await measure(
                root,
                engine,
                session,
                policy,
                release,
                "validation",
                index,
                progress,
                request.get("trace_id"),
            )
        )
    a, b = [r["metrics"] for r in records]
    # CPU supervisor still applies every correctness/latency guard before publication.
    # Keep reversed confirmation in this SAME allocation for any potential E2E win.
    if a.get("e2e_tps") and b.get("e2e_tps") and b["e2e_tps"] / a["e2e_tps"] - 1 >= 0.10:
        for release in (candidate, baseline):
            records.append(
                await measure(
                    root,
                    engine,
                    session,
                    policy,
                    release,
                    "confirmation",
                    index,
                    progress,
                    request.get("trace_id"),
                )
            )
    return records


async def one_gpu(kind="a100-40gb"):
    devices = allocated_gpus(1)
    if len(
        [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    ) != 1 or not (os.environ.get("LSB_JOBID") or os.environ.get("CANARY_RUNTIME") == "kubernetes"):
        raise RuntimeError("GPU worker requires exactly one allocated GPU")
    probe = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "--query-gpu=uuid",
        "--format=csv,noheader",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output, _ = await probe.communicate()
    if probe.returncode or len(output.decode().strip().splitlines()) != 1:
        raise RuntimeError("GPU worker requires exactly one physically visible GPU")
    info = await telemetry(devices[0])
    validate_gpu(info, kind)
    return devices[0], info


async def terminate(process):
    if not process:
        return
    # Kill the process group even if the shell exited with background children.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), 10)
    except asyncio.TimeoutError:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await process.wait()


async def run(root, directory):
    lock = RunLock(root, "gpu-worker")  # Defense against duplicate/manual submissions.
    request = read_json(directory / "request.json")
    policy = Policy(**{**request["policy"], "exposures": tuple(request["policy"]["exposures"])})
    policy.validate_live()
    state = {"status": "starting", "gpu": {}}

    def progress(**fields):
        state.update(fields, updated_at=time.time())
        atomic_json(directory / "progress.json", state)

    current = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, current.cancel)
    lease_lost = False

    async def lease():
        nonlocal lease_lost
        while True:
            if time.time() - read_json(directory / "lease.json", {}).get("time", 0) > 180:
                lease_lost = True
                current.cancel()
                return
            await asyncio.sleep(15)

    watcher = asyncio.create_task(lease())
    result = {"status": "failed"}
    engine = process = None
    try:
        device, info = await one_gpu(request["gpu_kind"])
        progress(gpu=info)
        result["gpu"] = info
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=256, force_close=True)
        ) as session:
            engine = Engine(
                "c",
                device,
                root,
                session,
                model_path=request["model_path"],
                on_status=lambda **fields: progress(
                    status=fields.get("status", "working"), gpu={**state["gpu"], **fields}
                ),
            )
            try:
                if request["kind"] in {"baseline", "trial"}:
                    result["records"] = await measurements(
                        root, engine, session, policy, request, progress
                    )
                elif request["kind"] == "experiment":
                    bundle = await asyncio.to_thread(
                        verified_bundle, root, request["bundle_sha256"]
                    )
                    output = directory / "output"
                    output.mkdir()
                    env = {
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": device,
                        "CANARY_PYTHON": sys.executable,
                        "CANARY_MODEL_PATH": request["model_path"],
                        "CANARY_SERVED_MODEL": MODEL,
                        "CANARY_RELEASE_DIR": str(bundle),
                        "CANARY_OUTPUT_DIR": str(output),
                        "CANARY_WARMUP_SECONDS": str(policy.warmup_seconds),
                    }
                    progress(status="experiment")
                    with (directory / "experiment.log").open("w") as log:
                        process = await asyncio.create_subprocess_exec(
                            "bash",
                            str(bundle / "launch.sh"),
                            cwd=output,
                            env=env,
                            stdout=log,
                            stderr=asyncio.subprocess.STDOUT,
                            start_new_session=True,
                        )
                        code = await process.wait()
                    result.update(
                        exit_code=code, output=str(output), log=str(directory / "experiment.log")
                    )
                    if code:
                        raise RuntimeError(
                            f"Experiment exited with {code}; see {directory / 'experiment.log'}"
                        )
                else:
                    raise ValueError("Unknown GPU work kind")
                result["status"] = "complete"
            finally:
                await terminate(process)
                await engine.stop()
    except BaseException as exc:
        result.update(
            status="failed",
            error="Controller heartbeat expired" if lease_lost else f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        result.update(job_id=os.environ.get("LSB_JOBID"), time=time.time())
        atomic_json(directory / "complete.json", result)
        progress(status=result["status"])
        lock.close()
    print("===JOB_COMPLETE=== GPU batch", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.run_dir.resolve(), args.job_dir.resolve()))


if __name__ == "__main__":
    main()
