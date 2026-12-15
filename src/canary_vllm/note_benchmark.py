"""Generate the complete, repository-independent benchmark printed in notes."""

import inspect

from . import benchmark, metrics


def standalone_benchmark(model):
    imports = """from __future__ import annotations
import argparse, asyncio, dataclasses, json, math, os, re, signal, sys, time, uuid
from pathlib import Path
from collections.abc import Awaitable, Callable
import aiohttp
import numpy as np
PacketSink = Callable[[bytes, dict], Awaitable[None]]
"""
    definitions = [
        metrics.Observation,
        metrics.quantile,
        metrics.valid_timing,
        metrics.summary,
        benchmark.inference_payload,
        benchmark.generated_delta,
        benchmark.context_length_error,
        benchmark.workload,
        benchmark.infer,
        benchmark.replay,
        benchmark.warmup,
        benchmark.correctness,
    ]
    return (
        imports
        + f"MODEL = {model!r}\n\n"
        + "\n\n".join(inspect.getsource(f) for f in definitions)
        + DRIVER
    )


DRIVER = r"""
async def measure(session, args, label, split):
    directory = Path(getattr(args, label)).resolve()
    env = {**os.environ, "CANARY_PYTHON": sys.executable,
           "CANARY_MODEL_PATH": str(Path(args.model_path).resolve()),
           "CANARY_SERVED_MODEL": MODEL, "CANARY_PORT": str(args.port),
           "CANARY_RELEASE_DIR": str(directory)}
    endpoint = f"http://localhost:{args.port}"
    # Never accidentally benchmark another server already occupying this port.
    import socket
    with socket.socket() as probe:
        probe.bind(("localhost", args.port))
    with open(f"{label}-{split}.log", "w") as log:
        process = await asyncio.create_subprocess_exec("bash", str(directory / "launch.sh"),
            env=env, cwd=directory, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 1800
            while True:
                if process.returncode is not None:
                    raise RuntimeError(f"{label} exited; read its log")
                try:
                    async with session.get(endpoint + "/health", timeout=aiohttp.ClientTimeout(total=2)) as response:
                        if response.status == 200:
                            break
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Server readiness timed out")
                await asyncio.sleep(1)
            print(f"{label} / {split}: warming for {args.warmup_seconds}s", flush=True)
            warmed = await warmup(session, endpoint, seconds=args.warmup_seconds, rps=args.rps,
                                  tokens=args.tokens, split=f"{split}_warmup")
            if warmed["status"] != "complete":
                raise RuntimeError("Warm-up failed; measurements are invalid")
            checks = await correctness(session, endpoint)
            samples = await replay(session, endpoint, count=48, rps=args.rps, tokens=args.tokens,
                                   split=split, offset=args.offset)
            result = {"metrics": summary(samples), "correctness": checks, "samples": samples,
                      "warmup_seconds": warmed["elapsed"]}
            Path(f"{label}-{split}.json").write_text(json.dumps(result, indent=2))
            if result["metrics"]["errors"] or result["metrics"]["max_dispatch_lag_ms"] >= 250:
                raise RuntimeError("Failed requests or overloaded client; do not claim a speedup")
            return result
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), 30)
            except asyncio.TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            # Also remove surviving workers if the launcher exited early.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--candidate", default="candidate")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rps", type=float, default=0.8)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--offset", type=int, default=1000)
    parser.add_argument("--warmup-seconds", type=float, default=180)
    args = parser.parse_args()
    if args.warmup_seconds < 180 or args.rps <= 0:
        parser.error("Use at least 180 seconds of warm-up and a positive request rate")
    if len([d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]) != 1:
        parser.error("Set CUDA_VISIBLE_DEVICES to exactly one allocated GPU")
    results = {}
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True)) as session:
        for label, split in [("baseline", "validation"), ("candidate", "validation"),
                             ("candidate", "confirmation"), ("baseline", "confirmation")]:
            results[(label, split)] = await measure(session, args, label, split)
    comparisons = []
    for split in ("validation", "confirmation"):
        base, new = results[("baseline", split)], results[("candidate", split)]
        preserved = all(not a["pass"] or b["pass"] for a, b in zip(base["correctness"], new["correctness"]))
        ratio = new["metrics"]["e2e_tps"] / base["metrics"]["e2e_tps"]
        comparisons.append({"split": split, "baseline": base["metrics"], "candidate": new["metrics"],
                            "e2e_tps_ratio": ratio, "e2e_tps_gain_percent": (ratio - 1) * 100,
                            "baseline_passing_smoke_checks_preserved": preserved})
    print(json.dumps(comparisons, indent=2))
    # This driver reports evidence; production rollout still needs its own gates.


if __name__ == "__main__":
    asyncio.run(main())
"""
