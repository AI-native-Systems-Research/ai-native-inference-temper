from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import re
import secrets
import signal
import socket
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from .api import application
from .artifacts import Journal, RunLock, atomic_json, read_json
from .codex_research import CODEX_MODEL, run_codex_research
from .config import MODEL_PATH, Policy
from .engine import (
    Engine,
    allocated_gpus,
    runtime,
    source_revision,
    telemetry,
    validate_model,
)
from .gateway import Router
from .gpu_jobs import BatchExecutor
from .hardware import GPU_KINDS
from .interaction import conversation, rejected
from .notes import publish_pending
from .recording import load_recording
from .remote_engine import RemoteEngine
from .research import research_loop
from .rollout import Controller
from .rounds import candidate_path, initial_baseline
from .simulator import SimulatedEngine
from .web_support import loopback_host


def parser():
    p = argparse.ArgumentParser(description="Canary vLLM experiment and live dashboard")
    p.add_argument(
        "command",
        choices=[
            "production",
            "research",
            "simulate",
            "report",
            "hub",
            "preflight",
            "publish-notes",
        ],
    )
    p.add_argument(
        "--run-dir", type=Path, default=Path("runs") / time.strftime("run-%Y%m%d-%H%M%S")
    )
    p.add_argument("--policy")
    p.add_argument(
        "--model-path",
        default=MODEL_PATH,
        help="Pinned snapshot directory; defaults to CANARY_MODEL_PATH",
    )
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument(
        "--loop",
        action="store_true",
        help="Promote each validated winner to baseline and keep researching",
    )
    p.add_argument(
        "--rounds", type=int, help="Optional finite round limit, primarily for local verification"
    )
    p.add_argument(
        "--simulate-baseline-drift",
        choices=["none", "transient", "persistent"],
        default="none",
        help="Simulator-only A/A mismatch to exercise investigation and recovery",
    )
    p.add_argument(
        "--keep-serving",
        action="store_true",
        help="Continue serving and demo requests after rollout until shutdown or LSF wall limit",
    )
    p.add_argument(
        "--exit-on-complete",
        action="store_true",
        help="Exit and release GPUs once the run finishes",
    )
    p.add_argument(
        "--linger-seconds",
        type=int,
        default=300,
        help="Keep final UI/engines available for at most this long",
    )
    p.add_argument("--static-dir")
    p.add_argument("--codex-binary", default="codex")
    p.add_argument("--resume", action="store_true", help="Resume stopped standalone research")
    p.add_argument("--codex-model", default=CODEX_MODEL, help="Model for the Codex researcher")
    p.add_argument("--research-backend", choices=("codex", "claude-code"), default="codex")
    p.add_argument("--claude-binary", default="claude")
    p.add_argument("--claude-model", help="Exact provider model for Claude Code")
    p.add_argument(
        "--claude-home", type=Path, help="Private Claude Code configuration/session directory"
    )
    p.add_argument(
        "--no-auto-publish",
        dest="auto_publish",
        action="store_false",
        help="Keep research notes local; publish later with publish-notes",
    )
    p.add_argument("--gpu-kind", choices=list(GPU_KINDS), default="a100-80gb")
    p.add_argument("--runtime", choices=("lsf", "kubernetes"), default="lsf")
    p.add_argument("--engine-a-url")
    p.add_argument("--engine-b-url")
    p.add_argument("--reservation", help="Existing LSF reservation for bounded research GPU jobs")
    p.add_argument("--ssh-host", help="Operator-configured SSH host for the LSF run browser")
    p.add_argument("--ssh-control", default="/tmp/canary-ssh-control")
    p.add_argument("--notes-remote", default=os.environ.get("CANARY_NOTES_REMOTE"))
    p.add_argument(
        "--lsf-runs",
        default=os.environ.get("CANARY_LSF_RUNS"),
        help="Remote run directory (required for hub)",
    )
    p.add_argument(
        "--lsf-python",
        default="python3",
        help="Remote Python for the standard-library-only hub probe",
    )
    return p


async def watch(journal, engines, simulate, stopped):
    last_research = None
    while not stopped.is_set():
        research = read_json(journal.root / "research.json")
        candidate = read_json(candidate_path(journal.root))
        if candidate and not rejected(journal.root, candidate):
            journal.state["candidate"] = candidate
        journal.state["conversation"] = conversation(journal.root)[-100:]
        journal.state["benchmark"] = read_json(journal.root / "benchmark.json", {})
        from .traffic import traces

        journal.state["traces"] = traces(journal.root)[:12]
        if research:
            journal.state["research"] = research
            journal.state["gpus"]["c"] = {"label": "Research", **research.get("gpu", {})}
            signature = (
                research.get("status"),
                research.get("direction"),
                len(research.get("trials", [])),
            )
            if signature != last_research:
                last_research = signature
                journal.emit(
                    "research_updated",
                    status=research.get("status"),
                    direction=research.get("direction"),
                )
        for side, engine in engines.items():
            try:
                if simulate:
                    info = {**engine.info, "timestamp": time.time()}
                elif getattr(engine, "remote", False):
                    info = await engine.telemetry()
                else:
                    info = await telemetry(engine.device)
                journal.state["gpus"][side].update(info)
                journal.state["gpus"][side].pop("telemetry_error", None)
                if engine.release:
                    async with engine.session.get(
                        engine.endpoint + "/metrics", timeout=aiohttp.ClientTimeout(total=2)
                    ) as response:
                        metrics_text = await response.text()
                    gauges = {}
                    for metric in (
                        "num_requests_waiting",
                        "num_requests_running",
                        "kv_cache_usage_perc",
                        "num_preemptions_total",
                    ):
                        values = re.findall(
                            r"^vllm:" + metric + r"(?:\{[^\n]*?\})?\s+([0-9.eE+\-]+)$",
                            metrics_text,
                            re.M,
                        )
                        gauges[metric] = sum(map(float, values)) if values else None
                    journal.state["gpus"][side]["engine_metrics"] = gauges
            except Exception as exc:
                journal.state["gpus"][side]["telemetry_error"] = str(exc)[:160]
        journal.save(True)
        await asyncio.sleep(1 if simulate else 3)


async def serve(args):
    simulate = args.command == "simulate"
    if args.keep_serving and args.exit_on_complete:
        raise ValueError("Choose keep-serving or exit-on-complete")
    if args.rounds is not None and (not args.loop or args.rounds < 1):
        raise ValueError("A positive round limit requires --loop")
    policy = Policy.load(args.policy)
    if simulate and not args.policy:
        policy = dataclasses.replace(
            policy,
            traffic_mode="synthetic",
            min_pairs=64,
            stage_pairs=48,
            min_seconds=5,
            stage_seconds=4,
            min_stratum=8,
            live_rps=8,
            output_tokens=32,
            bootstrap_draws=500,
            stage_timeout=60,
            max_regression=0.30,
            aa_pairs=16,
            aa_warmup_pairs=24,
            aa_warmup_seconds=4,
            aa_confirmation_pairs=64,
            aa_confirmation_seconds=8,
            aa_hold_seconds=30,
            warmup_seconds=2,
        )
    if not simulate:
        policy.validate_live()
        if args.simulate_baseline_drift != "none":
            raise ValueError("Synthetic baseline drift is available only in simulate mode")
    root = args.run_dir.resolve()
    lock = RunLock(root, "production")
    marker = root / "production-started.json"
    if marker.exists():
        raise RuntimeError(
            "Use a new run directory. Reusing a run would mix measurements; view old runs with report."
        )
    atomic_json(marker, {"time": time.time(), "pid": os.getpid(), "host": socket.gethostname()})
    journal = Journal(root, root.name, "simulated" if simulate else "live")
    versions = runtime()
    if simulate:
        versions["vllm"] = "simulated"
    provenance = {
        "gpu_kind": args.gpu_kind,
        "source_commit": source_revision(),
        "runtime": versions,
        "mode": "simulated" if simulate else "live",
    }
    if not simulate and provenance["source_commit"].endswith("+dirty"):
        raise RuntimeError("Live experiments require committed source; use a clean checkout")
    baseline = initial_baseline(root, provenance)
    journal.state.update(
        hardware={"gpu_kind": args.gpu_kind, **GPU_KINDS[args.gpu_kind]},
        runtime=args.runtime,
        policy=policy.as_dict(),
        versions=versions,
        baseline=baseline,
        host=socket.gethostname(),
    )
    atomic_json(
        root / "run.json",
        {
            "run_id": root.name,
            "provenance": provenance,
            "policy": policy.as_dict(),
            "baseline": baseline,
        },
    )
    token = traffic_token = None
    if not simulate:
        count = validate_model(args.model_path, args.gpu_kind)
        journal.state["parameter_count"] = count
        token = secrets.token_urlsafe(32)
        traffic_token = secrets.token_urlsafe(32)
        traffic_path = root / "traffic.token"
        traffic_path.write_text(traffic_token)
        traffic_path.chmod(0o600)
        token_path = root / "access.token"
        fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
        print(
            f"Access token saved in {token_path}; use an SSH tunnel to the dashboard.", flush=True
        )
    remote = not simulate and args.runtime == "kubernetes"
    engine_token = os.environ.get("CANARY_ENGINE_TOKEN") if remote else None
    if remote and not (args.engine_a_url and args.engine_b_url and engine_token):
        raise ValueError(
            "Kubernetes production requires both serving URLs and the engine credential"
        )
    if simulate:
        devices = ["simulated-a", "simulated-b"]
    elif remote:
        devices = ["remote-a", "remote-b"]
    else:
        devices = allocated_gpus(2)
    stopped = asyncio.Event()
    # Each inference gets a fresh loopback connection. Sparse arrivals otherwise
    # race the server's idle keep-alive close; never hide that failure by retrying.
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=256, force_close=True),
        headers={"Authorization": "Bearer " + engine_token} if remote else None,
    ) as session:
        engines = {}
        for side, device in zip(("a", "b"), devices):
            journal.state["gpus"][side] = {
                "label": f"Production {side.upper()}",
                "status": "offline",
                "release": None,
            }

            def status(side=side, **fields):
                journal.state["gpus"][side].update(fields)
                journal.emit("gpu_status", gpu=side, **fields)

            if simulate:
                engine = SimulatedEngine(side, on_status=status)
                engine.session = session
                if side == "a" and args.simulate_baseline_drift != "none":
                    engine.timing_factor = (
                        lambda: 1.5
                        if (
                            journal.state["phase"] == "aa"
                            or args.simulate_baseline_drift == "persistent"
                            and journal.state["phase"].startswith("aa")
                        )
                        else 1.0
                    )
            elif remote:
                engine = RemoteEngine(
                    side,
                    args.engine_a_url if side == "a" else args.engine_b_url,
                    engine_token,
                    session,
                    status,
                )
            else:
                engine = Engine(side, device, root, session, status, model_path=args.model_path)
            engines[side] = engine
        router = Router(engines, session, journal, policy)
        controller = Controller(
            engines,
            router,
            journal,
            session,
            policy,
            baseline,
            simulate=simulate,
            keep_serving=args.keep_serving,
            continuous=args.loop,
            max_rounds=args.rounds,
        )
        recorder = None
        if not simulate and policy.traffic_mode == "opencode":
            from .traffic import TrafficRecorder

            recorder = TrafficRecorder(root, journal.state["model_id"], link_outcomes=True)
        app = application(
            journal,
            router,
            controller,
            token=token,
            static_dir=args.static_dir,
            recorder=recorder,
            traffic_token=traffic_token,
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, args.host, args.port)
        await site.start()
        print(
            f"Dashboard: http://{args.host}:{args.port} | run={root.name} | mode={journal.state['mode']}",
            flush=True,
        )
        atomic_json(
            root / "dashboard.json",
            {
                "host": os.environ.get("CANARY_DASHBOARD_HOST", socket.gethostname()),
                "port": args.port,
                "mode": journal.state["mode"],
            },
        )
        watcher = asyncio.create_task(watch(journal, engines, simulate, stopped))
        research_task = None
        if simulate:
            research_engine = SimulatedEngine("c")
            research_task = asyncio.create_task(
                research_loop(
                    root,
                    research_engine,
                    session,
                    policy,
                    provenance,
                    trials=args.trials,
                    simulate=True,
                    continuous=args.loop,
                )
            )
        task = asyncio.create_task(controller.run())
        shutdown = asyncio.Event()

        def stop_service():
            shutdown.set()
            controller.abort.set()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop_service)
        try:
            await task
            if research_task and not args.loop:
                await research_task
            if args.keep_serving and journal.state.get("serving"):
                print(
                    f"Rollout {journal.state['phase']}; requests continue until service shutdown.",
                    flush=True,
                )
                await shutdown.wait()
            elif not args.exit_on_complete:
                print(
                    f"Run finished: {journal.state['phase']}. Keeping dashboard for {args.linger_seconds}s.",
                    flush=True,
                )
                try:
                    await asyncio.wait_for(controller.abort.wait(), timeout=args.linger_seconds)
                except asyncio.TimeoutError:
                    pass
        finally:
            await controller.stop_traffic()
            journal.state["serving"] = False
            journal.save(True)
            atomic_json(root / "report.json", journal.snapshot())
            atomic_json(
                root / "production-complete.json",
                {"phase": journal.state["phase"], "time": time.time()},
            )
            stopped.set()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            if research_task and not research_task.done():
                research_task.cancel()
                await asyncio.gather(research_task, return_exceptions=True)
            await asyncio.gather(
                *(engine.stop() for engine in engines.values()), return_exceptions=True
            )
            await runner.cleanup()
            if recorder:
                recorder.close()
            lock.close()
        print(f"===JOB_COMPLETE=== phase={journal.state['phase']}", flush=True)
        return 0 if journal.state["phase"] in ("complete", "baseline_unresolved") else 2


async def standalone_research(args):
    claude = args.research_backend == "claude-code"
    model = args.claude_model if claude else args.codex_model
    if claude and not model:
        raise ValueError("--claude-model is required with --research-backend claude-code")
    claude_home = None
    if claude:
        claude_home = (
            (
                args.claude_home
                or Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            )
            .expanduser()
            .resolve()
        )
    if args.notes_remote:
        os.environ["CANARY_NOTES_REMOTE"] = args.notes_remote
    root = args.run_dir.resolve()
    if args.resume and args.loop:
        raise RuntimeError("--resume is not supported with --loop")
    lock = RunLock(root, "research")
    state = read_json(root / "research.json", None)
    thread_file = root / ("claude-session.json" if claude else "codex-thread.json")
    threaded = (state or {}).get("thread_id") or thread_file.exists()
    if not args.resume and any(
        (root / name).exists()
        for name in (
            "research.json",
            "codex-thread.json",
            "claude-session.json",
            "research-workspace",
            "research-complete.json",
        )
    ):
        lock.close()
        raise RuntimeError("Research state already exists; use a new run directory")
    if args.resume and (state is None or not threaded):
        lock.close()
        raise RuntimeError("No saved research to resume")
    checkpoint = state if args.resume else None
    if args.resume:
        (root / "research-complete.json").unlink(missing_ok=True)
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, task.cancel)
    try:
        policy = Policy.load(args.policy)
        policy.validate_live()
        provenance = {
            "gpu_kind": args.gpu_kind,
            "source_commit": source_revision(),
            "runtime": runtime(),
            "mode": "live",
        }
        if provenance["source_commit"].endswith("+dirty"):
            raise RuntimeError("Live research requires a clean committed source checkout")
        validate_model(args.model_path, args.gpu_kind)
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=256, force_close=True)
        ) as session:
            scheduler = None
            if args.runtime == "kubernetes":
                from .kubernetes_jobs import KubernetesScheduler

                scheduler = KubernetesScheduler.from_environment()
            engine = BatchExecutor(
                root,
                args.model_path,
                policy,
                args.gpu_kind,
                reservation=args.reservation,
                scheduler=scheduler,
            )
            try:
                await run_codex_research(
                    root,
                    engine,
                    session,
                    policy,
                    provenance,
                    binary=args.claude_binary if claude else args.codex_binary,
                    codex_model=args.codex_model,
                    continuous=args.loop,
                    auto_publish=args.auto_publish,
                    runtime=args.runtime,
                    resume=args.resume,
                    backend=args.research_backend,
                    claude_model=args.claude_model,
                    claude_home=claude_home,
                )
            finally:
                await engine.stop()
    except BaseException as exc:
        state = read_json(root / "research.json", {})
        if checkpoint is not None and state == checkpoint:
            # Failed before the resumed lab saved anything: keep the checkpoint and its original error.
            atomic_json(
                root / "research-complete.json",
                {
                    "status": "stopped" if isinstance(exc, asyncio.CancelledError) else "failed",
                    "error": f"Resume failed: {type(exc).__name__}: {exc}",
                    "model": model,
                    "time": time.time(),
                },
            )
            raise
        stopped = isinstance(exc, asyncio.CancelledError)
        state.update(
            status="stopped" if stopped else "failed",
            error="Research stopped by operator signal"
            if stopped
            else f"{type(exc).__name__}: {exc}",
            model=model,
            backend=args.research_backend,
            updated_at=time.time(),
        )
        atomic_json(root / "research.json", state)
        atomic_json(
            root / "research-complete.json",
            {"status": state["status"], "model": model, "time": time.time()},
        )
        raise
    finally:
        lock.close()
    print("===JOB_COMPLETE=== research", flush=True)


async def main_async(args):
    if args.resume and args.command != "research":
        raise SystemExit("--resume only applies to the research command")
    if args.notes_remote:
        os.environ["CANARY_NOTES_REMOTE"] = args.notes_remote
    if args.command == "hub":
        from .hub import serve_hub

        return await serve_hub(args)
    if args.command == "publish-notes":
        print(
            json.dumps(await asyncio.to_thread(publish_pending, args.run_dir.resolve()), indent=2)
        )
        return 0
    if args.command in ("production", "simulate"):
        return await serve(args)
    if args.command == "research":
        await standalone_research(args)
        return 0
    if args.command == "preflight":
        from vllm_replay.proxy import TraceWriter  # noqa: F401 -- dependency preflight

        result = {
            "runtime": runtime(),
            "source_commit": source_revision(),
            "model_path": args.model_path,
            "parameters": validate_model(args.model_path, args.gpu_kind),
            "storage": {},
        }
        for path in (
            Path(args.model_path),
            args.run_dir.parent,
            Path(os.environ.get("TMPDIR", "/tmp")),
        ):
            if path.exists():
                stat = os.statvfs(path)
                result["storage"][str(path)] = {"free_bytes": stat.f_bavail * stat.f_frsize}
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "report":
        journal = Journal(args.run_dir, args.run_dir.name, "recording")

        def refresh():
            journal.state = load_recording(args.run_dir)
            journal.events.clear()
            journal.events.extend(journal.state.get("recent_events", []))
            journal.sequence = journal.state.get("last_event_id", 0)

        refresh()
        runner = web.AppRunner(application(journal, static_dir=args.static_dir))
        await runner.setup()
        await web.TCPSite(runner, args.host, args.port).start()
        print(f"Read-only recording at http://{args.host}:{args.port}", flush=True)
        try:
            while True:
                await asyncio.sleep(2)
                refresh()
        finally:
            await runner.cleanup()


def main():
    command_parser = parser()
    args = command_parser.parse_args()
    if args.command in ("production", "research", "preflight") and not args.model_path:
        command_parser.error("Set --model-path or CANARY_MODEL_PATH to the pinned Gemma snapshot")
    if args.command == "hub" and (not args.lsf_runs or not args.ssh_host):
        command_parser.error("hub requires --ssh-host and --lsf-runs or CANARY_LSF_RUNS")
    if args.command in ("simulate", "report") and not loopback_host(args.host):
        command_parser.error("Unauthenticated simulator and recording modes must stay on loopback")
    try:
        raise SystemExit(asyncio.run(main_async(args)))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
