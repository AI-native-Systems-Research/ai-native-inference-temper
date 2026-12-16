from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import shutil
import sys
import time
from pathlib import Path

from aiohttp import web

from .artifacts import atomic_json, read_json
from .bundles import freeze_bundle, verified_bundle
from .config import CODEX_MODEL, MODEL, ServingConfig, digest
from .gpu_jobs import TERMINAL
from .hardware import GPU_KINDS
from .interaction import rejected
from .note_format import validate_writeup
from .notes import format_queued_note, publish_pending, queue_note
from .rounds import candidate_path, initial_baseline, validate_release


def codex_command(
    workspace: Path, scratch: Path, binary: str = "codex", *, codex_model: str = CODEX_MODEL
) -> list[str]:
    # Astra edits on CPU; the lab API owns bounded single-GPU batch jobs.
    return [
        binary,
        "exec",
        "--model",
        codex_model,
        "--dangerously-bypass-approvals-and-sandbox",
        "--json",
        "--ephemeral",
        "--cd",
        str(workspace),
        "-",
    ]


class ResearchResumeError(ValueError):
    """An incompatible checkpoint must remain untouched."""


class ResearchLab:
    def __init__(
        self,
        root,
        engine,
        session,
        policy,
        provenance,
        *,
        auto_publish=True,
        codex_model=CODEX_MODEL,
        scheduler="lsf",
        backend="codex",
        claude_model=None,
        claude_home=None,
    ):
        self.auto_publish = auto_publish
        self.scheduler = scheduler
        self.codex_model = codex_model
        self.backend = backend
        self.claude_model = claude_model
        self.claude_home = claude_home
        self.root, self.engine, self.session, self.policy, self.provenance = (
            root,
            engine,
            session,
            policy,
            provenance,
        )
        self.workspace = root / "research-workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.token = secrets.token_urlsafe(32)
        self.baseline = initial_baseline(root, provenance)
        self.round_id = 1
        self.baseline_checks = None
        self.state = {
            "mode": "Claude Code" if self.backend == "claude-code" else "Codex",
            "backend": self.backend,
            "model": self.model,
            "status": "starting",
            "direction": "Measure the baseline",
            "hypothesis": "Establish a trusted reference before the agent begins.",
            "trials": [],
            "compute": "cpu",
            "hardware": {"gpu_kind": engine.gpu, **GPU_KINDS[engine.gpu]},
            "gpu": {"status": "unallocated"},
            "started_at": time.time(),
            "candidate": None,
            "messages": [],
        }
        self.engine.on_status = self.gpu_status
        self.engine.on_progress = self.progress
        self.seen_bundles = set()

    @property
    def model(self):
        return self.claude_model if self.backend == "claude-code" else self.codex_model

    @property
    def thread_file(self):
        return self.root / (
            "claude-session.json" if self.backend == "claude-code" else "codex-thread.json"
        )

    def resume_identity(self):
        return {
            "backend": self.backend,
            "model": self.model,
            "model_path": str(Path(self.engine.model_path).resolve()),
            "workspace": str(self.workspace.resolve()),
            "policy": self.policy.as_dict(),
            "provenance": self.provenance,
            "auto_publish": self.auto_publish,
            "scheduler": self.scheduler,
            **({"claude_home": str(self.claude_home)} if self.backend == "claude-code" else {}),
        }

    def restore(self):
        saved = read_json(self.root / "research.json", {})
        if saved.get("continuous") or saved.get("status") not in {"stopped", "failed"}:
            raise ResearchResumeError("Resume requires stopped or failed research without --loop")
        if digest(saved.get("resume_identity")) != digest(self.resume_identity()):
            raise ResearchResumeError(
                "Saved research configuration differs from this run; resume needs the same backend, model, "
                "workspace, policy, scheduler, source commit and runtime versions"
            )
        thread = read_json(self.thread_file, {})
        saved.setdefault("thread_id", thread.get("thread_id"))
        if not thread.get("thread_id") or thread["thread_id"] != saved.get("thread_id"):
            raise ResearchResumeError("Saved researcher thread is missing or inconsistent")
        if not (self.workspace / "candidate").is_dir():
            raise ResearchResumeError("Saved candidate workspace is missing")
        job = read_json(self.root / "gpu-job.json", {})
        if job and job.get("status") not in TERMINAL:
            raise ResearchResumeError(
                "Previous GPU submission is unresolved; reconcile gpu-job.json with the scheduler first"
            )
        try:
            self.baseline = validate_release(self.root, saved["baseline"], self.provenance)
            self.round_id = saved["round"]
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ResearchResumeError("Saved baseline or round is invalid") from exc
        self.state = saved
        self.state.update(status="starting", chat_available=False, gpu={"status": "unallocated"})
        for key in (
            "error",
            "last_error",
            "chat_error",
            "warmup",
            "current_release",
            "trial_started_at",
        ):
            self.state.pop(key, None)
        # Unfinished trials may retry; retain completed measurements and frozen candidates.
        for item in self.state.get("trials", []):
            cut_off = (
                item.get("bundle_sha256")
                and not item.get("finished")
                and not item.get("breakthrough_note")
                and item.get("decision") != "candidate frozen"
            )
            if item.get("decision") == "measuring" or (
                cut_off and item.get("decision") != "failed"
            ):
                item.update(
                    decision="interrupted",
                    reason="Research stopped before this trial finished; it may be resubmitted",
                )
        self.seen_bundles = {
            (t["baseline"], t["bundle_sha256"])
            for t in self.state.get("trials", [])
            if t.get("measured") and t.get("decision") != "interrupted"
        }
        self.state["resumed_at"] = time.time()

    def sync_round(self):
        if self.state.get("candidate") and rejected(self.root, self.state["candidate"]):
            self.state["candidate"] = None
        context = read_json(self.root / "optimization.json", {})
        if context.get("continuous") and context["round"] != self.round_id:
            self.baseline = validate_release(self.root, context["baseline"], self.provenance)
            self.round_id = context["round"]
            self.baseline_checks = None
            self.state.update(candidate=None, round=self.round_id, baseline=self.baseline)
            self.write_baseline_context()
            self.save()
        return {
            "round": self.round_id,
            "baseline": self.baseline,
            "candidate": self.state.get("candidate"),
        }

    def write_baseline_context(self):
        directory = self.workspace / "baselines" / self.baseline["id"]
        if not directory.exists():
            if self.baseline.get("bundle_sha256"):
                shutil.copytree(
                    verified_bundle(self.root, self.baseline["bundle_sha256"]), directory
                )
            else:
                from .note_format import launcher

                directory.mkdir(parents=True)
                (directory / "launch.sh").write_text(
                    launcher(ServingConfig(**self.baseline["config"]))
                )
        atomic_json(
            self.workspace / "baseline-context.json",
            {"round": self.round_id, "baseline": self.baseline, "source_directory": str(directory)},
        )

    def save(self):
        self.state["updated_at"] = time.time()
        atomic_json(self.root / "research.json", self.state)

    def gpu_status(self, **fields):
        self.state["gpu"].update(fields)
        self.save()

    def progress(self, value):
        if value.get("status"):
            self.state["status"] = value["status"]
        if "warmup" in value:
            self.state["warmup"] = value["warmup"]
        self.save()

    async def measure(self, release, *, split, index):
        return await self.engine.measure(release, split=split, index=index)

    async def initialize(self, *, resume=False):
        self.sync_round()
        self.write_baseline_context()
        record = await self.measure(self.baseline, split="baseline", index=0)
        if record["metrics"]["errors"] or record["metrics"]["p95_tpot_ms"] is None:
            raise RuntimeError("Trusted baseline did not produce valid measurements")
        self.baseline_checks = record["correctness"]
        if not any(c["pass"] for c in self.baseline_checks):
            raise RuntimeError("Baseline failed all correctness smoke cases")
        self.state["trials"].append(
            {
                "index": len(self.state["trials"]) if resume else 0,
                "direction": "Resumed baseline" if resume else "Starting baseline",
                "release": self.baseline["id"],
                "metrics": record["metrics"],
                "decision": "reference",
                "gain": 0,
            }
        )
        atomic_json(self.workspace / "baseline-results.json", record)
        example = self.workspace / "candidate"
        if not resume:
            example.mkdir(exist_ok=True)
            shutil.copytree(
                self.workspace / "baselines" / self.baseline["id"], example, dirs_exist_ok=True
            )
            example.chmod(0o755)
            for path in example.rglob("*"):
                path.chmod(0o755 if path.is_dir() else 0o644)
        self.state.update(round=self.round_id, baseline=self.baseline, status="researching")
        if not resume:
            self.state["direction"] = "Astra is choosing the first research direction"
        self.save()

    def application(self):
        @web.middleware
        async def auth(request, handler):
            supplied = request.headers.get("Authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(supplied, self.token):
                return web.json_response({"error": "Unauthorized"}, status=401)
            try:
                return await handler(request)
            except Exception as exc:
                self.state.update(status="researching", last_error=f"{type(exc).__name__}: {exc}")
                self.save()
                return web.json_response({"error": self.state["last_error"]}, status=400)

        app = web.Application(middlewares=[auth])

        async def direction(request):
            body = await request.json()
            self.state.update(
                direction=str(body["direction"])[:200], hypothesis=str(body["hypothesis"])[:1500]
            )
            self.save()
            return web.json_response({"ok": True})

        async def status(request):
            # Do not replace the baseline under an in-flight measurement.
            if not self.lock.locked():
                self.sync_round()
            return web.json_response(
                {
                    "round": self.round_id,
                    "baseline": self.baseline,
                    "production": read_json(self.root / "optimization.json", {}),
                    "measuring": self.lock.locked(),
                }
            )

        async def trial(request):
            body = await request.json()
            if self.lock.locked():
                return web.json_response(
                    {"error": "A measurement already owns the research GPU"}, status=409
                )
            async with self.lock:
                return web.json_response(await self.trial(body))

        async def experiment(request):
            body = await request.json()
            if self.lock.locked():
                return web.json_response(
                    {"error": "One GPU job is already queued or running"}, status=409
                )
            async with self.lock:
                identity, _ = freeze_bundle(Path(body["candidate"]), self.workspace, self.root)
                self.state.update(
                    direction=body["direction"], hypothesis=body["hypothesis"], status="queued"
                )
                self.save()
                try:
                    return web.json_response(
                        await self.engine.run(
                            {"kind": "experiment", "bundle_sha256": identity},
                            minutes=int(body.get("minutes", 30)),
                        )
                    )
                finally:
                    self.state["status"] = "researching"
                    self.save()

        async def document(request):
            body = await request.json()
            note_id = str(body.get("note_id", ""))
            if len(note_id) != 20 or any(c not in "0123456789abcdef" for c in note_id):
                raise ValueError("A valid note_id from the measurement response is required")
            async with self.lock:
                value = format_queued_note(
                    self.root,
                    self.root / "notes-outbox" / (note_id + ".json"),
                    validate_writeup(body.get("writeup")),
                )
                self.state["notes"] = (
                    await asyncio.to_thread(publish_pending, self.root) if self.auto_publish else []
                )
                value = read_json(self.root / "notes-outbox" / (note_id + ".json"))
                self.save()
                return web.json_response(
                    {
                        "id": note_id,
                        "status": value["status"],
                        "error": value.get("error"),
                        "publications": self.state["notes"],
                    }
                )

        async def trace_list(request):
            from .traffic import seal_trace, traces

            error = None
            try:
                await asyncio.to_thread(seal_trace, self.root)
            except ValueError as exc:
                error = str(exc)
            return web.json_response({"traces": traces(self.root), "capture_status": error})

        async def replay_recorded(request):
            from .traffic import load_trace

            body = await request.json()
            load_trace(self.root, body.get("trace_id"))
            if self.lock.locked():
                return web.json_response(
                    {"error": "One GPU job is already queued or running"}, status=409
                )
            async with self.lock:
                self.sync_round()
                identity, _ = freeze_bundle(Path(body["candidate"]), self.workspace, self.root)
                details = {**self.baseline, "launch_kind": "bundle", "bundle_sha256": identity}
                details.pop("id", None)
                release = {"id": digest(details), **details}
                value = await self.engine.run(
                    {
                        "kind": "trial",
                        "baseline": self.baseline,
                        "candidate": release,
                        "index": int(time.time()),
                        "trace_id": body["trace_id"],
                    }
                )
                return web.json_response(
                    {
                        "trace_id": body["trace_id"],
                        "records": value["records"],
                        "note": "Exploratory replay. Submit a documented trial for candidate review.",
                    }
                )

        app.router.add_post("/traces", trace_list)
        app.router.add_post("/replay", replay_recorded)
        app.router.add_post("/direction", direction)
        app.router.add_post("/status", status)
        app.router.add_post("/trial", trial)
        app.router.add_post("/experiment", experiment)
        app.router.add_post("/document", document)
        return app

    async def trial(self, body):
        self.sync_round()
        trial_round = self.round_id
        validate_writeup(body.get("writeup"))
        identity, _ = freeze_bundle(Path(body["candidate"]), self.workspace, self.root)
        trial_key = (self.baseline["id"], identity)
        if trial_key in self.seen_bundles:
            raise ValueError(
                "This exact frozen bundle was already measured; submit a changed candidate"
            )
        release_body = {
            **self.baseline,
            "parent_release": self.baseline["id"],
            "launch_kind": "bundle",
            "bundle_sha256": identity,
            "config": body.get("summary", {}),
            "research_model": self.model,
        }
        release_body.pop("id", None)
        release = {"id": digest(release_body), **release_body}
        index = len(self.state["trials"])
        self.state.update(
            direction=body["direction"],
            hypothesis=body["hypothesis"],
            status="measuring",
            current_release=release,
            trial_started_at=time.time(),
        )
        self.save()
        item = {
            "index": index,
            "round": trial_round,
            "baseline": self.baseline["id"],
            "direction": body["direction"],
            "hypothesis": body["hypothesis"],
            "release": release["id"],
            "bundle_sha256": identity,
            "config": release["config"],
            "decision": "measuring",
        }
        self.state["trials"].append(item)
        try:
            await self.engine.prepare(
                self.baseline,
                release,
                index,
                **({"trace_id": body["trace_id"]} if body.get("trace_id") else {}),
            )
            # Fresh paired workload identity across sequential baseline and candidate runs.
            control = await self.measure(self.baseline, split="validation", index=index)
            if self.baseline_checks is None:
                self.baseline_checks = control["correctness"]
                if not any(c["pass"] for c in self.baseline_checks):
                    raise RuntimeError("The new baseline failed every correctness smoke check")
                atomic_json(self.workspace / "baseline-results.json", control)
            candidate = await self.measure(release, split="validation", index=index)
            self.seen_bundles.add(trial_key)
            item["measured"] = True
            a, b = control["metrics"], candidate["metrics"]

            def guards(control, candidate):
                a, b = control["metrics"], candidate["metrics"]
                safe = not a["errors"] and not b["errors"] and a["p95_tpot_ms"] and b["p95_tpot_ms"]
                safe = safe and all(
                    not base["pass"] or new["pass"]
                    for base, new in zip(control["correctness"], candidate["correctness"])
                )
                safe = safe and all(
                    not base["pass"] or new["pass"]
                    for base, new in zip(self.baseline_checks, control["correctness"])
                )
                safe = safe and all(m["max_dispatch_lag_ms"] < 250 for m in (a, b))
                safe = safe and b["p95_ttft_ms"] <= min(
                    self.policy.ttft_slo * 1000, a["p95_ttft_ms"] * (1 + self.policy.max_regression)
                )
                safe = safe and b["p95_e2e_ms"] <= min(
                    self.policy.e2e_slo * 1000, a["p95_e2e_ms"] * (1 + self.policy.max_regression)
                )
                safe = safe and b["p95_tpot_ms"] <= min(
                    self.policy.tpot_slo * 1000, a["p95_tpot_ms"] * (1 + self.policy.max_regression)
                )
                return bool(safe)

            safe = guards(control, candidate)
            gain = 1 - b["p95_tpot_ms"] / a["p95_tpot_ms"] if safe else None
            e2e_gain = b["e2e_tps"] / a["e2e_tps"] - 1 if safe else None
            repeat_gain = None
            qualifies = bool(safe and gain >= self.policy.min_gain)
            item.update(
                metrics=b,
                baseline_metrics=a,
                gain=gain,
                e2e_tps_gain=e2e_gain,
                decision="promising" if qualifies else "rejected",
                reason="Independent development measurement qualifies for production shadow testing"
                if qualifies
                else "No qualifying measured improvement with the required guards",
            )
            if e2e_gain is not None and e2e_gain >= 0.10:
                # Reverse order on a fresh split to reduce warm-up/order effects.
                repeat_candidate = await self.measure(release, split="confirmation", index=index)
                repeat_control = await self.measure(
                    self.baseline, split="confirmation", index=index
                )
                repeat_safe = guards(repeat_control, repeat_candidate)
                ra, rb = repeat_control["metrics"], repeat_candidate["metrics"]
                repeat_gain = rb["e2e_tps"] / ra["e2e_tps"] - 1 if repeat_safe else -1
                evidence = {
                    "mode": "live",
                    "run_id": self.root.name,
                    "trial": index,
                    "direction": body["direction"],
                    "hypothesis": body["hypothesis"],
                    "release": release,
                    "baseline_release": self.baseline,
                    "writeup": body["writeup"],
                    "baseline_writeup": read_json(self.root / "baseline-writeups.json", {}).get(
                        self.baseline["id"], {}
                    ),
                    "correctness": [
                        {"baseline": control["correctness"], "candidate": candidate["correctness"]},
                        {
                            "baseline": repeat_control["correctness"],
                            "candidate": repeat_candidate["correctness"],
                        },
                    ],
                    "measurement": {
                        "warmup_description": f"Each measured phase followed at least {self.policy.warmup_seconds:g} seconds of workload warm-up, excluded from timing.",
                        "rps": self.policy.live_rps,
                        "tokens": self.policy.output_tokens,
                        "offset": index * 1000,
                        "trace_id": control.get("trace_id"),
                    },
                    "gpu": self.engine.info,
                    "workload": "Recorded OpenCode coding traffic, sealed request window; natural output lengths; original relative arrival timing"
                    if control.get("trace_id")
                    else "Startup probe workload",
                    "rounds": [
                        {
                            "baseline": a,
                            "candidate": b,
                            "e2e_tps_gain": e2e_gain,
                            "guards_pass": safe,
                        },
                        {
                            "baseline": ra,
                            "candidate": rb,
                            "e2e_tps_gain": repeat_gain,
                            "guards_pass": repeat_safe,
                        },
                    ],
                }
                note = queue_note(self.root, evidence)
                item["confirmation_e2e_tps_gain"] = repeat_gain
                if note:
                    item["breakthrough_note"] = note.name
            mailbox = candidate_path(self.root, trial_round)
            current_round = read_json(self.root / "optimization.json", {}).get("round", 1)
            if qualifies and current_round == trial_round and not mailbox.exists():
                frozen = {
                    "run_id": self.root.name,
                    "mode": "live",
                    "release": release,
                    "baseline": self.baseline,
                    "round": trial_round,
                    "writeup": body["writeup"],
                    "direction": body["direction"],
                    "confirmation": {
                        "baseline": a,
                        "candidate": b,
                        "gain": gain,
                        "e2e_tps_gain": e2e_gain,
                        "repeat_e2e_tps_gain": repeat_gain if qualifies else None,
                        "correctness": {
                            "baseline": control["correctness"],
                            "candidate": candidate["correctness"],
                        },
                    },
                    "created_at": time.time(),
                    "research_gpu": self.engine.info,
                }
                if rejected(self.root, frozen):
                    raise ValueError("The user rejected this code; choose a different idea")
                atomic_json(mailbox, frozen)
                writeups = read_json(self.root / "baseline-writeups.json", {})
                writeups[release["id"]] = body["writeup"]
                atomic_json(self.root / "baseline-writeups.json", writeups)
                self.state["candidate"] = frozen
                item["decision"] = "candidate frozen"
            # Freeze before awaiting publication so a stop cannot lose a qualifying candidate.
            if item.get("breakthrough_note"):
                self.state["notes"] = (
                    await asyncio.to_thread(publish_pending, self.root) if self.auto_publish else []
                )
                note = self.root / "notes-outbox" / item["breakthrough_note"]
                item["note_status"] = read_json(note)["status"]
                item["note_error"] = read_json(note).get("error")
            result = {
                **item,
                "candidate_frozen": self.state["candidate"] is not None,
                "production_round": current_round,
                "needs_revalidation": current_round != trial_round,
                "baseline_correctness": control["correctness"],
                "candidate_correctness": candidate["correctness"],
            }
            atomic_json(self.workspace / f"result-{index}.json", result)
            item["finished"] = True  # persisted by the finally save
            return result
        except Exception as exc:
            item.update(decision="failed", reason=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            await self.engine.stop()
            self.state["status"] = "researching"
            self.sync_round()
            self.save()


async def run_codex_research(
    root,
    engine,
    session,
    policy,
    provenance,
    *,
    binary="codex",
    seconds=9900,
    continuous=False,
    auto_publish=True,
    codex_model=CODEX_MODEL,
    runtime="lsf",
    resume=False,
    backend="codex",
    claude_model=None,
    claude_home=None,
):
    if backend == "claude-code" and not claude_model:
        raise ValueError("Claude Code requires an explicit model")
    executable = shutil.which(binary)
    if not executable:
        raise RuntimeError(
            f"The {backend} CLI is not installed on this execution host. "
            "Install it and authenticate before submitting the research job."
        )
    if backend == "claude-code":
        binary = str(Path(executable).resolve())
    if not shutil.which("git"):
        raise RuntimeError(
            "Git must be installed in the CPU research runtime before GPU experiments"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() not in ("", "-1", "none", "NoDevFiles"):
        raise RuntimeError(
            "The Astra controller must run in a CPU-only job without a GPU allocation"
        )
    if runtime == "lsf" and not os.environ.get("LSB_JOBID"):
        raise RuntimeError("The Astra controller requires a CPU-only LSF job")
    if runtime == "kubernetes" and not os.environ.get("KUBERNETES_SERVICE_HOST"):
        raise RuntimeError("The Astra controller requires a CPU-only Kubernetes Pod")
    if runtime not in ("lsf", "kubernetes"):
        raise ValueError("Unknown research runtime")
    policy.validate_live()
    lab = ResearchLab(
        root,
        engine,
        session,
        policy,
        provenance,
        auto_publish=auto_publish,
        codex_model=codex_model,
        scheduler=runtime,
        backend=backend,
        claude_model=claude_model,
        claude_home=claude_home,
    )
    if resume:
        lab.restore()
    lab.state["resume_identity"] = lab.resume_identity()
    if resume:
        lab.save()  # publish "starting" so watchers stop seeing the checkpoint's "stopped"
    if continuous:
        while not (root / "optimization.json").exists():
            await asyncio.sleep(1)
    await lab.initialize(resume=resume)
    # Short timeout: in-flight lab calls are long GPU waits, so cancel them on shutdown.
    runner = web.AppRunner(lab.application(), shutdown_timeout=5)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    scratch = Path(os.environ.get("CANARY_SCRATCH", "/tmp")) / f"astra-{root.name}"
    scratch.mkdir(parents=True, exist_ok=True)
    git = await asyncio.create_subprocess_exec("git", "init", "-q", str(lab.workspace))
    if await git.wait():
        raise RuntimeError("Could not initialize the research workspace")
    publication_instructions = (
        "publishes a Markdown breakthrough note to the operator-configured CANARY_NOTES_REMOTE when configured; otherwise keeps it in the local outbox."
        if auto_publish
        else "keeps a formatted Markdown breakthrough note and its evidence locally in notes-outbox. "
        "Automatic publishing is disabled for both trial and document calls. "
        "Do not publish notes directly, push them to a remote, or run publish-notes; "
        "only the operator may explicitly publish them later."
    )
    prompt = f"""You are the autonomous vLLM researcher for this demo. Use your full judgment and creativity.
You run on CPU and hold NO GPU while thinking, coding, or writing notes. Do not access CUDA here.
For profiling, kernels, tests, or custom benchmarks, prepare a self-contained directory with launch.sh,
then submit it through the lab tool:
{sys.executable} -m canary_vllm.lab_client experiment --candidate /absolute/workspace/experiment \
  --direction '...' --hypothesis '...' --minutes 30
The tool freezes the files, submits one {GPU_KINDS[engine.gpu]["label"]} through the selected runtime scheduler, waits, returns logs/artifact paths, and releases it.
Inside launch.sh use CANARY_PYTHON, CANARY_MODEL_PATH, CANARY_RELEASE_DIR (read-only frozen files),
CANARY_OUTPUT_DIR (writable results), CANARY_WARMUP_SECONDS, and the allocated CUDA_VISIBLE_DEVICES.
The working directory is CANARY_OUTPUT_DIR; refer to input files through CANARY_RELEASE_DIR.
Include all necessary work in the script before submission. Exit promptly when it finishes; never sleep
or wait for more agent instructions inside a GPU job. Do not submit scheduler jobs directly or use production GPUs.
At most one queued/running research GPU job is allowed. Do CPU analysis and report writing between jobs.
You have complete freedom to investigate scheduling, batching, caching, compilation, Python/CUDA/Triton kernels,
and vLLM source code in your workspace. This is not a preset parameter sweep. Use the internet, profilers,
tests, and any tools available here. Keep the supplied model weights and inference task unchanged
so a serving improvement is meaningful. Preserve correctness. The baseline model is {MODEL}.
The independent supervisor and rollout measurements are outside your workspace and must not be changed.
Read baseline-context.json and baseline-results.json. Before each new trial call lab_client status.
The controller may promote a new baseline while you work; compare every new claim against the current
baseline, using the full source directory named in baseline-context.json. If a trial reports
needs_revalidation, its old-baseline result cannot deploy in the new round. Rebase and measure again.
Start by reporting your chosen research direction with:
{sys.executable} -m canary_vllm.lab_client direction --direction '...' --hypothesis '...'
Update that direction whenever your approach changes; it is displayed in the live UI.
Consult existing topic notes in the operator-configured notes repository, if available, for reusable findings.
Reuse a topic's descriptive slug when adding evidence for the same technique. Measure all claims freshly;
prior notes are research context, never a substitute for this supervisor's validation.
Every performance measurement phase must start with at least {policy.warmup_seconds:g} seconds of warm-up.
Exclude warm-up requests from reported timings. The supervisor enforces this separately before each
baseline, candidate, and confirmation measurement. Apply the same rule to your own performance experiments.

The candidate/ directory contains a copy of the starting baseline implementation. Edit it freely; include any modified
source files, kernels, and built artifacts needed by your serving stack. The supervisor will freeze and copy
this directory before evaluation. Do not include model weights, caches, secrets, or symlinks. Do not depend
on mutable files outside the candidate bundle. You may use the existing read-only Python runtime and model.
The launch script receives CANARY_PYTHON, CANARY_MODEL_PATH, CANARY_SERVED_MODEL, CANARY_PORT,
CANARY_RELEASE_DIR, and the single allocated CUDA_VISIBLE_DEVICES. It must bind to localhost on CANARY_PORT,
implement /health, /metrics, and OpenAI-compatible streaming /v1/chat/completions with token usage.
Use the same named model and preserve normal completion semantics. Work from CANARY_RELEASE_DIR, not
from a research checkout. Production A, B, and every research job use the same {GPU_KINDS[engine.gpu]["label"]} hardware class.
Keep that hardware target fixed; do not compare a candidate on one GPU type with a baseline on another.

When ready, call the trusted measurement tool and wait for its bounded GPU job:
{sys.executable} -m canary_vllm.lab_client trial --candidate '{lab.workspace / "candidate"}' \\
  --direction '...' --hypothesis '...' --summary '{{"change":"explain the configuration or code change"}}' --writeup writeup.json
Do not run another GPU experiment while this call is measuring. It reports actual baseline and candidate
timings and held-out correctness results. A qualifying result freezes the first candidate for independent
production validation. You cannot edit that snapshot. After handoff, continue your next optimization in
candidate/ and submit further trials; they are recorded for the next rollout and never replace the active one.
Whenever fresh independent validation and confirmation both show >=10% E2E TPS improvement, the supervisor
{publication_instructions} Explain your breakthrough
clearly in writeup.json before calling trial. Required JSON string fields: slug (descriptive reusable topic name,
such as gemma4-a100-decode-cuda-graphs, never a run ID/date), title, what_changed, why_it_worked, how_it_works,
and limitations. Distinguish measured facts from mechanism hypotheses and total gains from incremental gains.
The candidate review shows these fields to the user before deployment. In how_it_works, explain the proposed
optimization itself: the algorithm, data flow or GPU execution path that changes, and how that change removes
work or overhead. Describe the specific implementation in plain language. Keep experiment orchestration,
freezing, approval, benchmarking and rollout procedures out of this field; those are explained elsewhere in the UI.
The note must be usable across experiments from its text alone. The supervisor embeds your actual launch.sh,
source/configuration files, baseline command, complete standalone benchmark and measured metrics. Do not refer
to saved bundles, run IDs, private paths or an external research checkout. RESEARCH.md and README.md are omitted.
For binary artifacts include complete source_files (a JSON map of candidate/relative-path to file text) and
build_commands (shell text) that recreate them from the note. Include dependency installation in build_commands
when needed. Never include credentials or private prompt text. If note_status is needs_documentation, repair
the writeup and call lab_client document --note-id ID --writeup writeup.json (no new GPU measurement needed).
Missing documentation does not discard a measured candidate. E2E TPS is
total output tokens divided by summed request latency, including prefill and queueing, compared with the current deployed baseline for that round. Aggregate server TPS is reported separately. Never publish an unmeasured win yourself.
There is no prescribed sequence or allowed list of optimizations. Keep working throughout the allocation.
User messages arrive in your research session. Acknowledge guidance and explain your next step.
A candidate must receive explicit human approval before either production GPU loads it.
When the user rejects a candidate, discard that idea; do not repackage the rejected code.
Use lab_client traces to inspect sealed real traffic and lab_client replay --trace-id ID
--candidate candidate/ to measure that traffic on your single supervised GPU. Replay does not
execute coding-agent tools and does not establish benchmark solve rate.
Before submitting a recorded-traffic trial, check lab_client traces. If capture_status says
there are fewer than 16 requests, continue CPU research until a sealed window is available;
do not reserve a GPU while waiting for the traffic prerequisite.
A successful rollout starts another round with the deployed candidate as baseline. Do not stop after
a candidate is frozen or after a round completes. Prepare the next optimization during production
validation, and revalidate it against the new baseline before the next handoff. Persist useful context
in research-notes.md so a continuation can resume your work immediately.
If no valid win is found, report the real result. Never fabricate measurements or special-case the benchmark.
"""
    if resume:
        prompt = (
            "Resume your saved research. Read research-notes.md, existing candidate files, "
            "and lab_client status before acting. Preserve previous findings and pending "
            "approvals; the baseline has been remeasured. candidate/ holds your saved edits, "
            "not a fresh baseline copy, and you may keep your earlier research direction; "
            "the original instructions follow.\n\n" + prompt
        )
    (lab.workspace / "RESEARCH_TASK.md").write_text(prompt)
    env = {
        **os.environ,
        "CANARY_LAB_URL": f"http://localhost:{port}",
        "CANARY_LAB_TOKEN": lab.token,
        "CANARY_PYTHON": sys.executable,
        "CANARY_MODEL_PATH": engine.model_path,
        "CUDA_VISIBLE_DEVICES": "",
        "TMPDIR": str(scratch),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    if claude_home is not None:
        env["CLAUDE_CONFIG_DIR"] = str(claude_home)
    lab.state["continuous"] = continuous
    final_status = "stopped"
    try:
        if backend == "claude-code":
            from .claude_chat import ClaudeChat as Chat
        else:
            from .codex_chat import CodexChat as Chat

        while True:
            try:
                await Chat(lab).run(binary, env, prompt, continuous=continuous)
                break
            except (RuntimeError, ConnectionError, asyncio.TimeoutError) as exc:
                if not continuous:
                    raise
                lab.state.update(
                    status="retrying", chat_available=False, last_error=str(exc)[:1000]
                )
                lab.save()
                await asyncio.sleep(10)
    except Exception as exc:
        final_status = "failed"
        lab.state["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            # Cancel lab handlers first so a trial cut off by the stop ends as cancelled
            # (interrupted on resume), not as a failed GPU job after engine.stop() kills it.
            await runner.cleanup()
        finally:
            try:
                # An abandoned trial handler may still be inside its own engine.stop(); wait for it.
                async with lab.lock:
                    await engine.stop()
            finally:
                lab.state.update(status=final_status, chat_available=False)
                lab.save()
                atomic_json(
                    root / "research-complete.json",
                    {"status": lab.state["status"], "model": lab.model, "time": time.time()},
                )
