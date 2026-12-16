from __future__ import annotations

import asyncio
import copy
import os
import time

from .artifacts import atomic_json, read_json
from .baseline import assess_baseline
from .benchmark import correctness, replay, warmup, workload
from .config import digest
from .engine import diagnostic_telemetry
from .interaction import message, proposal, rejected, review_id
from .metrics import comparison, evaluate, shared_context_rejection, summary
from .rounds import candidate_path


class RolloutStopped(Exception):
    pass


class Inconclusive(RolloutStopped):
    pass


class Controller:
    def __init__(
        self,
        engines,
        router,
        journal,
        session,
        policy,
        baseline,
        *,
        simulate=False,
        keep_serving=False,
        continuous=False,
        max_rounds=None,
    ):
        self.engines, self.router, self.journal, self.session, self.policy = (
            engines,
            router,
            journal,
            session,
            policy,
        )
        self.baseline, self.simulate = baseline, simulate
        self.keep_serving = keep_serving or continuous
        self.continuous, self.max_rounds = continuous, max_rounds
        self.round_id = 1
        self.journal.state.update(round=1, continuous=continuous, completed_rounds=[])
        self.round_start_counts = dict(self.journal.state["counts"])
        self.abort = asyncio.Event()
        self.stop = asyncio.Event()
        self.load_task = None
        self.live_rps = policy.live_rps
        self.validated_rps = None
        self.candidate = None
        self.correctness_baseline = None
        self.startup_pairs = None
        for side, engine in self.engines.items():
            if getattr(engine, "remote", False):
                engine.on_recovery = lambda release, side=side: self.recover_replica(side, release)
        if continuous:
            self.announce_round()

    def announce_round(self):
        atomic_json(
            self.journal.root / "optimization.json",
            {
                "continuous": True,
                "round": self.round_id,
                "baseline": self.baseline,
                "updated_at": time.time(),
            },
        )

    @property
    def evidence_dir(self):
        return (
            self.journal.root / "rounds" / f"{self.round_id:04d}"
            if self.continuous
            else self.journal.root
        )

    def archive_round(self):
        winner = self.candidate["release"]
        state = self.journal.state
        if any(r["round"] == self.round_id for r in state["completed_rounds"]):
            return
        summary = {
            "round": self.round_id,
            "baseline": self.baseline["id"],
            "deployed": winner["id"],
            "completed_at": time.time(),
            "metrics": copy.deepcopy(state.get("metrics")),
            "counts": {
                k: v - self.round_start_counts.get(k, 0) for k, v in state["counts"].items()
            },
        }
        state["completed_rounds"].append(summary)
        atomic_json(
            self.journal.root / "rounds" / f"{self.round_id:04d}" / "report.json",
            self.journal.snapshot(),
        )
        self.journal.save(True)

    async def advance_round(self):
        winner = self.candidate["release"]
        for side in ("a", "b"):
            if (
                not self.engines[side].release
                or self.engines[side].release["id"] != winner["id"]
                or not await self.engines[side].healthy()
            ):
                raise RolloutStopped("Cannot promote a release that is not healthy on both GPUs")
        self.archive_round()
        state = self.journal.state
        self.baseline, self.candidate = winner, None
        self.correctness_baseline = self.promoted_correctness
        self.round_id += 1
        self.round_start_counts = dict(state["counts"])
        self.router.mode, self.router.exposure = "balanced", 0
        state.update(
            round=self.round_id,
            baseline=winner,
            candidate=None,
            review=None,
            exposure=0,
            metrics=None,
            gate=None,
            warmup=None,
            baseline_check={},
            metrics_window=None,
            validated_rps=None,
        )
        state.pop("last_measurement", None)
        self.announce_round()
        self.journal.phase(
            "baseline",
            f"Round {self.round_id}: the deployed version is now the baseline. Serving continues while it is checked.",
        )
        self.journal.emit("round_started", baseline=winner["id"])

    async def checkpoint(self):
        if self.abort.is_set():
            raise RolloutStopped("Aborted by user")

    async def recover_replica(self, side, release):
        self.journal.emit("gpu_recovery_started", gpu=side, release=release["id"])
        await self.warm(side, release, recovery=True)
        self.journal.emit("gpu_recovery_completed", gpu=side, release=release["id"])

    async def warm(self, side, release, *, recovery=False, rps=None):
        await self.engines[side].start(release)
        await self.warm_direct(
            side,
            f"load_{side}_{release['id']}",
            self.live_rps if rps is None else rps,
            recovery=recovery,
        )
        if getattr(self.engines[side], "remote", False):
            self.engines[side].mark_ready()
        self.journal.state["gpus"][side]["status"] = "ready"
        self.journal.emit("gpu_ready", gpu=side, release=release["id"])

    async def warm_direct(self, side, name, rps, *, recovery=False):
        self.hide_warmup_metrics()
        self.journal.state["metrics_window"] = {"phase": f"{name}_warmup", "kind": "warmup"}

        async def progress(value):
            self.journal.state["warmup"] = {
                **value,
                "target": name,
                "gpu": side,
                "offered_rps": rps,
            }
            self.journal.state["metrics"] = None
            self.journal.state["gate"] = {
                "decision": "warming",
                "reasons": ["Warm-up traffic is excluded from decision metrics"],
            }
            self.journal.save()

        dispatched, completed = self.direct_callbacks(side, name)
        task = asyncio.create_task(
            warmup(
                self.session,
                self.engines[side].endpoint,
                seconds=self.policy.warmup_seconds,
                rps=rps,
                tokens=self.policy.output_tokens,
                timeout=self.policy.request_timeout,
                on_progress=progress,
                split=f"{name}_warmup",
                on_request=dispatched,
                on_result=completed,
            )
        )
        try:
            while not task.done():
                if not recovery:
                    await self.checkpoint()
                await asyncio.wait({task}, timeout=0.2 if self.simulate else 1)
            record = await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.journal.record("warmups", {"target": name, "gpu": side, **record})
        if record["status"] == "failed":
            raise RolloutStopped(f"GPU {side.upper()} failed warm-up")
        if not recovery:
            await self.checkpoint()

    def direct_callbacks(self, side, purpose):
        """Expose real readiness traffic separately from routed user requests."""

        async def dispatched(request_id):
            counts = self.journal.state.setdefault("readiness_traffic", {}).setdefault(
                side, {"sent": 0, "completed": 0, "errors": 0}
            )
            counts["sent"] += 1
            self.journal.emit(
                "direct_request_dispatched", gpu=side, request_id=request_id, purpose=purpose
            )

        async def completed(result):
            counts = self.journal.state["readiness_traffic"][side]
            counts["completed"] += 1
            counts["errors"] += bool(result["error"])
            self.journal.emit(
                "direct_request_completed",
                gpu=side,
                request_id=result["request_id"],
                success=not result["error"],
                purpose=purpose,
            )

        return dispatched, completed

    def hide_warmup_metrics(self):
        state = self.journal.state
        if state.get("metrics") is not None:
            state["last_measurement"] = copy.deepcopy(
                {k: state.get(k) for k in ("metrics", "metrics_window", "gate")}
            )
        state["metrics"] = None

    async def warm_traffic(self, name, *, seconds=None, count=4, baseline=False):
        seconds = self.policy.warmup_seconds if seconds is None else seconds
        phase = f"{name}_warmup"
        self.hide_warmup_metrics()
        self.journal.state["metrics_window"] = {"phase": phase, "kind": "warmup"}
        self.journal.state["gate"] = {
            "decision": "warming",
            "reasons": ["Warm-up traffic is excluded from decision metrics"],
        }
        self.journal.phase(
            phase,
            f"Warm up for {seconds:g} seconds before {name.replace('_', ' ')}. Measurement has not started.",
        )
        start = time.monotonic()
        timeout = max(
            seconds + self.policy.request_timeout,
            1.2 * count / self.live_rps + self.policy.request_timeout,
        )
        progress = {
            "status": "warming",
            "target": name,
            "seconds": seconds,
            "until": time.time() + seconds,
            "started_at": time.time(),
            "elapsed": 0,
            "requests": 0,
        }
        self.journal.state["warmup"] = progress
        next_diagnostic = 0
        while time.monotonic() - start < timeout:
            await self.guard()
            raw_pairs = self.router.phase_pairs(phase)
            pairs = [p for p in raw_pairs if not shared_context_rejection(p)]
            elapsed = time.monotonic() - start
            progress.update(
                elapsed=elapsed,
                requests=len(pairs),
                excluded_context_pairs=len(raw_pairs) - len(pairs),
            )
            if any(p[s]["error"] for p in pairs for s in ("a", "b")):
                raise RolloutStopped("Failed request during phase warm-up")
            if baseline and elapsed >= next_diagnostic:
                await self.baseline_diagnostics()
                next_diagnostic = elapsed + (1 if self.simulate else 15)
            if elapsed >= seconds and (self.router.mode != "mirror" or len(pairs) >= count):
                progress["status"] = "complete"
                self.journal.record("warmups", {**progress, "phase": phase})
                self.journal.emit(
                    "warmup_complete",
                    phase=phase,
                    target=name,
                    elapsed=elapsed,
                    requests=len(pairs),
                )
                await self.wait_unpaused()
                return True
            self.journal.save(True)
            await asyncio.sleep(0.1 if self.simulate else 0.5)
        progress["status"] = "incomplete"
        return False

    async def load(self):
        if self.policy.traffic_mode == "opencode" and not self.simulate:
            # The workload job owns real OpenCode sessions; never fill gaps with fake users.
            started = time.time()
            while not self.stop.is_set():
                status = read_json(self.journal.root / "benchmark.json", {})
                stale = time.time() - status.get("updated_at", started) > 90
                if stale or status.get("status") in ("failed", "stopped", "complete"):
                    detail = (
                        "Coding workload heartbeat expired"
                        if stale
                        else status.get("error", status.get("status"))
                    )
                    self.journal.emit("workload_stopped", detail=detail)
                    self.abort.set()
                    return
                try:
                    await asyncio.wait_for(self.stop.wait(), 2)
                except asyncio.TimeoutError:
                    pass
            return
        pending = set()
        i = 0
        scheduled = time.monotonic()

        async def issue(index):
            payload, stratum = workload(index, split="production", tokens=self.policy.output_tokens)
            try:
                await self.router.dispatch(payload, f"user-{index % 1000}", stratum)
            except Exception as exc:
                self.journal.emit("request_failed", error=str(exc))
                self.abort.set()

        try:
            while not self.stop.is_set():
                await asyncio.sleep(max(0, scheduled - time.monotonic()))
                lag = max(0, time.monotonic() - scheduled)
                if lag > 0.25:
                    if not self.simulate:
                        self.journal.emit(
                            "load_limit",
                            reason="Generator cannot maintain the offered arrival schedule",
                            dispatch_lag=lag,
                        )
                        self.abort.set()
                        break
                    # A local demo may be suspended by host scheduling. Resume
                    # from now without a catch-up burst; keep actual timings and
                    # report the interruption. Live evidence retains its guard.
                    scheduled = time.monotonic()
                    self.journal.emit("simulation_load_rescheduled", dispatch_lag=lag)
                if len(pending) >= 64:
                    self.journal.emit("load_limit", reason="Generator in-flight cap reached")
                    self.abort.set()
                    break
                task = asyncio.create_task(issue(i))
                pending.add(task)
                task.add_done_callback(pending.discard)
                i += 1
                scheduled += 1 / self.live_rps
        finally:
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def guard(self):
        await self.checkpoint()
        if self.validated_rps and self.live_rps > self.validated_rps * 0.5 + 1e-9:
            raise RolloutStopped("Offered load exceeds the validated low-traffic window")
        observed = self.router.observed_rps()
        self.journal.state["observed_rps"] = observed
        if (
            self.validated_rps
            and time.monotonic() - self.router.started_at > 10
            and observed > self.validated_rps * 0.55 + 0.1
        ):
            raise RolloutStopped(
                "Measured gateway arrivals exceed the validated low-traffic window"
            )
        required = (
            ("a", "b")
            if self.router.mode in ("mirror", "balanced")
            else (("b",) if self.router.mode == "b_only" else ("a",))
        )
        for side in required:
            if not await self.engines[side].healthy():
                raise RolloutStopped(f"GPU {side.upper()} is not healthy")

    async def wait_unpaused(self):
        while self.journal.state["paused"]:
            await self.guard()
            await asyncio.sleep(0.2)

    async def stage(self, name, exposure, *, initial=False):
        await self.wait_unpaused()
        self.router.exposure = exposure
        self.journal.state["exposure"] = exposure
        self.journal.emit("exposure_changed", exposure=exposure)
        if not await self.warm_traffic(name):
            raise Inconclusive("Phase warm-up budget expired")
        self.journal.phase(
            name,
            "Both GPUs process every request. "
            + (
                "Only the baseline responds to users."
                if not exposure
                else f"Candidate responds to {exposure}% of user cohorts."
            ),
        )
        self.journal.state["metrics_window"] = {
            "phase": name,
            "releases": {s: self.engines[s].release["id"] for s in ("a", "b")},
        }
        start = time.monotonic()
        need = self.policy.min_pairs if initial else self.policy.stage_pairs
        minimum = self.policy.min_seconds if initial else self.policy.stage_seconds
        timeout = self.policy.observation_timeout(
            min(self.live_rps, max(0.02, self.router.observed_rps(300)))
            if self.policy.traffic_mode == "opencode" and not self.simulate
            else self.live_rps,
            initial=initial,
        )
        self.journal.emit(
            "observation_budget",
            phase=name,
            timeout_seconds=timeout,
            required_pairs=need,
            live_rps=self.live_rps,
        )
        while time.monotonic() - start < timeout:
            await self.guard()
            if self.journal.state["paused"]:
                await asyncio.sleep(0.5)
                continue
            pairs = self.router.phase_pairs(name)
            eligible = [p for p in pairs if not shared_context_rejection(p)]
            self.journal.state["metrics"] = comparison(pairs, self.policy)
            self.journal.state["gate"] = {
                "decision": "collecting",
                "pairs": len(eligible),
                "required_pairs": need,
                "excluded_context_pairs": len(pairs) - len(eligible),
                "elapsed": time.monotonic() - start,
                "required_seconds": minimum,
                "reasons": ["Collecting matched observations"],
            }
            if any(p[side]["error"] for p in eligible for side in ("a", "b")):
                raise RolloutStopped("Failed or incomplete request during paired validation")
            if len(eligible) >= need and time.monotonic() - start >= minimum:
                # Exactly one planned statistical look per stage. No repeated peeking until success.
                gate = await asyncio.to_thread(
                    evaluate, pairs, time.monotonic() - start, self.policy, initial=initial
                )
                self.journal.state["gate"] = gate
                self.journal.state["metrics"] = gate["metrics"]
                self.journal.emit("gate_evaluated", phase=name, **gate)
                self.journal.record("gates", {"phase": name, **gate})
                if gate["decision"] == "abort":
                    raise RolloutStopped("; ".join(gate["reasons"]))
                if gate["decision"] != "expand":
                    raise Inconclusive("; ".join(gate["reasons"]))
                return
            self.journal.save(True)
            await asyncio.sleep(0.5 if self.simulate else 2)
        raise Inconclusive("Observation budget expired without enough evidence")

    async def parallel_warm(self, release, *, rps=None):
        async with asyncio.TaskGroup() as tasks:
            for side in ("a", "b"):
                tasks.create_task(self.warm(side, release, rps=rps))

    async def calibrate(self, *, warmed_rate=None, background=False):
        self.journal.phase(
            "calibrating",
            "Validate twice the intended live rate on each baseline GPU concurrently.",
        )
        for attempt in range(3):
            rate = self.live_rps * 2
            direct_rate = self.live_rps if background else rate

            async def check(side):
                # Startup already sustained this exact rate on both loaded engines.
                # A reduced rate is a new workload and still gets its own warm-up.
                if attempt or warmed_rate != rate:
                    await self.warm_direct(side, f"calibration_{attempt}_{side}", direct_rate)
                dispatched, completed = self.direct_callbacks(side, "capacity_check")
                samples = await replay(
                    self.session,
                    self.engines[side].endpoint,
                    count=12 if self.simulate else 32,
                    rps=direct_rate,
                    tokens=self.policy.output_tokens,
                    split="calibration",
                    timeout=self.policy.request_timeout,
                    on_request=dispatched,
                    on_result=completed,
                )
                m = summary(samples)
                atomic_json(
                    self.evidence_dir / f"calibration-{attempt}-{side}.json",
                    {
                        "gpu": side,
                        "offered_rps": rate,
                        "direct_rps": direct_rate,
                        "background_rps": rate - direct_rate,
                        "metrics": m,
                        "samples": samples,
                    },
                )
                valid = not m["errors"] and m["p95_ttft_ms"] and m["p95_tpot_ms"]
                valid = (
                    valid
                    and m["p95_ttft_ms"] <= self.policy.ttft_slo * 1000
                    and m["p95_tpot_ms"] <= self.policy.tpot_slo * 1000
                )
                return bool(
                    valid
                    and m["p95_e2e_ms"] <= self.policy.e2e_slo * 1000
                    and m["max_dispatch_lag_ms"] < 250
                )

            async with asyncio.TaskGroup() as tasks:
                checks = [tasks.create_task(check(side)) for side in ("a", "b")]
            if all(t.result() for t in checks):
                self.validated_rps = rate
                self.journal.state.update(live_rps=self.live_rps, validated_rps=rate)
                self.startup_pairs = (
                    await self.measure_startup_baseline(rate, background_rps=rate - direct_rate)
                    if background
                    else await self.measure_startup_baseline(rate)
                )
                return
            self.live_rps /= 2
        raise RuntimeError("Could not establish a safe low-load window on both GPUs")

    async def measure_startup_baseline(self, rate, *, background_rps=0):
        """Fresh A/A samples at the just-warmed calibration rate, before live routing."""
        await self.checkpoint()
        self.journal.phase(
            "aa",
            "Startup warm-up is complete. Compare identical baseline code at the calibrated rate using fresh matched requests.",
        )
        self.journal.state["metrics_window"] = {
            "phase": "aa",
            "kind": "baseline",
            "offered_rps": rate,
            "releases": {s: self.engines[s].release["id"] for s in ("a", "b")},
        }
        self.journal.state["gate"] = {
            "decision": "collecting",
            "required_pairs": self.policy.aa_pairs,
            "reasons": ["Warm-up complete; collecting a separate A/A measurement window"],
        }
        self.journal.state.setdefault("baseline_check", {})
        await self.baseline_diagnostics()

        async def measure(side):
            dispatched, completed = self.direct_callbacks(side, "baseline_comparison")
            return await replay(
                self.session,
                self.engines[side].endpoint,
                count=self.policy.aa_pairs,
                rps=rate - background_rps,
                tokens=self.policy.output_tokens,
                split="startup_aa",
                timeout=self.policy.request_timeout,
                on_request=dispatched,
                on_result=completed,
            )

        async with asyncio.TaskGroup() as tasks:
            runs = {side: tasks.create_task(measure(side)) for side in ("a", "b")}
        samples = {
            side: {item["request_id"]: item for item in task.result()}
            for side, task in runs.items()
        }
        if set(samples["a"]) != set(samples["b"]) or len(samples["a"]) != self.policy.aa_pairs:
            raise RolloutStopped("Missing matched requests during startup baseline comparison")
        pairs = [
            {
                "request_id": key,
                "phase": "aa",
                "exposure": 0,
                "releases": {s: self.engines[s].release["id"] for s in ("a", "b")},
                "a": samples["a"][key],
                "b": samples["b"][key],
            }
            for key in samples["a"]
        ]
        atomic_json(
            self.evidence_dir / "baseline-startup.json",
            {
                "offered_rps": rate,
                "background_rps": background_rps,
                "warmup_seconds": self.policy.warmup_seconds,
                "warmup_source": "preceding startup/calibration workload",
                "pairs": pairs,
            },
        )
        await self.baseline_diagnostics()
        if any(p[side]["error"] for p in pairs for side in ("a", "b")):
            raise RolloutStopped("Failed request during baseline validation")
        await self.checkpoint()
        return pairs

    async def baseline_diagnostics(self):
        async def capture(side):
            info = copy.deepcopy(self.journal.state["gpus"].get(side, {}))
            try:
                if not self.simulate:
                    engine = self.engines[side]
                    info.update(
                        await engine.diagnostics()
                        if getattr(engine, "remote", False)
                        else await diagnostic_telemetry(engine.device)
                    )
            except Exception as exc:
                info["diagnostic_error"] = str(exc)[:200]
            return info

        a, b = await asyncio.gather(capture("a"), capture("b"))
        snapshot = {
            "time": time.time(),
            "phase": self.journal.state["phase"],
            "host_load": list(os.getloadavg()),
            "gpus": {"a": a, "b": b},
            "live_rps": self.live_rps,
            "observed_rps": self.router.observed_rps(),
            "inflight": dict(self.router.inflight),
        }
        self.journal.record("baseline-diagnostics", snapshot)
        self.journal.state["baseline_check"]["diagnostics"] = snapshot

    async def baseline_window(self, name, detail, count, seconds):
        self.journal.state["metrics_window"] = {
            "phase": name,
            "kind": "baseline",
            "releases": {s: self.baseline["id"] for s in ("a", "b")},
        }
        self.journal.phase(name, detail)
        start = time.monotonic()
        timeout = max(
            self.policy.stage_timeout,
            seconds + self.policy.request_timeout,
            1.2 * count / self.live_rps + self.policy.request_timeout,
        )
        check = self.journal.state["baseline_check"]
        check.update(
            step=name,
            required_pairs=count,
            required_seconds=seconds,
            deadline=time.time() + timeout,
        )
        next_diagnostic = 0
        while time.monotonic() - start < timeout:
            await self.guard()
            raw_pairs = self.router.phase_pairs(name)
            pairs = [p for p in raw_pairs if not shared_context_rejection(p)]
            elapsed = time.monotonic() - start
            check.update(
                pairs=len(pairs),
                elapsed=elapsed,
                excluded_context_pairs=len(raw_pairs) - len(pairs),
            )
            self.journal.state["metrics"] = comparison(raw_pairs, self.policy)
            self.journal.state["gate"] = {
                "decision": "collecting",
                "pairs": len(pairs),
                "required_pairs": count,
                "excluded_context_pairs": len(raw_pairs) - len(pairs),
                "elapsed": elapsed,
                "required_seconds": seconds,
                "reasons": [detail],
            }
            if any(p[side]["error"] for p in pairs for side in ("a", "b")):
                raise RolloutStopped("Failed request during baseline validation")
            if elapsed >= next_diagnostic:
                await self.baseline_diagnostics()
                next_diagnostic = elapsed + (1 if self.simulate else 15)
            # One decision after this complete, predeclared window; never early pass.
            if len(pairs) >= count and elapsed >= seconds and not self.journal.state["paused"]:
                return pairs
            self.journal.save(True)
            await asyncio.sleep(0.1 if self.simulate else 0.5)
        check["timeout_reason"] = f"{name}: observation budget expired"
        return None

    async def baseline_hold(self, reason):
        self.router.mode, self.router.exposure = "balanced", 0
        self.journal.state["exposure"] = 0
        check = self.journal.state["baseline_check"]
        check.update(
            status="held", reason=reason, hold_until=time.time() + self.policy.aa_hold_seconds
        )
        self.journal.state["gate"] = {"decision": "hold", "reasons": [reason]}
        self.journal.phase(
            "baseline_hold",
            "Baseline serving continues; promotion is on hold for investigation. Research and the dashboard remain active.",
        )
        deadline = time.monotonic() + self.policy.aa_hold_seconds
        while time.monotonic() < deadline:
            await self.guard()
            candidate = read_json(candidate_path(self.journal.root))
            if candidate:
                # Display only. Deployment still requires the provenance checks below.
                self.journal.state["candidate"] = candidate
            await self.baseline_diagnostics()
            self.journal.save(True)
            try:
                await asyncio.wait_for(
                    self.abort.wait(),
                    timeout=min(1 if self.simulate else 10, max(0, deadline - time.monotonic())),
                )
            except asyncio.TimeoutError:
                pass
            await self.checkpoint()
        check["status"] = "unresolved"
        self.journal.phase(
            "baseline_unresolved",
            "Baseline investigation budget ended without a trustworthy comparison. No candidate was served; diagnostics are saved. The independent researcher is unaffected.",
        )
        return False

    async def check_baseline(self):
        self.router.mode, self.router.exposure = "mirror", 0
        self.journal.state["exposure"] = 0
        check = {
            "status": "checking",
            "max_difference": self.policy.aa_max_difference,
            "cause": "Not established. Warm-up, GPU clocks, host load and engine queue/cache state are being checked.",
            "protocol": {
                "warmup_pairs": self.policy.aa_warmup_pairs,
                "warmup_seconds": self.policy.aa_warmup_seconds,
                "confirmation_pairs": self.policy.aa_confirmation_pairs,
                "confirmation_seconds": self.policy.aa_confirmation_seconds,
            },
        }
        diagnostics = self.journal.state.get("baseline_check", {}).get("diagnostics")
        if diagnostics:
            check["diagnostics"] = diagnostics
        self.journal.state["baseline_check"] = check
        if self.startup_pairs is not None:
            pairs, self.startup_pairs = self.startup_pairs, None
            check["protocol"].update(
                initial_offered_rps=self.validated_rps,
                initial_warmup="Shared startup/calibration warm-up; fresh A/A samples",
            )
        else:
            if not await self.warm_traffic("aa", baseline=True):
                return await self.baseline_hold("Initial baseline warm-up budget expired")
            pairs = await self.baseline_window(
                "aa",
                "Compare identical baseline code on both serving GPUs.",
                self.policy.aa_pairs,
                0,
            )
        if pairs is None:
            return await self.baseline_hold(check["timeout_reason"])
        initial = assess_baseline(pairs, self.policy)
        self.journal.state["metrics"] = initial["metrics"]
        check["initial"] = initial
        self.journal.record("gates", {"phase": "aa", **initial})
        if initial["decision"] == "pass":
            check["status"] = "passed"
            self.journal.state["gate"] = initial
            return True
        check["status"] = "investigating"
        self.journal.emit("baseline_investigation_started", reason="; ".join(initial["reasons"]))
        # Keep the engines loaded and use the existing low-rate mirrored traffic.
        # Warm-up observations stay in their own phase and cannot enter confirmation.
        if not await self.warm_traffic(
            "aa_confirmation",
            seconds=max(self.policy.warmup_seconds, self.policy.aa_warmup_seconds),
            count=self.policy.aa_warmup_pairs,
            baseline=True,
        ):
            return await self.baseline_hold("Investigation warm-up budget expired")
        pairs = await self.baseline_window(
            "aa_confirmation",
            "Fresh baseline confirmation after warm-up. Checking the full window and both time halves before promotion.",
            self.policy.aa_confirmation_pairs,
            self.policy.aa_confirmation_seconds,
        )
        if pairs is None:
            return await self.baseline_hold(check["timeout_reason"])
        result = assess_baseline(pairs, self.policy, confirmation=True)
        check["confirmation"] = result
        self.journal.state["gate"] = result
        self.journal.record("gates", {"phase": "aa_confirmation", **result})
        if result["decision"] != "pass":
            return await self.baseline_hold("; ".join(result["reasons"]))
        check.update(
            status="recovered",
            cause="The mismatch cleared after warm-up and longer observation. This does not establish the original cause.",
        )
        self.journal.emit("baseline_recovered", reason=check["cause"])
        self.journal.save(True)
        return True

    def accept_candidate(self, candidate):
        expected_mode = "simulated" if self.simulate else "live"
        if candidate["run_id"] != self.journal.root.name or candidate["mode"] != expected_mode:
            raise RuntimeError("Wrong run or simulator candidate cannot be deployed")
        if (
            candidate["baseline"]["id"] != self.baseline["id"]
            or candidate["release"]["source_commit"] != self.baseline["source_commit"]
        ):
            raise RuntimeError("Candidate provenance does not match the experiment")
        if self.continuous and candidate.get("round") != self.round_id:
            raise RuntimeError("Candidate belongs to another optimization round")
        release = candidate["release"]
        if release["id"] != digest({k: v for k, v in release.items() if k != "id"}):
            raise RuntimeError("Candidate release digest is invalid")
        if any(
            release[k] != self.baseline[k]
            for k in ("model", "snapshot", "runtime", "mode", "gpu_kind")
        ):
            raise RuntimeError("Candidate model or runtime provenance differs from the baseline")
        self.candidate = candidate
        self.journal.state["candidate"] = candidate

    def decide(self, body):
        review = self.journal.state.get("review") or {}
        if not self.candidate or review.get("status") != "pending":
            raise ValueError("No candidate is waiting for approval")
        if body.get("review_id") != review_id(self.candidate) or body.get(
            "review_id"
        ) != review.get("id"):
            raise ValueError("Candidate changed; reload its review before deciding")
        action = body.get("decision")
        if action not in ("approved", "rejected"):
            raise ValueError("Choose approved or rejected")
        review.update(
            status=action, reason=str(body.get("reason", ""))[:4000], decided_at=time.time()
        )
        atomic_json(self.evidence_dir / "decisions" / (review["id"] + ".json"), review)
        if action == "rejected":
            release = self.candidate["release"]
            atomic_json(
                self.journal.root / "rejections" / (review["id"] + ".json"),
                {"code": release.get("bundle_sha256") or release["id"], **review},
            )
            message(
                self.journal.root,
                "The user rejected candidate "
                + release["id"]
                + ". Discard this idea and choose a different approach. Reason: "
                + (review["reason"] or "No reason given"),
                role="user",
                kind="rejection",
            )
        self.journal.emit("candidate_decided", review_id=review["id"], decision=action)
        self.journal.save(True)
        return review

    async def await_approval(self):
        self.journal.state["review"] = proposal(self.journal.root, self.candidate)
        self.journal.phase(
            "awaiting_approval",
            "Review the proposed change. Both GPUs keep serving the baseline until you approve.",
        )
        while self.journal.state["review"]["status"] == "pending":
            await self.guard()
            await asyncio.sleep(0.1 if self.simulate else 1)
        return self.journal.state["review"]["status"] == "approved"

    def require_approval(self):
        review = self.journal.state.get("review") or {}
        if (
            not self.candidate
            or review.get("status") != "approved"
            or review.get("id") != review_id(self.candidate)
        ):
            raise RolloutStopped("This exact candidate has not been approved for deployment")

    async def run(self):
        while True:
            await self.run_round()
            if self.continuous and self.journal.state["phase"] == "complete":
                self.archive_round()
            if (
                not self.continuous
                or self.journal.state["phase"] != "complete"
                or self.abort.is_set()
            ):
                return
            if self.max_rounds and self.round_id >= self.max_rounds:
                return
            await asyncio.sleep(0.05 if self.simulate else 2)
            if self.abort.is_set():
                return
            await self.advance_round()

    async def run_round(self):
        try:
            if self.round_id == 1:
                self.journal.phase(
                    "baseline", "Load the starting baseline on both production GPUs."
                )
                startup_rate = self.live_rps * 2
                await self.parallel_warm(self.baseline, rps=startup_rate)
                if not self.simulate:
                    a, b = (self.engines[side].info for side in ("a", "b"))
                    if any(a[key] != b[key] for key in ("name", "memory_total_mb")):
                        raise RuntimeError(
                            "Production A and B must have matching GPU model and memory"
                        )
                self.correctness_baseline = await correctness(
                    self.session, self.engines["a"].endpoint
                )
                if not any(c["pass"] for c in self.correctness_baseline):
                    raise RuntimeError("Baseline correctness smoke cases did not pass")
                await self.calibrate(warmed_rate=startup_rate)
                self.load_task = asyncio.create_task(self.load())
            else:
                # Keep user traffic active. Mirroring supplies half the capacity
                # workload; readiness probes supply the other half on each GPU.
                self.router.mode, self.router.exposure = "mirror", 0
                await self.calibrate(background=True)
            self.journal.state["serving"] = True
            if not await self.check_baseline():
                return
            self.router.mode = "balanced"
            if not self.candidate:
                self.journal.phase(
                    "research",
                    "Both GPUs serve the current baseline while Astra prepares and measures candidates.",
                )
            deadline = (
                float("inf")
                if self.continuous
                else time.monotonic() + (300 if self.simulate else 9900)
            )
            while time.monotonic() < deadline:
                await self.guard()
                if not self.candidate:
                    incoming = read_json(candidate_path(self.journal.root))
                    if incoming and not rejected(self.journal.root, incoming):
                        self.accept_candidate(incoming)
                if self.candidate:
                    candidate = self.candidate
                    if await self.await_approval():
                        break
                    self.candidate = None
                    self.journal.state["candidate"] = None
                    mailbox = candidate_path(self.journal.root)
                    # Preserve the rejected manifest as evidence; free the slot for a different idea.
                    if (
                        read_json(mailbox, {}).get("release", {}).get("id")
                        == candidate["release"]["id"]
                    ):
                        mailbox.rename(
                            mailbox.with_name("rejected-" + review_id(candidate) + ".json")
                        )
                    self.journal.phase(
                        "research",
                        "Candidate rejected. Both GPUs serve the baseline while Astra explores another idea.",
                    )
                research = read_json(self.journal.root / "research.json", {})
                if research.get("status") in ("failed", "stopped", "no_win"):
                    raise Inconclusive(
                        research.get("error")
                        or f"Research {research['status']} without a qualifying candidate"
                    )
                await asyncio.sleep(1)
            if not self.candidate:
                raise Inconclusive("Research did not publish a candidate before the deadline")
            await self.guard()
            await self.wait_unpaused()
            self.require_approval()
            self.router.mode = "a_only"
            self.journal.phase(
                "preparing", "GPU A serves users while GPU B loads the frozen candidate."
            )
            await self.router.drain("b")
            await self.warm("b", self.candidate["release"])
            checks = await correctness(self.session, self.engines["b"].endpoint)
            self.promoted_correctness = checks
            atomic_json(
                self.journal.root / "production-correctness.json",
                {"baseline": self.correctness_baseline, "candidate": checks},
            )
            if self.continuous:
                atomic_json(
                    self.journal.root / "rounds" / f"{self.round_id:04d}" / "correctness.json",
                    {"baseline": self.correctness_baseline, "candidate": checks},
                )
            if any(
                base["pass"] and not new["pass"]
                for base, new in zip(self.correctness_baseline, checks)
            ):
                raise RolloutStopped(
                    "Candidate regressed on a baseline-passing correctness smoke case"
                )
            self.router.mode = "mirror"
            await self.stage("shadow", 0, initial=True)
            for exposure in self.policy.exposures:
                await self.stage(f"canary_{exposure}", exposure)
            await self.guard()
            await self.wait_unpaused()
            self.router.mode = "b_only"
            self.journal.phase(
                "replacing", "Candidate serves every user while GPU A is drained and upgraded."
            )
            await self.router.drain("a")
            await self.warm("a", self.candidate["release"])
            self.router.mode = "balanced"
            if not await self.warm_traffic("verifying"):
                raise Inconclusive("Final verification warm-up budget expired")
            self.journal.phase(
                "verifying", "Both GPUs now share traffic on the same frozen candidate."
            )
            for _ in range(4 if self.simulate else 15):
                await self.guard()
                await asyncio.sleep(1)
            if self.journal.state.get("last_measurement"):
                self.journal.state.update(self.journal.state["last_measurement"])
            self.journal.phase(
                "complete",
                "Both production GPUs run the validated candidate. The measured evidence is ready.",
            )
        except Exception as exc:
            terminal = (
                "inconclusive"
                if isinstance(exc, Inconclusive)
                else "aborted"
                if isinstance(exc, RolloutStopped)
                else "failed"
            )
            # Prefer a healthy, loaded baseline. If A was replaced, restore the frozen baseline explicitly.
            self.journal.emit("rollout_aborted", reason=str(exc), outcome=terminal)
            try:
                if (
                    self.engines["a"].release
                    and self.engines["a"].release["id"] == self.baseline["id"]
                    and await self.engines["a"].healthy()
                ):
                    self.router.mode, self.router.exposure = "a_only", 0
                    await self.router.drain("b")
                    if not (
                        self.engines["b"].release
                        and self.engines["b"].release["id"] == self.baseline["id"]
                        and await self.engines["b"].healthy()
                    ):
                        await self.warm("b", self.baseline, recovery=True)
                    self.router.mode = "balanced"
                else:
                    self.router.mode = "b_only" if await self.engines["b"].healthy() else "a_only"
                    await self.router.drain("a")
                    await self.warm("a", self.baseline, recovery=True)
                    self.router.mode, self.router.exposure = "a_only", 0
                    await self.router.drain("b")
                    if not (
                        self.engines["b"].release
                        and self.engines["b"].release["id"] == self.baseline["id"]
                        and await self.engines["b"].healthy()
                    ):
                        await self.warm("b", self.baseline, recovery=True)
                    self.router.mode = "balanced"
            except Exception as recovery:
                self.journal.emit("recovery_failed", error=str(recovery))
            self.journal.state["exposure"] = 0
            self.journal.phase(terminal, f"{type(exc).__name__}: {exc}")
        finally:
            serving = bool(self.keep_serving and self.load_task and not self.load_task.done())
            self.journal.state["serving"] = serving
            if not serving:
                await self.stop_traffic()
            self.journal.save(True)
            atomic_json(self.journal.root / "report.json", self.journal.snapshot())
            if self.continuous:
                atomic_json(
                    self.journal.root / "rounds" / f"{self.round_id:04d}" / "report.json",
                    self.journal.snapshot(),
                )
            else:
                marker = "rollout-complete.json" if serving else "production-complete.json"
                atomic_json(
                    self.journal.root / marker,
                    {"phase": self.journal.state["phase"], "serving": serving, "time": time.time()},
                )

    async def stop_traffic(self):
        self.stop.set()
        if self.load_task:
            await self.load_task
        await self.router.drain()
