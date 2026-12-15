import asyncio
import dataclasses
import time
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_metrics import pairs, rejected_pair

from canary_vllm.artifacts import Journal
from canary_vllm.baseline import assess_baseline
from canary_vllm.benchmark import replay, warmup
from canary_vllm.config import Policy
from canary_vllm.rollout import Controller, RolloutStopped


def test_baseline_checks_both_time_halves_and_undefined_observations():
    p = Policy()
    # Overall p95 agrees, but the first time half is systematically different.
    data = pairs(256, gain=0)
    for item in data[:128]:
        item["b"]["tpot"] *= 0.7
    assert assess_baseline(data, p)["decision"] == "pass"
    result = assess_baseline(data, p, confirmation=True)
    assert result["decision"] == "investigate"
    assert any("first_half" in reason for reason in result["reasons"])
    data[0]["b"]["tpot"] = None
    assert assess_baseline(data, p)["decision"] == "investigate"


def test_live_warmup_cannot_be_shortened_below_three_minutes():
    Policy().validate_live()
    dataclasses.replace(Policy(), warmup_seconds=300).validate_live()
    with pytest.raises(ValueError, match="180 seconds"):
        dataclasses.replace(Policy(), warmup_seconds=179).validate_live()
    with pytest.raises(ValueError, match="180 seconds"):
        dataclasses.replace(Policy(), aa_warmup_seconds=60).validate_live()


def controller_fixture(tmp_path, *, persistent=False, failure=False):
    policy = dataclasses.replace(
        Policy(),
        aa_pairs=8,
        aa_warmup_pairs=8,
        aa_confirmation_pairs=16,
        min_stratum=2,
        warmup_seconds=0.02,
        aa_warmup_seconds=0.02,
        aa_confirmation_seconds=0.15,
        aa_hold_seconds=0.15,
        live_rps=100,
    )
    journal = Journal(tmp_path, "investigation-test", "simulated")
    baseline = {"id": "baseline"}
    engines = {
        s: SimpleNamespace(
            healthy=AsyncMock(return_value=True), start=AsyncMock(), release=baseline
        )
        for s in ("a", "b")
    }
    requested = []

    def phase_pairs(phase):
        requested.append(phase)
        data = pairs(16, gain=0.25 if phase == "aa" or persistent else 0)
        if failure and phase == "aa":
            data[0]["b"]["error"] = "timeout"
        return data

    router = SimpleNamespace(
        mode="mirror",
        exposure=0,
        inflight=Counter(),
        started_at=time.monotonic(),
        observed_rps=lambda: 0,
        phase_pairs=phase_pairs,
        drain=AsyncMock(),
    )
    controller = Controller(engines, router, journal, None, policy, baseline, simulate=True)
    return controller, requested


async def test_transient_baseline_mismatch_investigates_then_recovers(tmp_path):
    controller, phases = controller_fixture(tmp_path)
    started = time.monotonic()
    assert await controller.check_baseline() is True
    assert time.monotonic() - started >= 0.19  # Both warm-ups and full confirmation duration.
    check = controller.journal.state["baseline_check"]
    assert check["status"] == "recovered"
    assert check["initial"]["metrics"]["gain"] == pytest.approx(0.25)
    assert check["confirmation"]["metrics"]["gain"] == pytest.approx(0)
    assert check["confirmation"]["metrics"]["paired"] == 16  # No initial/warm-up samples pooled in.
    assert "aa_warmup" in phases and "aa_confirmation_warmup" in phases
    assert controller.router.exposure == 0
    assert not controller.stop.is_set()
    for engine in controller.engines.values():
        engine.start.assert_not_called()
    assert (tmp_path / "baseline-diagnostics.jsonl").exists()


async def test_persistent_mismatch_holds_baseline_and_keeps_controller_alive(tmp_path):
    controller, phases = controller_fixture(tmp_path, persistent=True)
    task = asyncio.create_task(controller.check_baseline())
    async with asyncio.timeout(3):
        while controller.journal.state["phase"] != "baseline_hold":
            await asyncio.sleep(0.005)
        assert not task.done()
        assert controller.router.mode == "balanced" and controller.router.exposure == 0
        assert controller.journal.state["counts"]["candidate_selected"] == 0
        assert await task is False
    assert controller.journal.state["phase"] == "baseline_unresolved"
    assert (
        len([e for e in controller.journal.state["history"] if e["phase"] == "aa_confirmation"])
        == 1
    )
    assert not any(e["type"] == "rollout_aborted" for e in controller.journal.events)
    for engine in controller.engines.values():
        engine.start.assert_not_called()


async def test_actual_request_failures_still_stop_validation(tmp_path):
    controller, _ = controller_fixture(tmp_path, failure=True)
    with pytest.raises(RolloutStopped, match="Failed request"):
        await controller.check_baseline()


async def test_shared_context_rejection_does_not_restart_warmup_or_abort_baseline(tmp_path):
    controller, _ = controller_fixture(tmp_path)
    data = [*pairs(16, gain=0), rejected_pair()]
    controller.router.phase_pairs = lambda phase: data
    assert await controller.check_baseline() is True
    state = controller.journal.state
    assert state["warmup"]["requests"] == 16
    assert state["warmup"]["excluded_context_pairs"] == 1
    assert state["baseline_check"]["pairs"] == 16
    assert state["baseline_check"]["excluded_context_pairs"] == 1
    assert data[-1]["a"]["error"]  # The original observations remain intact.


@pytest.mark.parametrize("candidate_only", [False, True])
async def test_actual_rollout_stage_handles_shared_and_candidate_only_context_errors(
    tmp_path, candidate_only
):
    controller, _ = controller_fixture(tmp_path)
    controller.policy = dataclasses.replace(
        controller.policy, min_pairs=16, min_seconds=0, min_stratum=2, bootstrap_draws=100
    )
    controller.warm_traffic = AsyncMock(return_value=True)
    controller.guard = AsyncMock()
    rejected = rejected_pair()
    if candidate_only:
        rejected["a"] = pairs(1)[0]["a"]
    data = [*pairs(16), rejected]
    controller.router.phase_pairs = lambda phase: data
    if candidate_only:
        with pytest.raises(RolloutStopped, match="Failed or incomplete"):
            await controller.stage("shadow", 0, initial=True)
    else:
        await controller.stage("shadow", 0, initial=True)
        gate = controller.journal.state["gate"]
        assert gate["decision"] == "expand"
        assert gate["metrics"]["eligible_pairs"] == 16
        assert gate["metrics"]["excluded_context_pairs"] == 1
        assert gate["metrics"]["a"]["errors"] == gate["metrics"]["b"]["errors"] == 1


def test_warmup_hides_metrics_without_losing_the_last_measured_window(tmp_path):
    controller, _ = controller_fixture(tmp_path)
    state = controller.journal.state
    state.update(
        metrics={"paired": 128}, metrics_window={"phase": "canary_100"}, gate={"decision": "expand"}
    )
    controller.hide_warmup_metrics()
    assert state["metrics"] is None
    assert state["last_measurement"]["metrics_window"]["phase"] == "canary_100"
    controller.hide_warmup_metrics()
    assert state["last_measurement"]["metrics"]["paired"] == 128


async def test_operator_abort_remains_available_during_hold(tmp_path):
    controller, _ = controller_fixture(tmp_path, persistent=True)
    task = asyncio.create_task(controller.check_baseline())
    async with asyncio.timeout(3):
        while controller.journal.state["phase"] != "baseline_hold":
            await asyncio.sleep(0.005)
        controller.abort.set()
        with pytest.raises(RolloutStopped, match="Aborted by user"):
            await task


async def test_direct_warmup_sustains_duration_and_returns_separate_samples(monkeypatch):
    dispatched, completed = [], []

    async def fast_infer(*args, **kwargs):
        assert args[3] in dispatched
        return {"request_id": args[3], "error": None}

    monkeypatch.setattr("canary_vllm.benchmark.infer", fast_infer)
    progress = []

    async def update(value):
        progress.append(value)

    async def on_request(request_id):
        dispatched.append(request_id)

    async def on_result(value):
        completed.append(value["request_id"])

    result = await warmup(
        None,
        "",
        seconds=0.08,
        rps=100,
        tokens=4,
        on_progress=update,
        on_request=on_request,
        on_result=on_result,
    )
    assert result["elapsed"] >= 0.08 and result["status"] == "complete"
    assert len(result["samples"]) == 9
    assert dispatched == completed and len(dispatched) == 9
    assert progress[0]["status"] == "warming" and progress[-1]["status"] == "complete"


async def test_cancelled_warmup_does_not_leave_inference_tasks(monkeypatch):
    active = set()

    async def slow_infer(*args, **kwargs):
        task = asyncio.current_task()
        active.add(task)
        try:
            await asyncio.sleep(10)
        finally:
            active.discard(task)

    monkeypatch.setattr("canary_vllm.benchmark.infer", slow_infer)
    task = asyncio.create_task(replay(None, "", count=100, rps=100))
    await asyncio.sleep(0.04)
    assert active
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not active


async def test_both_cards_calibrate_concurrently_and_weaker_card_limits_rate(tmp_path, monkeypatch):
    controller, _ = controller_fixture(tmp_path)
    controller.live_rps = 0.8
    for side, engine in controller.engines.items():
        engine.endpoint = side
    controller.warm_direct = AsyncMock()
    controller.measure_startup_baseline = AsyncMock(return_value=[])
    active = set()
    overlapped = []

    async def measured(session, endpoint, **kw):
        active.add(endpoint)
        await asyncio.sleep(0.005)
        overlapped.append(len(active))
        active.discard(endpoint)
        return {"side": endpoint, "rate": kw["rps"]}

    def metrics(data):
        return {
            "errors": int(data["side"] == "b" and data["rate"] > 0.8),
            "p95_ttft_ms": 100,
            "p95_tpot_ms": 10,
            "p95_e2e_ms": 1000,
            "max_dispatch_lag_ms": 0,
        }

    monkeypatch.setattr("canary_vllm.rollout.replay", measured)
    monkeypatch.setattr("canary_vllm.rollout.summary", metrics)
    await controller.calibrate()
    assert 2 in overlapped
    assert controller.live_rps == 0.4 and controller.validated_rps == 0.8
    assert (
        controller.warm_direct.await_count == 4
    )  # A changed rate needs a fresh warm-up on both cards.
    controller.measure_startup_baseline.assert_awaited_once_with(0.8)
    assert all(
        (tmp_path / f"calibration-{attempt}-{side}.json").exists()
        for attempt in (0, 1)
        for side in ("a", "b")
    )


async def test_startup_warmup_covers_capacity_and_fresh_aa_samples(tmp_path, monkeypatch):
    controller, _ = controller_fixture(tmp_path)
    controller.live_rps = 0.8
    controller.journal.state["gpus"] = {"a": {}, "b": {}}
    for side, engine in controller.engines.items():
        engine.endpoint = side
    warmed = set()

    async def warm(side, name, rate, **kw):
        assert rate == 1.6
        warmed.add(side)

    controller.warm_direct = AsyncMock(side_effect=warm)
    measured = []

    async def replayed(session, endpoint, **kw):
        assert warmed == {"a", "b"}
        assert kw["rps"] == 1.6
        measured.append((endpoint, kw["split"]))
        data = [p[endpoint] for p in pairs(kw["count"], gain=0)]
        for p in data:
            p["request_id"] = kw["split"] + "-" + p["request_id"]
        return list(reversed(data)) if endpoint == "b" else data

    monkeypatch.setattr("canary_vllm.rollout.replay", replayed)
    await controller.parallel_warm(controller.baseline, rps=1.6)
    await controller.calibrate(warmed_rate=1.6)
    assert controller.warm_direct.await_count == 2  # One warm-up per GPU, concurrently.
    assert set(measured) == {
        (s, split) for s in ("a", "b") for split in ("calibration", "startup_aa")
    }
    assert len(controller.startup_pairs) == controller.policy.aa_pairs
    assert all(p["a"]["request_id"] == p["b"]["request_id"] for p in controller.startup_pairs)
    assert all(p["request_id"].startswith("startup_aa-") for p in controller.startup_pairs)
    controller.warm_traffic = AsyncMock()
    controller.baseline_window = AsyncMock()
    assert await controller.check_baseline() is True
    controller.warm_traffic.assert_not_awaited()
    controller.baseline_window.assert_not_awaited()
    assert controller.startup_pairs is None  # Evidence is consumed once.
    assert controller.journal.state["metrics"]["paired"] == controller.policy.aa_pairs


@pytest.mark.parametrize("fault", ["missing", "failed"])
async def test_startup_aa_never_discards_bad_or_unmatched_requests(tmp_path, monkeypatch, fault):
    controller, _ = controller_fixture(tmp_path)
    for side, engine in controller.engines.items():
        engine.endpoint = side

    async def replayed(session, endpoint, **kw):
        data = [p[endpoint] for p in pairs(kw["count"], gain=0)]
        if endpoint == "b":
            if fault == "missing":
                data.pop()
            else:
                data[0]["error"] = "timeout"
        return data

    monkeypatch.setattr("canary_vllm.rollout.replay", replayed)
    with pytest.raises(RolloutStopped, match="Missing matched|Failed request"):
        await controller.measure_startup_baseline(1.6)


async def test_startup_aa_mismatch_still_gets_full_investigation(tmp_path):
    controller, _ = controller_fixture(tmp_path)
    controller.startup_pairs = pairs(16, gain=0.25)
    assert await controller.check_baseline() is True
    phases = [e["phase"] for e in controller.journal.state["history"]]
    assert "aa_warmup" not in phases
    assert "aa_confirmation_warmup" in phases
    assert controller.journal.state["baseline_check"]["status"] == "recovered"


async def test_baseline_starts_and_keeps_traffic_running_while_waiting_for_research(
    tmp_path, monkeypatch
):
    controller, _ = controller_fixture(tmp_path)
    controller.journal.state["gpus"] = {"a": {}, "b": {}}
    controller.engines["a"].endpoint = "a"
    controller.parallel_warm = AsyncMock()
    controller.calibrate = AsyncMock()
    controller.check_baseline = AsyncMock(return_value=True)
    controller.guard = AsyncMock()
    monkeypatch.setattr("canary_vllm.rollout.correctness", AsyncMock(return_value=[{"pass": True}]))
    started = asyncio.Event()

    async def traffic():
        started.set()
        await controller.stop.wait()

    controller.load = traffic
    task = asyncio.create_task(controller.run())
    async with asyncio.timeout(2):
        await started.wait()
        assert controller.journal.state["phase"] == "research"
        assert controller.router.mode == "balanced"
        assert not controller.load_task.done() and not (tmp_path / "candidate.json").exists()
        controller.parallel_warm.assert_awaited_once_with(
            controller.baseline, rps=controller.live_rps * 2
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert controller.load_task.done()


async def test_finished_validation_keeps_request_stream_until_explicit_shutdown(
    tmp_path, monkeypatch
):
    controller, _ = controller_fixture(tmp_path)
    controller.keep_serving = True
    controller.engines["a"].endpoint = "a"
    controller.parallel_warm = AsyncMock()
    controller.calibrate = AsyncMock()
    controller.check_baseline = AsyncMock(return_value=False)  # End an unresolved investigation.
    monkeypatch.setattr("canary_vllm.rollout.correctness", AsyncMock(return_value=[{"pass": True}]))
    started = asyncio.Event()

    async def traffic():
        started.set()
        await controller.stop.wait()

    controller.load = traffic
    await controller.run()
    await started.wait()
    assert controller.journal.state["serving"]
    assert not controller.load_task.done()
    assert (tmp_path / "rollout-complete.json").exists()
    assert not (tmp_path / "production-complete.json").exists()
    await controller.stop_traffic()
    assert controller.load_task.done()
