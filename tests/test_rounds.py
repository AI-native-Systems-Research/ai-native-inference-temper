import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from canary_vllm.artifacts import Journal, atomic_json, read_json
from canary_vllm.bundles import freeze_bundle, verified_bundle
from canary_vllm.codex_research import ResearchLab
from canary_vllm.config import Policy, ServingConfig, make_release
from canary_vllm.gateway import Router
from canary_vllm.rollout import Controller
from canary_vllm.rounds import candidate_path, seed_from_run


def provenance():
    return {
        "source_commit": "test-source",
        "mode": "simulated",
        "gpu_kind": "a100-80gb",
        "runtime": {"vllm": "test"},
    }


async def test_promotion_preserves_engines_traffic_and_archives_round(tmp_path):
    p = provenance()
    baseline = make_release(ServingConfig(), p)
    winner = make_release(ServingConfig(eager=False), p)
    journal = Journal(tmp_path, "loop", "simulated")
    engines = {
        s: SimpleNamespace(release=winner, healthy=AsyncMock(return_value=True), start=AsyncMock())
        for s in ("a", "b")
    }
    router = SimpleNamespace(mode="balanced", exposure=100)
    c = Controller(engines, router, journal, None, Policy(), baseline, continuous=True)
    c.candidate = {"release": winner}
    c.promoted_correctness = [{"pass": True}]
    c.load_task = asyncio.create_task(asyncio.Event().wait())
    traffic = c.load_task
    journal.state.update(
        phase="complete", candidate=c.candidate, counts={"requests": 100, "failures": 0}
    )
    try:
        await c.advance_round()
        assert c.baseline == winner and c.round_id == 2 and c.candidate is None
        assert c.load_task is traffic and not traffic.done()
        assert all(e.start.await_count == 0 for e in engines.values())
        assert journal.state["counts"]["requests"] == 100
        assert read_json(tmp_path / "rounds/0001/report.json")["phase"] == "complete"
        assert read_json(tmp_path / "optimization.json")["baseline"] == winner
        assert candidate_path(tmp_path) == tmp_path / "rounds/0002/candidate.json"
    finally:
        traffic.cancel()
        await asyncio.gather(traffic, return_exceptions=True)


def test_old_round_requests_cannot_satisfy_new_round_gate(tmp_path):
    journal = Journal(tmp_path, "loop")
    router = Router({}, None, journal, Policy())
    router.pairs.extend(
        [
            {"phase": "shadow", "round": 1},
            {"phase": "shadow", "round": 2},
            {"phase": "canary_1", "round": 2},
        ]
    )
    journal.state["round"] = 2
    assert router.phase_pairs("shadow") == [{"phase": "shadow", "round": 2}]


def test_rejects_old_baseline_even_with_identical_config(tmp_path):
    p = provenance()
    base = make_release(ServingConfig(), p)
    c = Controller({}, None, Journal(tmp_path, "loop"), None, Policy(), base, continuous=True)
    stale = {**base, "id": "different-bundle-same-config"}
    candidate = {
        "run_id": tmp_path.name,
        "mode": "live",
        "round": 1,
        "baseline": stale,
        "release": base,
    }
    with pytest.raises(RuntimeError, match="provenance"):
        c.accept_candidate(candidate)
    candidate.update(baseline=base, round=0)
    with pytest.raises(RuntimeError, match="another optimization round"):
        c.accept_candidate(candidate)


async def test_inflight_research_is_not_published_to_new_round(tmp_path, monkeypatch):
    from test_notes import evidence

    p = {**provenance(), "mode": "live"}
    base = make_release(ServingConfig(), p)
    next_base = make_release(ServingConfig(eager=False), p)
    atomic_json(tmp_path / "optimization.json", {"continuous": True, "round": 1, "baseline": base})
    engine = SimpleNamespace(
        gpu="a100-80gb", info={"name": "test"}, prepare=AsyncMock(), stop=AsyncMock()
    )
    lab = ResearchLab(tmp_path, engine, None, Policy(), p)
    lab.baseline_checks = [{"pass": True}]
    source = lab.workspace / "candidate"
    source.mkdir()
    (source / "launch.sh").write_text("echo candidate")
    calls = 0

    async def measure(release, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            atomic_json(
                tmp_path / "optimization.json",
                {"continuous": True, "round": 2, "baseline": next_base},
            )
        is_base = release["id"] == base["id"]
        metrics = {
            "errors": 0,
            "p95_tpot_ms": 30 if is_base else 20,
            "e2e_tps": 30 if is_base else 45,
            "p95_ttft_ms": 100,
            "p95_e2e_ms": 1000,
            "max_dispatch_lag_ms": 0,
        }
        return {"metrics": metrics, "correctness": [{"pass": True}]}

    engine.measure = measure
    monkeypatch.setattr("canary_vllm.codex_research.queue_note", lambda *a: None)
    result = await lab.trial(
        {
            "candidate": str(source),
            "direction": "test",
            "hypothesis": "test",
            "summary": {},
            "writeup": evidence()["writeup"],
        }
    )
    assert result["needs_revalidation"] and not result["candidate_frozen"]
    assert not candidate_path(tmp_path, 1).exists() and not candidate_path(tmp_path, 2).exists()
    assert lab.round_id == 2 and lab.baseline == next_base
    assert lab.baseline_checks is None
    assert read_json(lab.workspace / "baseline-context.json")["baseline"] == next_base


def test_seed_copies_verified_deployed_bundle_and_rebinds_controller_provenance(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "launch.sh").write_text("echo optimized")
    identity, _ = freeze_bundle(workspace, workspace, source)
    old = make_release(ServingConfig(eager=False), provenance())
    old.update(bundle_sha256=identity, launch_kind="bundle")
    atomic_json(
        source / "report.json",
        {
            "phase": "complete",
            "candidate": {"release": old},
            "gpus": {s: {"release": old} for s in ("a", "b")},
        },
    )
    target = tmp_path / "new"
    target.mkdir()
    new = seed_from_run(source, target, {**provenance(), "source_commit": "new-source"})
    assert new["parent_release"] == old["id"] and new["source_commit"] == "new-source"
    assert verified_bundle(target, identity).joinpath("launch.sh").read_text() == "echo optimized"
    assert new["id"] != old["id"]


async def test_next_round_capacity_adds_only_missing_load(tmp_path, monkeypatch):
    from test_baseline import controller_fixture
    from test_metrics import pairs

    c, _ = controller_fixture(tmp_path)
    c.live_rps = 0.8
    for side, engine in c.engines.items():
        engine.endpoint = side
    c.warm_direct = AsyncMock()
    c.measure_startup_baseline = AsyncMock(return_value=[])
    rates = []

    async def measured(session, endpoint, **kw):
        rates.append(kw["rps"])
        return [p[endpoint] for p in pairs(kw["count"], gain=0)]

    monkeypatch.setattr("canary_vllm.rollout.replay", measured)
    await c.calibrate(background=True)
    assert rates == [0.8, 0.8]
    assert c.validated_rps == 1.6
    assert all(call.args[2] == 0.8 for call in c.warm_direct.await_args_list)
    c.measure_startup_baseline.assert_awaited_once_with(1.6, background_rps=0.8)


async def test_bundled_starting_baseline_becomes_editable_candidate(tmp_path):
    import stat

    from canary_vllm.config import digest

    p = {**provenance(), "mode": "live"}
    source = tmp_path / "source"
    source.mkdir()
    (source / "launch.sh").write_text("echo baseline")
    identity, _ = freeze_bundle(source, source, tmp_path)
    body = make_release(ServingConfig(), p)
    body.pop("id")
    body.update(launch_kind="bundle", bundle_sha256=identity)
    release = {"id": digest(body), **body}
    atomic_json(tmp_path / "initial-baseline.json", release)
    record = {"metrics": {"errors": 0, "p95_tpot_ms": 10}, "correctness": [{"pass": True}]}
    engine = SimpleNamespace(gpu="a100-80gb", measure=AsyncMock(return_value=record))
    lab = ResearchLab(tmp_path, engine, None, Policy(), p)
    await lab.initialize()
    candidate = lab.workspace / "candidate"
    assert stat.S_IMODE(candidate.stat().st_mode) & stat.S_IWUSR
    assert stat.S_IMODE((candidate / "launch.sh").stat().st_mode) & stat.S_IWUSR
    assert not stat.S_IMODE(verified_bundle(tmp_path, identity).stat().st_mode) & stat.S_IWUSR
