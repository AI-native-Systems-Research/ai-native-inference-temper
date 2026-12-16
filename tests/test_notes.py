import ast
import asyncio
import copy
import json
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from canary_vllm.artifacts import read_json
from canary_vllm.codex_research import ResearchLab
from canary_vllm.config import Policy, ServingConfig, make_release
from canary_vllm.note_format import render_note
from canary_vllm.notes import format_queued_note, publish_pending, queue_note


def evidence():
    release = make_release(
        ServingConfig(), {"mode": "live", "source_commit": "test", "runtime": {"vllm": "test"}}
    )
    metrics = {
        "e2e_tps": 10,
        "p95_tpot_ms": 90,
        "p95_e2e_ms": 1000,
        "p95_ttft_ms": 50,
        "output_tps": 50,
        "successful": 48,
        "errors": 0,
    }
    rounds = [
        {
            "baseline": metrics,
            "candidate": {**metrics, "e2e_tps": 12},
            "guards_pass": True,
            "e2e_tps_gain": 0.20,
        }
        for _ in range(2)
    ]
    return dict(
        mode="live",
        run_id="test-only",
        trial=1,
        release=release,
        baseline_release=release,
        direction="Unit test fixture",
        hypothesis="Fixture only; never publish to a real remote",
        gpu={"name": "Test"},
        workload="test",
        rounds=rounds,
        measurement={"warmup_description": "180 seconds before each phase."},
        writeup={
            "slug": "granite-a100-test-configuration",
            "title": "Configuration fixture",
            "what_changed": "Changed the test configuration.",
            "why_it_worked": "Fixture explanation only; no actual measurement.",
            "how_it_works": "The complete launcher is included.",
            "limitations": "Fixture only. Not a real performance claim.",
        },
    )


@pytest.fixture(params=[None, "example-provider/gpt-6-astra"])
def research_lab(tmp_path, auto_publish, request):
    engine = SimpleNamespace(
        gpu="a100-80gb", info={"name": "test"}, prepare=AsyncMock(), stop=AsyncMock()
    )
    return ResearchLab(
        tmp_path,
        engine,
        None,
        Policy(),
        {"mode": "live", "source_commit": "test", "runtime": {"vllm": "test"}},
        **({} if auto_publish else {"auto_publish": False}),
        **({"codex_model": request.param} if request.param else {}),
    )


@pytest.mark.parametrize("auto_publish,cancel", [(False, False), (True, False), (True, True)])
async def test_trial_retains_local_notes_with_optional_publication(
    research_lab, monkeypatch, auto_publish, cancel
):
    lab = research_lab
    publisher = Mock(return_value=[], side_effect=asyncio.CancelledError if cancel else None)
    monkeypatch.setattr("canary_vllm.codex_research.publish_pending", publisher)
    source = lab.workspace / "candidate"
    source.mkdir()
    (source / "launch.sh").write_text("echo candidate")

    async def measure(release, **kwargs):
        is_base = release["id"] == lab.baseline["id"]
        return {
            "metrics": {
                **evidence()["rounds"][0]["baseline"],
                "p95_tpot_ms": 30 if is_base else 20,
                "e2e_tps": 30 if is_base else 45,
                "max_dispatch_lag_ms": 0,
            },
            "correctness": [{"pass": True, "text": "ok"}],
        }

    lab.engine.measure = AsyncMock(side_effect=measure)
    trial = lab.trial(
        {
            "candidate": str(source),
            "direction": "test",
            "hypothesis": "test",
            "writeup": evidence()["writeup"],
        }
    )
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await trial
        assert lab.state["candidate"] is not None
        assert lab.state["trials"][-1]["decision"] == "candidate frozen"
        assert lab.state["trials"][-1]["breakthrough_note"]
        return
    result = await trial
    assert lab.engine.measure.await_count == 4
    assert result["candidate_frozen"]
    assert result["note_status"] == "pending"
    note = lab.root / "notes-outbox" / result["breakthrough_note"]
    assert len(read_json(note)["evidence"]["rounds"]) == 2
    assert read_json(note)["evidence"]["release"]["research_model"] == lab.codex_model
    assert lab.state["candidate"]["release"]["research_model"] == lab.codex_model
    assert "Configuration fixture" in note.with_suffix(".md").read_text()
    assert lab.state["notes"] == []
    if auto_publish:
        publisher.assert_called_once_with(lab.root)
    else:
        publisher.assert_not_called()
        assert not (lab.root / "notes-checkout").exists()


@pytest.mark.parametrize("failure_stage", ["prepare", "baseline", "candidate"])
async def test_unmeasured_candidate_can_retry_after_a_prerequisite_failure(tmp_path, failure_stage):
    engine = SimpleNamespace(gpu="a100-80gb", info={}, prepare=AsyncMock(), stop=AsyncMock())
    lab = ResearchLab(
        tmp_path,
        engine,
        None,
        Policy(),
        {"mode": "live", "source_commit": "test"},
        auto_publish=False,
    )
    source = lab.workspace / "candidate"
    source.mkdir()
    (source / "launch.sh").write_text("echo candidate")
    body = {
        "candidate": str(source),
        "direction": "test",
        "hypothesis": "test",
        "writeup": evidence()["writeup"],
    }

    async def measure(release, **kwargs):
        is_base = release["id"] == lab.baseline["id"]
        if failure_stage == ("baseline" if is_base else "candidate"):
            raise RuntimeError("Warm-up could not run")
        return {
            "metrics": {**evidence()["rounds"][0]["baseline"], "max_dispatch_lag_ms": 0},
            "correctness": [{"pass": True}],
        }

    engine.measure = AsyncMock(side_effect=measure)
    if failure_stage == "prepare":
        engine.prepare.side_effect = RuntimeError("Need at least 16 recorded coding requests")
    with pytest.raises(RuntimeError):
        await lab.trial(body)
    assert not lab.seen_bundles
    engine.stop.assert_awaited_once()
    engine.prepare.side_effect = None
    engine.measure = AsyncMock(
        return_value={
            "metrics": {**evidence()["rounds"][0]["baseline"], "max_dispatch_lag_ms": 0},
            "correctness": [{"pass": True}],
        }
    )
    result = await lab.trial(body)
    assert result["decision"] == "rejected"
    assert len(lab.seen_bundles) == 1
    with pytest.raises(ValueError, match="already measured"):
        await lab.trial(body)
    assert engine.prepare.await_count == 2


@pytest.mark.parametrize("auto_publish", [False, True])
async def test_document_repairs_local_notes_with_optional_publication(
    research_lab, monkeypatch, auto_publish
):
    lab = research_lab
    publisher = Mock(return_value=[])
    monkeypatch.setattr("canary_vllm.codex_research.publish_pending", publisher)
    pending = evidence()
    writeup = pending.pop("writeup")
    note = queue_note(lab.root, pending)
    assert read_json(note)["status"] == "needs_documentation"
    async with TestClient(TestServer(lab.application())) as client:
        response = await client.post(
            "/document",
            headers={"Authorization": f"Bearer {lab.token}"},
            json={"note_id": note.stem, "writeup": writeup},
        )
        assert response.status == 200
        result = await response.json()
    assert result["status"] == "pending"
    assert result["publications"] == []
    assert read_json(note)["evidence"]["writeup"] == writeup
    assert "Configuration fixture" in note.with_suffix(".md").read_text()
    if auto_publish:
        publisher.assert_called_once_with(lab.root)
    else:
        publisher.assert_not_called()
        assert not (lab.root / "notes-checkout").exists()


def test_note_threshold_and_simulation_exclusion(tmp_path):
    e = evidence()
    for mode, gain, guard, count in [
        ("simulated", 0.2, True, 2),
        ("live", 0.0999, True, 2),
        ("live", 0.2, False, 2),
        ("live", 0.2, True, 1),
    ]:
        x = copy.deepcopy(e)
        x["mode"] = mode
        x["rounds"] = x["rounds"][:count]
        x["rounds"][-1].update(e2e_tps_gain=gain, guards_pass=guard)
        assert queue_note(tmp_path, x) is None
    e["rounds"][1]["e2e_tps_gain"] = 0.10
    assert queue_note(tmp_path, e).exists()


def test_publisher_is_idempotent_and_retries_without_force(tmp_path):
    remote = tmp_path / "test-remote.git"
    subprocess.run(
        ["git", "init", "--bare", "--initial-branch=main", str(remote)],
        check=True,
        capture_output=True,
    )
    run = tmp_path / "run"
    run.mkdir()
    note = queue_note(run, evidence())
    first = publish_pending(run, str(remote))
    assert first[0]["status"] == "published"
    commit = read_json(note)["commit"]
    assert publish_pending(run, str(remote)) == []
    assert queue_note(run, evidence()) == note
    assert (
        subprocess.check_output(
            ["git", "--git-dir", str(remote), "rev-parse", "main"], text=True
        ).strip()
        == commit
    )
    markdown = note.with_suffix(".md").read_text()
    assert "20.0%" in markdown and "not server capacity" in markdown


def test_failed_publication_preserves_markdown(tmp_path):
    note = queue_note(tmp_path, evidence())
    result = publish_pending(tmp_path, str(tmp_path / "missing.git"))
    assert result[0]["status"] == "pending"
    assert note.with_suffix(".md").exists()
    assert read_json(note)["status"] == "pending"


def test_no_publishing_target_retains_notes_without_invoking_git(tmp_path, monkeypatch):
    monkeypatch.delenv("CANARY_NOTES_REMOTE", raising=False)
    note = queue_note(tmp_path, evidence())
    git = Mock(side_effect=AssertionError("Git must not run without a publishing target"))
    monkeypatch.setattr("canary_vllm.notes.subprocess.run", git)
    result = publish_pending(tmp_path)
    assert result[0]["status"] == "pending"
    assert "CANARY_NOTES_REMOTE" in result[0]["error"]
    assert note.with_suffix(".md").exists()
    assert not (tmp_path / "notes-checkout").exists()
    git.assert_not_called()


def test_publication_target_is_operator_configured(tmp_path, monkeypatch):
    note = queue_note(tmp_path, evidence())
    remote = str(tmp_path / "operator-repository.git")
    monkeypatch.setenv("CANARY_NOTES_REMOTE", remote)
    git = Mock(side_effect=RuntimeError("Fixture failure"))
    monkeypatch.setattr("canary_vllm.notes.subprocess.run", git)
    assert publish_pending(tmp_path)[0]["status"] == "pending"
    assert git.call_args.args[0] == ["git", "clone", remote, str(tmp_path / "notes-checkout")]
    assert read_json(note)["status"] == "pending"


def test_note_is_portable_and_named_by_topic_across_runs(tmp_path):
    e = evidence()
    path, text = render_note(tmp_path, e)
    assert path == "breakthroughs/granite-a100-test-configuration.md"
    assert e["run_id"] not in text and "Evidence ID" not in text and "frozen" not in text
    blocks = re.findall(r"```(\w+)\n(.*?)\n```", text, re.S)
    for language, source in blocks:
        if language == "python":
            ast.parse(source)
            assert "from ." not in source and "canary_vllm" not in source
        elif language == "bash":
            subprocess.run(["bash", "-n"], input=source, text=True, check=True)
        elif language == "json":
            json.loads(source)
    changed = copy.deepcopy(e)
    changed.update(run_id="another-experiment", trial=15)
    assert render_note(tmp_path, changed) == (path, text)


def test_replay_note_distinguishes_recorded_evidence_from_portable_smoke_driver(tmp_path):
    e = evidence()
    e["measurement"]["trace_id"] = "private-trace-identity"
    _, text = render_note(tmp_path, e)
    assert "same immutable recorded request window" in text
    assert "does not reproduce the recorded-workload speedup" in text
    assert "second used fresh prompts" not in text
    assert "private-trace-identity" not in text


def test_missing_documentation_is_repairable_without_losing_evidence(tmp_path):
    e = evidence()
    writeup = e.pop("writeup")
    note = queue_note(tmp_path, e)
    assert read_json(note)["status"] == "needs_documentation"
    assert (
        publish_pending(tmp_path, str(tmp_path / "unused.git"))[0]["status"]
        == "needs_documentation"
    )
    format_queued_note(tmp_path, note, writeup)
    assert read_json(note)["status"] == "pending"
    assert note.with_suffix(".md").exists()


def test_private_run_references_are_not_published(tmp_path):
    e = evidence()
    e["writeup"]["how_it_works"] = "Read the saved experiment " + e["run_id"]
    note = queue_note(tmp_path, e)
    assert read_json(note)["status"] == "needs_documentation"
    e["writeup"]["slug"] = "../elsewhere"
    note = queue_note(tmp_path, e)
    assert read_json(note)["status"] == "needs_documentation"


def test_incremental_note_embeds_full_bundled_baseline_and_candidate(tmp_path):
    from canary_vllm.bundles import freeze_bundle

    e = evidence()
    for side in ("baseline", "candidate"):
        work = tmp_path / (side + "-work")
        work.mkdir()
        (work / "launch.sh").write_text('python "$CANARY_RELEASE_DIR/serve.py"')
        (work / "serve.py").write_text(f'print("{side} implementation")')
        identity, _ = freeze_bundle(work, work, tmp_path)
        key = "baseline_release" if side == "baseline" else "release"
        e[key] = {**e[key], "bundle_sha256": identity, "config": {"change": side}}
    _, text = render_note(tmp_path, e)
    assert "### `baseline/serve.py`" in text and "baseline implementation" in text
    assert "### `candidate/serve.py`" in text and "candidate implementation" in text
