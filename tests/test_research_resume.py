import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from canary_vllm.artifacts import atomic_json, read_json
from canary_vllm.cli import parser, standalone_research
from canary_vllm.codex_research import ResearchLab, ResearchResumeError
from canary_vllm.config import Policy


def checkpoint(root, **settings):
    engine = SimpleNamespace(gpu="a100-80gb", model_path="/model")
    provenance = {
        "source_commit": "test",
        "mode": "simulated",
        "gpu_kind": engine.gpu,
        "runtime": {"vllm": "test"},
    }
    lab = ResearchLab(root, engine, None, Policy(), provenance, **settings)
    candidate = lab.workspace / "candidate"
    candidate.mkdir()
    (candidate / "launch.sh").write_text("my optimization")
    lab.state.update(
        status="stopped",
        thread_id="saved-thread",
        baseline=lab.baseline,
        round=1,
        resume_identity=lab.resume_identity(),
        candidate={"id": "pending", "release": lab.baseline},
        direction="saved direction",
        current_release={"id": "in-flight"},
        trials=[
            {"index": 0, "direction": "previous finding"},
            {"index": 1, "baseline": "b", "bundle_sha256": "x", "measured": True, "finished": True},
            {"index": 2, "decision": "measuring"},
            {
                "index": 3,
                "baseline": "b",
                "bundle_sha256": "y",
                "measured": True,
                "decision": "promising",
            },
            {
                "index": 4,
                "baseline": "b",
                "bundle_sha256": "z",
                "measured": True,
                "decision": "failed",
            },
            {
                "index": 5,
                "baseline": "b",
                "bundle_sha256": "n",
                "measured": True,
                "decision": "promising",
                "breakthrough_note": "n.json",
            },
        ],
    )
    atomic_json(lab.thread_file, {"thread_id": "saved-thread"})
    lab.save()
    return lab


async def test_resume_preserves_candidate_and_history(tmp_path):
    old = checkpoint(tmp_path)
    lab = ResearchLab(tmp_path, old.engine, None, old.policy, old.provenance)
    lab.restore()
    lab.measure = AsyncMock(
        return_value={
            "metrics": {"errors": 0, "p95_tpot_ms": 10},
            "correctness": [{"pass": True}],
        }
    )
    await lab.initialize(resume=True)
    assert (lab.workspace / "candidate" / "launch.sh").read_text() == "my optimization"
    assert lab.state["trials"][0]["direction"] == "previous finding"
    assert lab.state["candidate"] == {"id": "pending", "release": lab.baseline}
    assert lab.state["thread_id"] == "saved-thread"
    lab.measure.assert_awaited_once()
    assert lab.state["trials"][2]["decision"] == "interrupted"
    assert lab.state["trials"][3]["decision"] == "interrupted"
    assert "current_release" not in lab.state
    assert lab.state["trials"][5]["decision"] == "promising"
    assert lab.seen_bundles == {("b", "x"), ("b", "z"), ("b", "n")}
    assert [t["index"] for t in lab.state["trials"]] == [0, 1, 2, 3, 4, 5, 6]
    assert lab.state["direction"] == "saved direction"


@pytest.mark.parametrize(
    "change",
    ["model", "thread", "workspace", "running", "baseline", "gpu", "scheduler", "loop", "backend"],
)
def test_incompatible_resume_does_not_modify_checkpoint(tmp_path, change):
    lab = checkpoint(tmp_path)
    if change == "model":
        lab.codex_model = "different-model"
    elif change == "backend":
        lab.backend = "claude-code"
        lab.claude_model = lab.codex_model
    elif change == "thread":
        atomic_json(tmp_path / "codex-thread.json", {"thread_id": "other"})
    elif change == "scheduler":
        lab.scheduler = "kubernetes"
    elif change == "gpu":
        atomic_json(tmp_path / "gpu-job.json", {"status": "submitting"})
    elif change == "workspace":
        (lab.workspace / "candidate" / "launch.sh").unlink()
        (lab.workspace / "candidate").rmdir()
    else:
        state = read_json(tmp_path / "research.json")
        if change == "loop":
            state["continuous"] = True
        elif change == "running":
            state["status"] = "researching"
        else:
            state["baseline"]["id"] = "invalid"
        atomic_json(tmp_path / "research.json", state)
    before = (tmp_path / "research.json").read_bytes()
    with pytest.raises(ResearchResumeError):
        lab.restore()
    assert (tmp_path / "research.json").read_bytes() == before


def fake_research_host(monkeypatch, error):
    engine = SimpleNamespace(stop=AsyncMock())
    monkeypatch.setattr("canary_vllm.cli.BatchExecutor", Mock(return_value=engine))
    monkeypatch.setattr("canary_vllm.cli.source_revision", lambda: "test-clean")
    monkeypatch.setattr("canary_vllm.cli.runtime", lambda: {})
    monkeypatch.setattr("canary_vllm.cli.validate_model", Mock())
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())
    monkeypatch.setattr("canary_vllm.cli.run_codex_research", AsyncMock(side_effect=error))
    return engine


async def test_operator_cancellation_records_stopped_and_releases_engine(tmp_path, monkeypatch):
    args = parser().parse_args(["research", "--run-dir", str(tmp_path)])
    engine = fake_research_host(monkeypatch, asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await standalone_research(args)
    assert read_json(tmp_path / "research.json")["status"] == "stopped"
    assert read_json(tmp_path / "research-complete.json")["status"] == "stopped"
    engine.stop.assert_awaited_once()


@pytest.mark.parametrize(
    "saved_state,thread", [(None, False), (None, True), ({"status": "stopped"}, False)]
)
async def test_resume_requires_state_and_thread(tmp_path, saved_state, thread):
    if saved_state is not None:
        atomic_json(tmp_path / "research.json", saved_state)
    if thread:
        atomic_json(tmp_path / "codex-thread.json", {"thread_id": "t"})
    args = parser().parse_args(["research", "--run-dir", str(tmp_path), "--resume"])
    with pytest.raises(RuntimeError, match="No saved research"):
        await standalone_research(args)
    assert read_json(tmp_path / "research.json", None) == saved_state


async def test_resume_rejects_loop(tmp_path):
    args = parser().parse_args(["research", "--run-dir", str(tmp_path), "--resume", "--loop"])
    with pytest.raises(RuntimeError, match="--loop"):
        await standalone_research(args)


@pytest.mark.parametrize(
    "artifact",
    ["research.json", "codex-thread.json", "research-workspace", "research-complete.json"],
)
async def test_fresh_run_preserves_existing_research(tmp_path, artifact):
    saved = tmp_path / artifact
    if artifact == "research-workspace":
        saved.mkdir()
        saved /= "launch.sh"
    saved.write_text("saved research")
    args = parser().parse_args(["research", "--run-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="already exists"):
        await standalone_research(args)
    assert saved.read_text() == "saved research"


async def test_resume_failing_before_lab_keeps_checkpoint(tmp_path, monkeypatch):
    checkpoint(tmp_path)
    before = (tmp_path / "research.json").read_bytes()
    fake_research_host(monkeypatch, RuntimeError("Codex CLI is not installed"))
    args = parser().parse_args(["research", "--run-dir", str(tmp_path), "--resume"])
    with pytest.raises(RuntimeError, match="Codex"):
        await standalone_research(args)
    assert (tmp_path / "research.json").read_bytes() == before


async def test_resume_failing_after_lab_saved_records_error(tmp_path, monkeypatch):
    checkpoint(tmp_path)

    async def fail_after_save(root, *args, **kwargs):
        atomic_json(
            root / "research.json", {**read_json(root / "research.json"), "status": "failed"}
        )
        raise RuntimeError("baseline GPU job failed")

    fake_research_host(monkeypatch, None)
    monkeypatch.setattr("canary_vllm.cli.run_codex_research", fail_after_save)
    args = parser().parse_args(["research", "--run-dir", str(tmp_path), "--resume"])
    with pytest.raises(RuntimeError):
        await standalone_research(args)
    assert "baseline GPU job failed" in read_json(tmp_path / "research.json")["error"]


def test_resume_adopts_thread_written_before_state(tmp_path):
    lab = checkpoint(tmp_path)
    state = read_json(tmp_path / "research.json")
    del state["thread_id"]
    atomic_json(tmp_path / "research.json", state)
    lab.restore()
    assert lab.state["thread_id"] == "saved-thread"


def test_resume_uses_the_claude_session_and_configured_home(tmp_path):
    lab = checkpoint(
        tmp_path,
        backend="claude-code",
        claude_model="provider-model",
        claude_home=tmp_path / "home",
    )
    lab.restore()
    assert lab.state["backend"] == "claude-code"
    assert lab.state["thread_id"] == "saved-thread"
    lab.claude_home = tmp_path / "other"
    with pytest.raises(ResearchResumeError, match="configuration differs"):
        lab.restore()


async def test_claude_cli_prefers_explicit_home_and_reports_selected_model(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "inherited"))
    fake_research_host(monkeypatch, RuntimeError("simulated failure"))
    args = parser().parse_args(
        [
            "research",
            "--run-dir",
            str(tmp_path),
            "--research-backend",
            "claude-code",
            "--claude-model",
            "provider-model",
            "--claude-home",
            str(tmp_path / "explicit"),
        ]
    )
    from canary_vllm.cli import run_codex_research

    with pytest.raises(RuntimeError, match="simulated failure"):
        await standalone_research(args)
    assert run_codex_research.await_args.kwargs["claude_home"] == tmp_path / "explicit"
    assert read_json(tmp_path / "research-complete.json")["model"] == "provider-model"


async def test_resume_flag_rejected_outside_research(tmp_path):
    from canary_vllm.cli import main_async

    with pytest.raises(SystemExit):
        await main_async(
            parser().parse_args(["production", "--resume", "--run-dir", str(tmp_path)])
        )
