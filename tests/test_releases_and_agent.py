import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from canary_vllm.artifacts import read_json
from canary_vllm.bundles import freeze_bundle, verified_bundle
from canary_vllm.cli import main_async, parser, standalone_research
from canary_vllm.codex_research import CODEX_MODEL, ResearchLab, codex_command, run_codex_research
from canary_vllm.config import Policy, ServingConfig, make_release
from canary_vllm.engine import allocated_gpus


def test_release_identity_changes_with_configuration():
    provenance = {"runtime": {"vllm": "test"}, "source_commit": "abc"}
    a = make_release(ServingConfig(), provenance)
    b = make_release(ServingConfig(eager=False), provenance)
    assert a["id"] != b["id"]
    assert a == make_release(ServingConfig(), provenance)


def test_bundle_survives_research_workspace_edits(tmp_path):
    work = tmp_path / "work"
    candidate = work / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "launch.sh").write_text("echo first")
    identity, path = freeze_bundle(candidate, work, tmp_path / "run")
    (candidate / "launch.sh").write_text("echo second")
    assert (path / "launch.sh").read_text() == "echo first"
    assert verified_bundle(tmp_path / "run", identity) == path


def test_bundle_rejects_symlinks_and_external_paths(tmp_path):
    work = tmp_path / "work"
    candidate = work / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "launch.sh").write_text("echo run")
    (candidate / "mutable").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="Symlinks"):
        freeze_bundle(candidate, work, tmp_path / "run")
    with pytest.raises(ValueError, match="inside"):
        freeze_bundle(tmp_path, work, tmp_path / "run")


def test_codex_model_exact_and_research_not_a_preset_sweep(tmp_path):
    command = codex_command(tmp_path / "workspace", tmp_path / "scratch")
    assert command[command.index("--model") + 1] == "gpt-6-astra"
    assert CODEX_MODEL == "gpt-6-astra"
    assert "--json" in command
    assert "--dangerously-bypass-approvals-and-sandbox" in command
    assert "--sandbox" not in command
    overridden = codex_command(
        tmp_path / "workspace", tmp_path / "scratch", codex_model="example-provider/gpt-6-astra"
    )
    assert overridden[overridden.index("--model") + 1] == "example-provider/gpt-6-astra"


def test_no_unallocated_gpu_fallback(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(RuntimeError, match="refusing"):
        allocated_gpus(1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert allocated_gpus(1) == ["3"]
    with pytest.raises(RuntimeError):
        allocated_gpus(2)


@pytest.mark.parametrize("runtime", ["lsf", "kubernetes"])
async def test_cpu_research_refuses_a_gpu_allocation(monkeypatch, tmp_path, runtime):
    import sys

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LSB_JOBID", "123")
    with pytest.raises(RuntimeError, match="CPU-only"):
        await run_codex_research(
            tmp_path, None, None, None, None, binary=sys.executable, runtime=runtime
        )


@pytest.mark.parametrize("disable", [False, True])
@pytest.mark.parametrize("codex_model", [None, "example-provider/gpt-6-astra"])
@pytest.mark.parametrize("fail", [False, True])
async def test_research_cli_propagates_settings(tmp_path, monkeypatch, disable, codex_model, fail):
    args = parser().parse_args(
        ["research", "--run-dir", str(tmp_path)]
        + (["--no-auto-publish"] if disable else [])
        + (["--codex-model", codex_model] if codex_model else [])
    )
    expected_model = codex_model or "gpt-6-astra"
    assert args.codex_model == expected_model
    assert args.runtime == "lsf"
    assert args.auto_publish is not disable
    run = AsyncMock(side_effect=ValueError("test failure") if fail else None)
    engine = SimpleNamespace(stop=AsyncMock())
    monkeypatch.setattr("canary_vllm.cli.run_codex_research", run)
    monkeypatch.setattr("canary_vllm.cli.BatchExecutor", Mock(return_value=engine))
    monkeypatch.setattr("canary_vllm.cli.source_revision", lambda: "test-clean")
    monkeypatch.setattr("canary_vllm.cli.runtime", lambda: {})
    monkeypatch.setattr("canary_vllm.cli.validate_model", Mock())
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())
    if fail:
        with pytest.raises(ValueError, match="test failure"):
            await standalone_research(args)
        for filename in ("research.json", "research-complete.json"):
            state = read_json(tmp_path / filename)
            assert state["model"] == expected_model
            assert state["status"] == "failed"
    else:
        await standalone_research(args)
    assert run.await_args.kwargs["codex_model"] == expected_model
    assert run.await_args.kwargs["auto_publish"] is not disable
    assert run.await_args.kwargs["runtime"] == "lsf"
    engine.stop.assert_awaited_once()


@pytest.mark.parametrize("auto_publish", [False, True])
@pytest.mark.parametrize("codex_model", [None, "example-provider/gpt-6-astra"])
@pytest.mark.parametrize("runtime", ["lsf", "kubernetes"])
async def test_research_propagates_settings_and_instructions(
    tmp_path, monkeypatch, auto_publish, codex_model, runtime
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if runtime == "lsf":
        monkeypatch.setenv("LSB_JOBID", "test-job")
    else:
        monkeypatch.delenv("LSB_JOBID", raising=False)
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "cluster.example.invalid")
    monkeypatch.setenv("CANARY_SCRATCH", str(tmp_path / "scratch"))
    engine = SimpleNamespace(gpu="a100-80gb", model_path="unused", stop=AsyncMock())
    lab_factory = Mock(wraps=ResearchLab)
    monkeypatch.setattr("canary_vllm.codex_research.ResearchLab", lab_factory)
    monkeypatch.setattr(ResearchLab, "initialize", AsyncMock())
    monkeypatch.setattr(
        "canary_vllm.codex_research.asyncio.create_subprocess_exec",
        AsyncMock(return_value=SimpleNamespace(wait=AsyncMock(return_value=0))),
    )
    chat = AsyncMock()
    monkeypatch.setattr("canary_vllm.codex_chat.CodexChat.run", chat)
    await run_codex_research(
        tmp_path,
        engine,
        None,
        Policy(),
        {"mode": "live", "source_commit": "test"},
        binary=sys.executable,
        runtime=runtime,
        **({} if auto_publish else {"auto_publish": False}),
        **({"codex_model": codex_model} if codex_model else {}),
    )
    expected_model = codex_model or "gpt-6-astra"
    assert lab_factory.call_args.kwargs["codex_model"] == expected_model
    for filename in ("research.json", "research-complete.json"):
        assert read_json(tmp_path / filename)["model"] == expected_model
    assert lab_factory.call_args.kwargs["auto_publish"] is auto_publish
    prompt = chat.await_args.args[2]
    assert (tmp_path / "research-workspace/RESEARCH_TASK.md").read_text() == prompt
    if auto_publish:
        assert "publishes a Markdown breakthrough note to" in prompt
    else:
        assert "locally in notes-outbox" in prompt
        assert "Automatic publishing is disabled for both trial and document calls" in prompt
        assert "Do not publish notes directly" in prompt
        assert "or run publish-notes" in prompt
        assert "publishes a Markdown breakthrough note to" not in prompt
    assert "explicit human approval before either production GPU loads it" in prompt
    assert "through the selected runtime scheduler" in prompt


def test_coding_serving_disables_multimodal_encoder_budget():
    flags = ServingConfig().flags()
    assert "--language-model-only" in flags
    assert flags[flags.index("--max-num-batched-tokens") + 1] == "512"
    assert flags[flags.index("--tool-call-parser") + 1] == "gemma4"
    assert flags[flags.index("--reasoning-parser") + 1] == "gemma4"


async def test_manual_publish_notes_remains_explicit(tmp_path, monkeypatch):
    publisher = Mock(return_value=[])
    monkeypatch.setattr("canary_vllm.cli.publish_pending", publisher)
    args = parser().parse_args(["publish-notes", "--run-dir", str(tmp_path), "--no-auto-publish"])
    assert await main_async(args) == 0
    publisher.assert_called_once_with(tmp_path)


async def test_worker_refuses_more_than_one_physically_visible_gpu(monkeypatch):
    from canary_vllm.gpu_worker import one_gpu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LSB_JOBID", "123")

    class Probe:
        returncode = 0

        async def communicate(self):
            return b"GPU-one\nGPU-two\n", b""

    async def spawn(*args, **kwargs):
        return Probe()

    monkeypatch.setattr("canary_vllm.gpu_worker.asyncio.create_subprocess_exec", spawn)
    with pytest.raises(RuntimeError, match="exactly one physically visible GPU"):
        await one_gpu()
