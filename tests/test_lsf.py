import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_claude_options_are_confined_to_the_lsf_research_role(tmp_path):
    import runpy

    render = runpy.run_path(str(Path(__file__).resolve().parents[1] / "lsf/submit.py"))["render"]
    for role in ("research", "production", "workload"):
        script = render(
            tmp_path,
            tmp_path / "run",
            tmp_path / "env",
            "commit",
            role,
            "a100-80gb",
            "/codex",
            "/model",
            codex_home="/codex-home",
            research_backend="claude-code",
            claude_binary="/tools/claude",
            claude_model="provider/model",
            claude_home=tmp_path / "private home",
            env_setup=tmp_path / "private setup.sh" if role == "research" else None,
        )
        assert ("--research-backend claude-code" in script) == (role == "research")
        assert ("--claude-model provider/model" in script) == (role == "research")
        assert ("private home" in script) == (role == "research")
        assert "/codex-home" not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_claude_preflight_resolves_relative_binary_from_research_repo(tmp_path, monkeypatch):
    import runpy

    launcher = Path(__file__).resolve().parents[1] / "lsf/submit.py"
    main = runpy.run_path(str(launcher))["main"]
    repo = tmp_path / "research-repo"
    dashboard = repo / "web/dist/index.html"
    dashboard.parent.mkdir(parents=True)
    dashboard.touch()
    relative_binary = "tools/claude"
    provider_binary = repo / relative_binary
    provider_binary.parent.mkdir()
    provider_binary.touch()
    manifest = tmp_path / "manifest"
    manifest.mkdir()
    (manifest / "tasks.json").write_text('{"runtime_host":"cpu.example"}')
    setup = tmp_path / "setup.sh"
    setup.touch()
    opencode = tmp_path / "opencode"
    opencode.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(launcher),
            "--repo",
            str(repo),
            "--runs",
            str(tmp_path / "runs"),
            "--env",
            str(tmp_path / "venv"),
            "--model-path",
            "/model",
            "--benchmark-manifest",
            str(manifest),
            "--opencode-binary",
            str(opencode),
            "--research-backend",
            "claude-code",
            "--claude-model",
            "test-model",
            "--claude-binary",
            relative_binary,
            "--research-env-setup",
            str(setup),
        ],
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=4 * 1024**3))
    monkeypatch.setattr(
        subprocess, "check_output", lambda cmd, **kwargs: "a" * 40 if cmd[1] == "rev-parse" else ""
    )
    probed = []

    def run(command, *, cwd=None, **kwargs):
        if "canary_vllm.claude_preflight" in command:
            binary = command[command.index("--binary") + 1]
            probed.append((Path(cwd or Path.cwd()) / binary).resolve())

    monkeypatch.setattr(subprocess, "run", run)
    assert main() == 0
    assert probed == [provider_binary.resolve()]
    research_script = next((tmp_path / "runs").glob("*/research.lsf")).read_text()
    assert f"cd {repo}" in research_script
    assert f"--claude-binary {relative_binary}" in research_script


@pytest.mark.parametrize("host", ["cpu-001", "worker.team.example", "x"])
def test_operator_workload_host_does_not_require_a_site_prefix(host):
    import runpy

    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "lsf/submit.py"))
    assert module["valid_workload_host"](host)


@pytest.mark.parametrize("host", ["", "-R", "worker\n#BSUB -gpu bad", "worker host", None])
def test_workload_host_rejects_directive_injection(host):
    import runpy

    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "lsf/submit.py"))
    assert not module["valid_workload_host"](host)


@pytest.mark.parametrize("codex_model", [None, "example-provider/gpt-6-astra"])
def test_lsf_job_scripts_request_only_allocated_resources(tmp_path, codex_model):
    path = Path(__file__).resolve().parents[1] / "lsf/submit.py"
    spec = importlib.util.spec_from_file_location("lsf_submit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for role in ("production", "research"):
        text = module.render(
            tmp_path,
            tmp_path / "run",
            Path("/shared/env"),
            "a" * 40,
            role,
            "80GB",
            "/shared/bin/codex",
            "/shared/model",
            Path("/private/codex home"),
            **({"codex_model": codex_model} if codex_model else {}),
        )
        if role == "production":
            assert "num=2/host:mode=exclusive_process:gmodel=NVIDIAA100_SXM4_80GB" in text
            assert "--codex-model" not in text
        else:
            assert f"--codex-model {codex_model or 'gpt-6-astra'}" in text
            assert "#BSUB -gpu" not in text
            assert "--gpu-kind a100-80gb" in text
        assert "#BSUB -q" not in text and "rusage[ngpus" not in text
        assert "CUDA_VISIBLE_DEVICES=" not in text
        assert f"#BSUB -M {96 if role == 'production' else 16}GB" in text
        assert ("export CODEX_HOME='/private/codex home'" in text) == (role == "research")
        assert 'export XDG_CACHE_HOME="$CANARY_SCRATCH/cache"' in text
        script = tmp_path / f"{role}.sh"
        script.write_text(text)
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_h100_matches_across_serving_and_research_scripts(tmp_path):
    from canary_vllm.gpu_jobs import worker_script

    path = Path(__file__).resolve().parents[1] / "lsf/submit.py"
    spec = importlib.util.spec_from_file_location("lsf_submit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prod = module.render(
        tmp_path,
        tmp_path / "run",
        Path("/env"),
        "abc",
        "production",
        "h100-80gb",
        "codex",
        "/model",
    )
    cpu = module.render(
        tmp_path, tmp_path / "run", Path("/env"), "abc", "research", "h100-80gb", "codex", "/model"
    )
    gpu = worker_script(tmp_path, tmp_path / "job", "h100-80gb", 30)
    assert "num=2/host:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3" in prod
    assert "num=1/host:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3" in gpu
    assert "--gpu-kind h100-80gb" in cpu and "#BSUB -gpu" not in cpu


def test_role_scripts_preserve_trusted_setup_and_workload_reservation(tmp_path):
    import runpy

    render = runpy.run_path(str(Path(__file__).resolve().parents[1] / "lsf/submit.py"))["render"]
    for role in ("production", "research", "workload"):
        script = render(
            tmp_path,
            tmp_path / "run",
            Path("/env"),
            "commit",
            role,
            "a100-80gb",
            "codex",
            "/model",
            reservation="team-capacity",
            env_setup=Path("/private/setup file.sh") if role != "production" else None,
            workload_reservation="team-capacity",
        )
        assert ("#BSUB -U team-capacity" in script) == (role != "research")
        assert ("#BSUB -gpu" in script) == (role == "production")
        if role != "production":
            assert "source '/private/setup file.sh'" in script
            assert 'wait "$role_pid"' in script
            assert "exec /env/bin/python -m" not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_lsf_no_auto_publish_applies_only_to_research(tmp_path):
    path = Path(__file__).resolve().parents[1] / "lsf/submit.py"
    spec = importlib.util.spec_from_file_location("lsf_submit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for role in ("production", "research", "workload"):
        default = module.render(
            tmp_path,
            tmp_path / "run",
            Path("/env"),
            "abc",
            role,
            "a100-80gb",
            "codex",
            "/model",
            benchmark_manifest=Path("/manifest"),
            opencode_binary=Path("/opencode"),
        )
        local_only = module.render(
            tmp_path,
            tmp_path / "run",
            Path("/env"),
            "abc",
            role,
            "a100-80gb",
            "codex",
            "/model",
            benchmark_manifest=Path("/manifest"),
            opencode_binary=Path("/opencode"),
            auto_publish=False,
        )
        assert "--no-auto-publish" not in default
        assert ("--no-auto-publish" in local_only) == (role == "research")
