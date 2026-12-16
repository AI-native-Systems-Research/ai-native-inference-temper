#!/usr/bin/env python3
"""Run on a LSF login node. Generates auditable LSF scripts before submission."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from canary_vllm.claude_chat import add_research_backend_options
from canary_vllm.config import CODEX_MODEL, MODEL_PATH, Policy
from canary_vllm.gpu_jobs import reservation_directive, submission_environment
from canary_vllm.hardware import GPU_KINDS, gpu_kind, gpu_request


def valid_workload_host(host):
    """Accept operator-provided DNS hostnames without allowing LSF directive injection."""
    return (
        isinstance(host, str)
        and len(host) <= 253
        and bool(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", host))
    )


def render(
    repo,
    run,
    env,
    commit,
    role,
    research_gpu,
    codex_binary,
    model_path,
    codex_home=None,
    policy=None,
    reservation=None,
    continuous=True,
    benchmark_manifest=None,
    opencode_binary=None,
    workload_host=None,
    codex_model=CODEX_MODEL,
    env_setup=None,
    workload_reservation=None,
    auto_publish=True,
    notes_remote=None,
    research_backend="codex",
    claude_binary="claude",
    claude_model=None,
    claude_home=None,
):
    kind = gpu_kind(research_gpu)
    reservation_line = reservation_directive(reservation)
    gpu_directive = f'#BSUB -gpu "{gpu_request(kind, 2)}"' if role == "production" else ""
    python = env / "bin/python"
    args = [
        str(python),
        "-m",
        "canary_vllm.cli",
        role,
        "--run-dir",
        str(run),
        "--model-path",
        model_path,
        "--gpu-kind",
        kind,
    ]
    if role == "workload":
        args = [
            str(python),
            "-m",
            "canary_vllm.coding_workload",
            "run",
            "--run-dir",
            str(run),
            "--manifest",
            str(benchmark_manifest),
            "--opencode-binary",
            str(opencode_binary),
        ]
    if policy and role != "workload":
        args += ["--policy", str(policy)]
    if continuous and role != "workload":
        args += ["--loop"]
    if role == "production":
        args += ["--host", "", "--port", "8765", "--keep-serving"]
    elif role == "research":
        if research_backend == "claude-code":
            args += [
                "--research-backend",
                "claude-code",
                "--claude-binary",
                claude_binary,
                "--claude-model",
                claude_model,
            ]
            if claude_home:
                args += ["--claude-home", str(claude_home)]
        else:
            args += ["--codex-binary", codex_binary, "--codex-model", codex_model]
        if reservation:
            args += ["--reservation", reservation]
        if notes_remote:
            args += ["--notes-remote", notes_remote]
        if not auto_publish:
            args += ["--no-auto-publish"]
    codex_home = codex_home if role == "research" and research_backend == "codex" else None
    auth_home = f"export CODEX_HOME={shlex.quote(str(codex_home))}\n" if codex_home else ""
    setup = f"source {shlex.quote(str(env_setup))}\n" if env_setup else ""
    launch = "exec " + shlex.join(args)
    if env_setup:
        # Keep the operator setup's EXIT trap (e.g. private Podman cleanup).
        launch = (
            shlex.join(args) + " &\nrole_pid=$!\n"
            "trap 'kill -TERM \"$role_pid\" 2>/dev/null || true' TERM INT USR2\n"
            'role_status=0\nwait "$role_pid" || role_status=$?\n'
            'if kill -0 "$role_pid" 2>/dev/null; then wait "$role_pid" || true; fi\n'
            'exit "$role_status"'
        )
    return f"""#!/usr/bin/env bash
#BSUB -J canary-{role}-{run.name}
#BSUB -n {16 if role == "production" else 8 if role == "workload" else 4}
#BSUB -W {"4:00" if role == "production" or continuous else "3:00"}
#BSUB -M {96 if role == "production" else 32 if role == "workload" else 16}GB
#BSUB -hl
#BSUB -R "span[hosts=1]"
{("#BSUB -m " + workload_host) if role == "workload" and workload_host else ""}
{gpu_directive}
{reservation_line if role == "production" else reservation_directive(workload_reservation) if role == "workload" else ""}
#BSUB -oo {shlex.quote(str(run / (role + ".%J.out")))}
#BSUB -eo {shlex.quote(str(run / (role + ".%J.err")))}
set -euo pipefail
umask 077
cd {shlex.quote(str(repo))}
export PATH={shlex.quote(str(env / "bin"))}:"$PATH"
export PYTHONPATH={shlex.quote(str(repo / "src"))}
export CANARY_SOURCE_COMMIT={shlex.quote(commit)}
export CANARY_SCRATCH="${{TMPDIR:-/tmp}}/canary-${{LSB_JOBID}}"
mkdir -p "$CANARY_SCRATCH"
export TMPDIR="$CANARY_SCRATCH"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$CANARY_SCRATCH/cache"
export PIP_CACHE_DIR="$CANARY_SCRATCH/pip"
export UV_CACHE_DIR="$CANARY_SCRATCH/uv"
export FLASHINFER_WORKSPACE_BASE="$CANARY_SCRATCH/flashinfer"
{auth_home}export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
echo "Job $LSB_JOBID on $(hostname); role={role}; allocated GPUs=${{CUDA_VISIBLE_DEVICES:-UNSET}}"
{setup}{launch}
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--notes-remote", default=os.environ.get("CANARY_NOTES_REMOTE"))
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument(
        "--runs",
        type=Path,
        required=True,
        help="Private run directory on your team's shared storage",
    )
    p.add_argument(
        "--env", type=Path, required=True, help="Prepared Python/vLLM runtime on shared storage"
    )
    p.add_argument(
        "--gpu-kind",
        choices=list(GPU_KINDS),
        default=None,
        help="Same hardware class for A, B, and every research GPU job",
    )
    p.add_argument(
        "--reservation",
        help="Existing LSF reservation available to your account; applies to A/B and research GPU jobs",
    )
    p.add_argument(
        "--research-gpu",
        choices=["40GB", "80GB"],
        default=None,
        help="Legacy alias; now applies to ALL GPUs in the run",
    )
    p.add_argument(
        "--research-env-setup",
        type=Path,
        help="Trusted private operator setup script to source in research only",
    )
    p.add_argument(
        "--workload-env-setup",
        type=Path,
        help="Trusted operator container/runtime setup script to source in workload only",
    )
    p.add_argument(
        "--workload-reservation",
        help="Optional reservation for the pinned CPU workload host (no GPUs)",
    )
    p.add_argument("--warmup-seconds", type=int, choices=[180, 240, 300], default=180)
    p.add_argument(
        "--live-rps",
        type=float,
        default=0.8,
        help="Offered live requests per second; capacity checks use twice this rate",
    )
    p.add_argument("--codex-binary", default="codex")
    p.add_argument("--codex-model", default=CODEX_MODEL, help="Model for the Codex researcher")
    add_research_backend_options(p)
    p.add_argument(
        "--codex-home",
        type=Path,
        default=os.environ.get("CODEX_HOME"),
        help="Existing private Codex authentication/config directory; credentials are never copied into run artifacts",
    )
    p.add_argument("--model-path", default=MODEL_PATH)
    p.add_argument(
        "--benchmark-manifest",
        type=Path,
        required=True,
        help="Prepared pinned SWE-bench tasks and verified container runtime",
    )
    p.add_argument(
        "--opencode-binary",
        type=Path,
        required=True,
        help="Pinned Linux OpenCode executable on shared storage",
    )
    p.add_argument(
        "--submit",
        action="store_true",
        help="Submit baseline serving on A/B and a CPU researcher with bounded matching GPU experiments",
    )
    p.add_argument(
        "--no-auto-publish",
        dest="auto_publish",
        action="store_false",
        help="Keep research notes local; publish later with publish-notes",
    )
    p.add_argument(
        "--single-round", action="store_true", help="Disable the continuous optimization loop"
    )
    p.add_argument(
        "--baseline-from",
        type=Path,
        help="Seed from the verified deployed winner of a completed run",
    )
    args = p.parse_args()
    claude = args.research_backend == "claude-code"
    if claude and not (args.claude_model and args.research_env_setup):
        p.error("Claude Code requires --claude-model and a private --research-env-setup")
    if claude and args.claude_home:
        args.claude_home = args.claude_home.expanduser().resolve()
    Policy(live_rps=args.live_rps).validate_live()
    for name in ("research_env_setup", "workload_env_setup"):
        path = getattr(args, name)
        if path is not None:
            path = path.expanduser().resolve()
            if not path.is_file():
                p.error(f"Missing trusted setup script: {path}")
            setattr(args, name, path)
    reservation_directive(args.workload_reservation)
    if not args.model_path:
        p.error("Set --model-path or CANARY_MODEL_PATH to the pinned Gemma snapshot")
    args.runs = args.runs.expanduser().resolve()
    args.env = args.env.expanduser().resolve()
    args.model_path = str(Path(args.model_path).expanduser().resolve())
    reservation_directive(args.reservation)
    kind = gpu_kind(args.gpu_kind or args.research_gpu or "a100-80gb")
    if args.gpu_kind and args.research_gpu and kind != gpu_kind(args.research_gpu):
        p.error("Conflicting GPU kinds; all three roles must match")
    if kind == "a100-40gb":
        p.error("Gemma 4 26B BF16 requires matching 80GB GPUs for this profile")
    tasks = json.loads((args.benchmark_manifest / "tasks.json").read_text())
    workload_host = tasks.get("runtime_host", "")
    if not valid_workload_host(workload_host):
        p.error("Prepare the benchmark on an accessible LSF CPU host with a valid runtime hostname")
    if not args.opencode_binary.is_file():
        p.error("Pinned OpenCode executable is missing")
    repo = args.repo.resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    if dirty:
        p.error("Commit tracked source changes before submission")
    if not (repo / "web/dist/index.html").exists():
        p.error("Build the dashboard locally and transfer web/dist first")
    args.runs.mkdir(parents=True, exist_ok=True, mode=0o700)
    if shutil.disk_usage(args.runs).free < 3 * 1024**3:
        p.error(
            "Less than 3GiB free for logs and frozen source bundles; choose shared storage with space"
        )
    run = args.runs / (time.strftime("canary-%Y%m%d-%H%M%S-") + commit[:8])
    run.mkdir(mode=0o700)
    env = {**os.environ, "PYTHONPATH": str(repo / "src")}
    subprocess.run(
        [
            str(args.env / "bin/python"),
            "-m",
            "canary_vllm.cli",
            "preflight",
            "--run-dir",
            str(run),
            "--model-path",
            args.model_path,
            "--gpu-kind",
            kind,
        ],
        env=env,
        cwd=repo,
        check=True,
    )
    binary = args.codex_binary if claude else shutil.which(args.codex_binary)
    if not claude and not binary:
        p.error(
            "Codex is not installed/in PATH on LSF. Install the official CLI in your shared Python environment and authenticate first."
        )
    auth_env = submission_environment() if claude else dict(os.environ)
    if not claude and args.codex_home:
        args.codex_home = args.codex_home.resolve()
        auth_env["CODEX_HOME"] = str(args.codex_home)
    auth_command = [binary, "login", "status"]
    if claude:
        auth_env.update(
            PYTHONPATH=str(repo / "src"), PATH=f"{args.env / 'bin'}:{os.environ.get('PATH', '')}"
        )
        auth_command = [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; shift; exec "$@"',
            "canary-auth",
            str(args.research_env_setup),
            str(args.env / "bin/python"),
            "-m",
            "canary_vllm.claude_preflight",
            "--binary",
            args.claude_binary,
            "--model",
            args.claude_model,
        ]
    elif args.research_env_setup:
        auth_env["PYTHONPATH"] = str(repo / "src")
        auth_command = [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; exec "$2" -m canary_vllm.codex_auth --binary "$3" --model "$4"',
            "canary-auth",
            str(args.research_env_setup),
            str(args.env / "bin/python"),
            binary,
            args.codex_model,
        ]
    subprocess.run(
        auth_command,
        cwd=repo if claude else None,
        env=auth_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=135 if claude else 120,
    )
    if args.baseline_from:
        from canary_vllm.engine import runtime
        from canary_vllm.rounds import seed_from_run

        seed_from_run(
            args.baseline_from,
            run,
            {"gpu_kind": kind, "source_commit": commit, "runtime": runtime(), "mode": "live"},
        )
    policy = run / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "warmup_seconds": args.warmup_seconds,
                "aa_warmup_seconds": 300,
                "live_rps": args.live_rps,
            },
            indent=2,
        )
        + "\n"
    )
    (run / "hardware.json").write_text(
        json.dumps({"gpu_kind": kind, **GPU_KINDS[kind], "reservation": args.reservation}, indent=2)
        + "\n"
    )
    for role in ("production", "research", "workload"):
        script = run / f"{role}.lsf"
        script.write_text(
            render(
                repo,
                run,
                args.env.resolve(),
                commit,
                role,
                kind,
                binary,
                args.model_path,
                args.codex_home,
                policy,
                args.reservation,
                continuous=not args.single_round,
                benchmark_manifest=args.benchmark_manifest.resolve(),
                opencode_binary=args.opencode_binary.resolve(),
                workload_host=workload_host,
                codex_model=args.codex_model,
                research_backend=args.research_backend,
                claude_binary=args.claude_binary,
                claude_model=args.claude_model,
                claude_home=args.claude_home,
                env_setup=args.research_env_setup
                if role == "research"
                else args.workload_env_setup
                if role == "workload"
                else None,
                workload_reservation=args.workload_reservation,
                auto_publish=args.auto_publish,
                notes_remote=args.notes_remote,
            )
        )
        script.chmod(0o700)
    print(f"Run directory: {run}\nReview {run}/production.lsf and {run}/research.lsf", flush=True)
    if args.submit:
        sys.path.insert(0, str(repo / "src"))
        from canary_vllm.gpu_jobs import record_job, submit_script

        # Verify the real traffic producer before requesting any GPU allocation.
        workload_job = submit_script(run / "workload.lsf", run / "workload-job.json")
        record_job(run, "workload", workload_job)
        print(
            f"workload: {workload_job}; waiting for container/runtime readiness before requesting GPUs",
            flush=True,
        )
        deadline = time.monotonic() + 120
        from canary_vllm.artifacts import read_json

        while time.monotonic() < deadline:
            status = read_json(run / "benchmark.json", {})
            if status.get("status") == "waiting":
                break
            if status.get("status") == "failed":
                p.error("Workload preflight failed: " + str(status.get("error")))
            time.sleep(2)
        else:
            subprocess.run(["bkill", str(workload_job)], capture_output=True)
            p.error(
                "Workload did not become ready within 120s; cancelled that CPU job. No serving GPUs were requested."
            )
        for role in ("production", "research"):
            job = submit_script(run / f"{role}.lsf", run / f"{role}-job.json")
            record_job(run, role, job)
            print(f"{role}: {job}. GPU type for this run: {GPU_KINDS[kind]['label']}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
