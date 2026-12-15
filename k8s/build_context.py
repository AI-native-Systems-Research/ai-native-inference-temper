"""Prepare a credential-free binary image-build context from pinned source."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path


def prepare(repo, recorder, output, recorder_commit):
    if not re.fullmatch(r"[0-9a-f]{40}", recorder_commit):
        raise ValueError("Supply a full lowercase recorder source commit")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=recorder, text=True).strip()
    if commit != recorder_commit:
        raise ValueError("Recorder checkout does not match the operator-supplied revision")
    if not (repo / "web/dist/index.html").is_file():
        raise ValueError("Build the dashboard before preparing the runtime image")
    output.mkdir(parents=True, exist_ok=False)
    for file in ("pyproject.toml", "README.md"):
        shutil.copyfile(repo / file, output / file)
    shutil.copyfile(repo / "k8s/Containerfile", output / "Dockerfile")
    shutil.copytree(
        repo / "src", output / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    shutil.copytree(repo / "web/dist", output / "web/dist")
    shutil.copytree(
        recorder / "plugins/vllm-replay",
        output / "vendor/vllm-replay",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--recorder-source", required=True, type=Path)
    parser.add_argument("--recorder-commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(
        args.repo.resolve(),
        args.recorder_source.resolve(),
        args.output.resolve(),
        args.recorder_commit,
    )


if __name__ == "__main__":
    main()
