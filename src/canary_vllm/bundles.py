"""Freeze arbitrary research code without tying deployment to a mutable checkout."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(
                "Candidate bundles must contain files, not links to mutable workspaces"
            )
        if path.is_file():
            h.update(str(path.relative_to(root)).encode() + b"\0")
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
    return h.hexdigest()


def freeze_bundle(source: Path, workspace: Path, root: Path) -> tuple[str, Path]:
    source, workspace = source.resolve(), workspace.resolve()
    if not source.is_relative_to(workspace) or not (source / "launch.sh").is_file():
        raise ValueError(
            "Candidate must be a directory inside the research workspace containing launch.sh"
        )
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlinks are not portable candidate artifacts")
    size = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
    if size > 2 * 1024**3:
        raise ValueError("Candidate exceeds the 2GiB artifact budget; exclude model weights/caches")
    bundles = root / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(bundles).free < size + 1024**3:
        raise RuntimeError("Insufficient storage headroom to freeze candidate")
    staging = bundles / f".staging-{os.getpid()}"
    if staging.exists():
        raise RuntimeError("An unfinished bundle freeze exists; use a fresh run")
    shutil.copytree(source, staging)
    identity = tree_digest(staging)
    destination = bundles / identity
    if destination.exists():
        shutil.rmtree(staging)
        if tree_digest(destination) != identity:
            raise ValueError("Existing frozen artifact failed integrity check")
    else:
        for p in staging.rglob("*"):
            p.chmod(0o555 if p.is_dir() else 0o444)
        staging.chmod(0o555)
        staging.rename(destination)
    return identity, destination


def verified_bundle(root: Path, identity: str) -> Path:
    if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Invalid bundle digest")
    path = root / "bundles" / identity
    if not path.is_dir() or tree_digest(path) != identity:
        raise ValueError("Frozen bundle is missing or has changed")
    return path
