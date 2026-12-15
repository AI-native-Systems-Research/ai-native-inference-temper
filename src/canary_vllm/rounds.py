"""Round-scoped handoffs and portable baselines for continuous optimization."""

from __future__ import annotations

import shutil
from pathlib import Path

from .artifacts import atomic_json, read_json
from .bundles import verified_bundle
from .config import ServingConfig, digest, make_release


def candidate_path(root, round_id=None):
    context = read_json(Path(root) / "optimization.json", {})
    if context.get("continuous"):
        return Path(root) / "rounds" / f"{int(round_id or context['round']):04d}" / "candidate.json"
    return Path(root) / "candidate.json"


def validate_release(root, release, provenance):
    if release["id"] != digest({k: v for k, v in release.items() if k != "id"}):
        raise ValueError("Baseline release digest is invalid")
    expected = make_release(ServingConfig(), provenance)
    for key in ("model", "snapshot", "gpu_kind", "runtime", "mode", "source_commit"):
        if release.get(key) != expected.get(key):
            raise ValueError(f"Baseline {key} differs from this run")
    if release.get("bundle_sha256"):
        verified_bundle(Path(root), release["bundle_sha256"])
    return release


def initial_baseline(root, provenance):
    release = read_json(Path(root) / "initial-baseline.json")
    return (
        validate_release(root, release, provenance)
        if release
        else make_release(ServingConfig(), provenance)
    )


def seed_from_run(source, root, provenance):
    source, root = Path(source), Path(root)
    state = read_json(source / "report.json") or read_json(source / "state.json")
    if not state or state.get("phase") != "complete":
        raise ValueError("Seed run must have completed production validation")
    candidate = state["candidate"]["release"]
    if any(
        state.get("gpus", {}).get(side, {}).get("release", {}).get("id") != candidate["id"]
        for side in ("a", "b")
    ):
        raise ValueError("Both serving GPUs must have deployed the seed release")
    body = {k: v for k, v in candidate.items() if k != "id"}
    body.update(source_commit=provenance["source_commit"], parent_release=candidate["id"])
    release = {"id": digest(body), **body}
    if release.get("bundle_sha256"):
        bundle = verified_bundle(source, release["bundle_sha256"])
        destination = root / "bundles" / release["bundle_sha256"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundle, destination)
    validate_release(root, release, provenance)
    atomic_json(root / "initial-baseline.json", release)
    for path in (source / "notes-outbox").glob("*.json"):
        note = read_json(path, {})
        evidence = note.get("evidence", {})
        if evidence.get("release", {}).get("id") == candidate["id"] and evidence.get("writeup"):
            atomic_json(root / "baseline-writeups.json", {release["id"]: evidence["writeup"]})
            break
    return release
