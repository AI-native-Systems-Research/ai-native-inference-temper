"""Durable human guidance and exact-candidate deployment decisions."""

from __future__ import annotations

import difflib
import time
import uuid
from pathlib import Path

from .artifacts import atomic_json, read_json
from .bundles import verified_bundle
from .config import digest


def conversation(root):
    return sorted(
        (read_json(p) for p in (Path(root) / "conversation").glob("*.json")),
        key=lambda m: (m["time"], m["id"]),
    )


def message(root, text, *, role="user", status="queued", **extra):
    if not isinstance(text, str) or not text.strip() or len(text) > 16000:
        raise ValueError("Message must contain 1–16000 characters")
    item = dict(
        id=uuid.uuid4().hex, role=role, text=text.strip(), status=status, time=time.time(), **extra
    )
    atomic_json(Path(root) / "conversation" / (item["id"] + ".json"), item)
    return item


def update_message(root, item, **fields):
    item.update(fields)
    atomic_json(Path(root) / "conversation" / (item["id"] + ".json"), item)


def review_id(candidate):
    return digest(
        {
            k: candidate.get(k)
            for k in ("run_id", "round", "baseline", "release", "writeup", "confirmation")
        }
    )


def rejected(root, candidate):
    # Repackaging the same rejected code with new metadata is not a new idea.
    code = candidate["release"].get("bundle_sha256") or candidate["release"]["id"]
    return any(
        read_json(p, {}).get("code") == code for p in (Path(root) / "rejections").glob("*.json")
    )


def proposal(root, candidate):
    release, baseline = candidate["release"], candidate["baseline"]

    def files(r):
        if not r.get("bundle_sha256"):
            from .config import ServingConfig
            from .note_format import launcher

            return {"launch.sh": launcher(ServingConfig(**r["config"]))}
        bundle = verified_bundle(Path(root), r["bundle_sha256"])
        result = {}
        for p in sorted(bundle.rglob("*")):
            if p.is_file():
                try:
                    result[str(p.relative_to(bundle))] = p.read_text()
                except UnicodeError:
                    result[str(p.relative_to(bundle))] = (
                        "[Binary artifact: inspect the frozen bundle]\n"
                    )
        return result

    before, after = files(baseline), files(release)
    changes = []
    for name in sorted(before.keys() | after.keys()):
        if before.get(name) != after.get(name):
            diff = "".join(
                difflib.unified_diff(
                    before.get(name, "").splitlines(True),
                    after.get(name, "").splitlines(True),
                    fromfile="baseline/" + name,
                    tofile="candidate/" + name,
                )
            )
            changes.append({"path": name, "diff": diff[:60000], "truncated": len(diff) > 60000})
    return dict(
        id=review_id(candidate),
        status="pending",
        run_id=candidate["run_id"],
        round=candidate.get("round", 1),
        baseline=baseline["id"],
        release=release["id"],
        bundle_sha256=release.get("bundle_sha256"),
        writeup=candidate.get("writeup", {}),
        evidence=candidate.get("confirmation", {}),
        direction=candidate.get("direction", ""),
        changes=changes,
        created_at=time.time(),
        benchmark=read_json(Path(root) / "benchmark.json", {}),
        limitations="Development replay and smoke correctness checks do not establish candidate SWE-bench solve rate. Live task scores may span multiple deployment versions.",
    )
