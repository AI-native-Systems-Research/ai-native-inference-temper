"""Durable, idempotent publication of independently measured breakthroughs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from .artifacts import RunLock, atomic_json, read_json
from .note_format import render_note


def publication_url(remote, branch, path):
    from urllib.parse import quote, urlsplit

    if remote.startswith("git@github.com:"):
        project = remote.split(":", 1)[1]
    else:
        parsed = urlsplit(remote)
        if parsed.hostname != "github.com":
            return None
        project = parsed.path.lstrip("/")
    project = project.removesuffix(".git")
    return f"https://github.com/{project}/blob/{quote(branch, safe='')}/{quote(path, safe='/')}"


def queue_note(root: Path, evidence: dict) -> Path | None:
    """Only the supervisor calls this after repeat validation; simulation is excluded."""
    rounds = evidence.get("rounds", [])
    if (
        evidence.get("mode") != "live"
        or len(rounds) < 2
        or not all(r.get("guards_pass") and r.get("e2e_tps_gain", -1) >= 0.10 for r in rounds)
    ):
        return None
    identity = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:20]
    outbox = root / "notes-outbox"
    outbox.mkdir(exist_ok=True)
    record = outbox / f"{identity}.json"
    if record.exists():
        return record
    atomic_json(record, {"id": identity, "status": "needs_documentation", "evidence": evidence})
    format_queued_note(root, record)
    return record


def format_queued_note(root: Path, record: Path, writeup: dict | None = None):
    value = read_json(record)
    if value["status"] == "published":
        return value
    if writeup is not None:
        value["evidence"]["writeup"] = writeup
    try:
        relative, markdown = render_note(root, value["evidence"])
        record.with_suffix(".md").write_text(markdown)
        value.update(path=relative, status="pending", format_version=2)
        value.pop("error", None)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        value.update(status="needs_documentation", error=str(exc))
    atomic_json(record, value)
    return value


def publish_pending(root: Path, remote: str | None = None) -> list[dict]:
    remote = remote or os.environ.get("CANARY_NOTES_REMOTE")
    outbox = root / "notes-outbox"
    if not outbox.exists():
        return []
    lock = RunLock(root, "notes-publisher")
    results = []
    checkout = root / "notes-checkout"

    def git(*args, cwd=checkout):
        return subprocess.run(
            ["git", *args], cwd=cwd, text=True, capture_output=True, timeout=60, check=True
        ).stdout.strip()

    try:
        pending = [(p, read_json(p)) for p in sorted(outbox.glob("*.json"))]
        pending = [(p, x) for p, x in pending if x["status"] != "published"]
        # Upgrade unpublished legacy notes rather than publishing opaque run links.
        pending = [
            (p, format_queued_note(root, p) if x.get("format_version") != 2 else x)
            for p, x in pending
        ]
        results.extend(
            {"id": x["id"], "status": x["status"], "error": x.get("error")}
            for _, x in pending
            if x["status"] == "needs_documentation"
        )
        pending = [(p, x) for p, x in pending if x["status"] == "pending"]
        if not pending:
            return results
        if not remote:
            return results + [
                {
                    "id": x["id"],
                    "status": "pending",
                    "error": "Set CANARY_NOTES_REMOTE to publish notes",
                }
                for _, x in pending
            ]
        try:
            if not (checkout / ".git").exists():
                git("clone", remote, str(checkout), cwd=root)
            if git("remote", "get-url", "origin") != remote:
                raise RuntimeError("Notes checkout points to an unexpected repository")
            git("config", "user.name", "Codex Research Agent")
            git("config", "user.email", "canary-vllm-agent@localhost")
            # Empty repositories start on main. Existing default branches are respected.
            heads = git("ls-remote", "--heads", "origin")
            if not heads:
                git("checkout", "-B", "main")
            branch = git("symbolic-ref", "--short", "HEAD")
            if heads:
                git("pull", "--rebase", "origin", branch)
            for path, record in pending:
                target = checkout / record["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(path.with_suffix(".md").read_text())
                git("add", "--", record["path"])
                if git("diff", "--cached", "--name-only"):
                    git("commit", "-m", f"research: document {Path(record['path']).stem}")
                # Never force-push; an interrupted push is safe to retry.
                git("push", "origin", f"HEAD:refs/heads/{branch}")
                record.update(
                    status="published",
                    commit=git("rev-parse", "HEAD"),
                    branch=branch,
                    url=publication_url(remote, branch, record["path"]),
                )
                record.pop("error", None)
                atomic_json(path, record)
                results.append({k: record[k] for k in ("id", "status", "url")})
        except Exception as exc:
            # Keep durable Markdown and evidence; credentials/connectivity can be restored later.
            error = f"{type(exc).__name__}: publication failed; restore repository SSH access and retry publish-notes"
            for path, record in pending:
                if record["status"] != "published":
                    record.update(status="pending", error=error)
                    atomic_json(path, record)
                    results.append({"id": record["id"], "status": "pending", "error": error})
        return results
    finally:
        lock.close()
