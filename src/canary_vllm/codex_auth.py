"""Minimal authenticated Codex probe for custom providers (no login-store requirement)."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def check_provider(binary: str, model: str, *, timeout: int = 120) -> None:
    """Verify an actual Responses request without exposing provider output or secrets.

    The caller supplies CODEX_HOME and provider credentials via its private process
    environment. Nothing is saved into the experiment directory. No research tools
    or repository content are needed by this connectivity check.
    """
    with tempfile.TemporaryDirectory(prefix="canary-codex-auth-") as directory:
        root = Path(directory)
        output = root / "answer.txt"
        command = [
            binary,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            str(root),
            "--model",
            model,
            "--output-last-message",
            str(output),
            "Do not use tools or read files. Reply with exactly CANARY_AUTH_OK.",
        ]
        try:
            subprocess.run(
                command,
                env=dict(os.environ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=timeout,
            )
        except (subprocess.SubprocessError, OSError):
            raise RuntimeError(
                "Codex provider preflight failed; check the private provider configuration, "
                "credentials, TLS trust, and model access. No credential output was retained."
            ) from None
        if not output.is_file() or output.read_text().strip() != "CANARY_AUTH_OK":
            raise RuntimeError("Codex provider preflight did not return the expected response")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    check_provider(args.binary, args.model)
    print("Codex provider preflight passed", flush=True)


if __name__ == "__main__":
    main()
