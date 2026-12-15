import subprocess
from pathlib import Path

import pytest

from canary_vllm.codex_auth import check_provider


def test_provider_probe_uses_model_and_private_output(monkeypatch):
    def run(command, **kwargs):
        assert command[command.index("--model") + 1] == "example-provider/gpt-6-astra"
        assert "--ephemeral" in command
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert kwargs["timeout"] == 120
        Path(command[command.index("--output-last-message") + 1]).write_text("CANARY_AUTH_OK\n")

    monkeypatch.setattr(subprocess, "run", run)
    check_provider("codex", "example-provider/gpt-6-astra")


@pytest.mark.parametrize("error", [OSError("secret"), subprocess.TimeoutExpired("secret", 1)])
def test_provider_failure_does_not_echo_details(monkeypatch, error):
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError) as exc:
        check_provider("codex", "model")
    assert "secret" not in str(exc.value)


def test_provider_requires_expected_response(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="expected response"):
        check_provider("codex", "model")
