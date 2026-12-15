"""Operator configuration and HTTP regressions for the team handoff."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from canary_vllm.api import application
from canary_vllm.artifacts import Journal
from canary_vllm.config import MODEL, Policy
from canary_vllm.engine import validate_model
from canary_vllm.hub import RunHub


@pytest.mark.parametrize("steps", [(), (0, 100), (-1, 100), (True, 100), (100, 50)])
def test_invalid_exposure_policy_is_rejected(steps):
    with pytest.raises(ValueError, match="Exposure steps"):
        Policy(exposures=steps)


def test_live_model_path_is_explicit():
    with pytest.raises(ValueError, match="CANARY_MODEL_PATH"):
        validate_model(None, "a100-80gb")


def test_lsf_submitter_requires_team_owned_paths():
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(repo / "lsf/submit.py")], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "--env" in result.stderr and "--runs" in result.stderr


async def test_hub_probe_uses_operator_python_and_quotes_remote_paths(tmp_path, monkeypatch):
    calls = []

    class Process:
        returncode = 0

        async def communicate(self, source):
            assert b"def collect(" in source
            return json.dumps({"runs": []}).encode(), b""

    async def start(*args, **kwargs):
        calls.append(args)
        return Process()

    monkeypatch.setattr("canary_vllm.hub.asyncio.create_subprocess_exec", start)
    hub = RunHub(
        tmp_path,
        host="login.example.invalid",
        remote_root="/shared/team runs",
        remote_python="/shared/team env/bin/python",
    )
    assert await hub.probe() == {"runs": []}
    remote_shell = shlex.split(calls[0][-1])
    assert remote_shell[:2] == ["bash", "-lc"]
    assert shlex.split(remote_shell[2]) == ["/shared/team env/bin/python", "-", "/shared/team runs"]


async def test_local_api_rejects_foreign_hosts_and_invalid_json_without_side_effects(tmp_path):
    journal = Journal(tmp_path, "http-validation")
    journal.state["serving"] = True
    decisions = []

    async def dispatch(*args):
        pytest.fail("Invalid requests must not reach inference")

    controller = SimpleNamespace(decide=lambda body: decisions.append(body))
    runner = web.AppRunner(application(journal, SimpleNamespace(dispatch=dispatch), controller))
    await runner.setup()
    site = web.TCPSite(runner, "localhost", 0)
    await site.start()
    endpoint = "http://localhost:" + str(site._server.sockets[0].getsockname()[1])
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(endpoint + "/healthz") as response:
                assert response.status == 200
            async with session.get(
                endpoint + "/api/state", headers={"Host": "unrelated.example"}
            ) as response:
                assert response.status == 403
            for route in ("/api/login", "/api/review", "/api/chat", "/v1/chat/completions"):
                async with session.post(endpoint + route, json=[]) as response:
                    assert response.status == 400
                    assert "JSON object" in (await response.json())["error"]
            for budget in (None, True, "32", 2.5, 0, 4097):
                async with session.post(
                    endpoint + "/v1/chat/completions",
                    json={"model": MODEL, "messages": [], "max_tokens": budget},
                ) as response:
                    assert response.status == 400
            async with session.post(
                endpoint + "/api/chat",
                json={"text": "blocked"},
                headers={"Origin": "https://unrelated.example"},
            ) as response:
                assert response.status == 403
        assert not decisions
        assert not (tmp_path / "conversation").exists()
    finally:
        await runner.cleanup()
