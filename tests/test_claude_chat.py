import asyncio
import json
import os
import stat
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from canary_vllm.artifacts import atomic_json, read_json
from canary_vllm.claude_chat import ClaudeChat, check_result
from canary_vllm.interaction import conversation, message, update_message

SESSION_ID = "3afae175-d257-4e53-9e98-c9a49c31b8ed"
FAKE_CLI = r"""
import json
import os
import sys
from pathlib import Path

session = "3afae175-d257-4e53-9e98-c9a49c31b8ed"
Path("invocation.json").write_text(json.dumps(sys.argv[1:]))
Path("child.pid").write_text(str(os.getpid()))

def send(kind, **data):
    print(json.dumps(dict(type=kind, session_id=session, **data)), flush=True)

for line in sys.stdin:
    turn = json.loads(line)
    send("system", subtype="init")
    send("user", uuid=turn["uuid"], message=turn["message"])
    if os.environ.get("FAKE_ERROR"):
        send("assistant", error=os.environ["FAKE_ERROR"])
        continue
    send("stream_event", event={"delta": "never persisted"})
    send("assistant", message={"content": [{"type": "text", "text": "   "}]})
    send("assistant", message={"content": [{"type": "text", "text": "Saw fake-secret"}]})
    send("result", subtype="success", is_error=False)
"""


def test_claude_result_without_assistant_error_retains_retryable_status():
    with pytest.raises(ConnectionError):
        check_result(
            {"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429}
        )


@pytest.fixture
def chat_setup(tmp_path):
    binary = tmp_path / "fake-claude"
    binary.write_text(f"#!{sys.executable}\n{FAKE_CLI}")
    binary.chmod(0o700)
    lab = SimpleNamespace(
        root=tmp_path,
        workspace=tmp_path,
        thread_file=tmp_path / "claude-session.json",
        model="provider-model",
        lock=asyncio.Lock(),
        sync_round=Mock(),
        state={},
    )
    snapshots = []
    lab.save = lambda: snapshots.append(dict(lab.state))
    return str(binary), lab, snapshots


async def test_chat_reuses_session_and_keeps_trace_metadata_only(chat_setup):
    binary, lab, snapshots = chat_setup
    message(lab.root, "Please measure again")
    env = {"ANTHROPIC_API_KEY": "fake-secret"}
    await ClaudeChat(lab).run(binary, env, "Start", continuous=False)
    assert read_json(lab.thread_file) == {"thread_id": SESSION_ID}
    assert [item["status"] for item in conversation(lab.root)] == ["turn_finished", "received"]
    assert conversation(lab.root)[-1]["text"] == "Saw [REDACTED]"
    trace = lab.root / "researcher-trace.jsonl"
    assert stat.S_IMODE(trace.stat().st_mode) == 0o600
    assert [json.loads(line)["event"] for line in trace.read_text().splitlines()] == [
        "turn_started",
        "connected",
        "turn_finished",
    ]
    assert "never persisted" not in trace.read_text()
    assert not lab.state["chat_available"]

    snapshots.clear()
    await ClaudeChat(lab).run(binary, env, "Continue", continuous=False)
    assert read_json(lab.root / "invocation.json")[-2:] == ["--resume", SESSION_ID]
    assert any(state.get("chat_available") for state in snapshots)
    assert not lab.state["chat_available"]


@pytest.mark.parametrize(
    ("failure", "error_type"),
    [("rate_limit", ConnectionError), ("authentication_failed", ValueError)],
)
async def test_chat_classifies_failures_and_does_not_replay_unconfirmed_guidance(
    chat_setup, failure, error_type
):
    binary, lab, _ = chat_setup
    message(lab.root, "Do not send me twice")
    with pytest.raises(error_type, match="Claude Code"):
        await ClaudeChat(lab).run(binary, {"FAKE_ERROR": failure}, "Start", continuous=False)
    assert conversation(lab.root)[0]["status"] == "delivery_unknown"
    assert not lab.state["chat_available"]


async def test_chat_reaps_subprocess_if_recording_fails(chat_setup, monkeypatch):
    binary, lab, _ = chat_setup
    atomic_json(lab.thread_file, {"thread_id": SESSION_ID})
    message(lab.root, "Test guidance")

    def update(root, item, **fields):
        if fields["status"] in {"delivered", "delivery_unknown"}:
            raise OSError("run directory full")
        update_message(root, item, **fields)

    monkeypatch.setattr("canary_vllm.claude_chat.update_message", update)
    with pytest.raises(OSError, match="run directory full"):
        await ClaudeChat(lab).run(binary, {}, "Start", continuous=False)
    with pytest.raises(ProcessLookupError):
        os.kill(int((lab.root / "child.pid").read_text()), 0)
