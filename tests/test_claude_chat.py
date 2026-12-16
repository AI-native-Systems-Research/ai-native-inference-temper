import asyncio
import json
import os
import signal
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
import signal
import subprocess
import sys
import time
from pathlib import Path

session = "3afae175-d257-4e53-9e98-c9a49c31b8ed"
Path("invocation.json").write_text(json.dumps(sys.argv[1:]))
Path("child.pid").write_text(str(os.getpid()))

def send(kind, **data):
    print(json.dumps(dict(type=kind, session_id=session, **data)), flush=True)

for line in sys.stdin:
    turn = json.loads(line)
    stalled = os.environ.get("FAKE_STALL")
    detached = os.environ.get("FAKE_DETACHED_STDOUT")
    if detached:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        helper = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(15)"],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        Path("helper.pid").write_text(str(helper.pid))
    send("system", subtype="init")
    if stalled != "init":
        transcript = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "projects" / "fake-project" / f"{session}.jsonl"
        transcript.parent.mkdir(parents=True, exist_ok=True)
        with transcript.open("a") as log:
            record = {"type": "queue-operation"} if stalled == "metadata" else {"type": "user", "message": turn["message"]}
            log.write(json.dumps(record) + "\n")
    if stalled != "user":
        send("user", uuid=turn["uuid"], message=turn["message"])
    if stalled:
        Path("stall-ready").touch()
        time.sleep(15)
    if os.environ.get("FAKE_ERROR"):
        send("assistant", error=os.environ["FAKE_ERROR"])
        continue
    send("stream_event", event={"delta": "never persisted"})
    send("assistant", message={"content": [{"type": "text", "text": "   "}]})
    send("assistant", message={"content": [{"type": "text", "text": "Saw fake-secret"}]})
    send("result", subtype="success", is_error=False)
    if detached:
        time.sleep(15)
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
        env={"CLAUDE_CONFIG_DIR": str(tmp_path / "claude-home")},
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
    env = {**lab.env, "ANTHROPIC_API_KEY": "fake-secret"}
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


@pytest.mark.parametrize("stage", ["init", "metadata", "user"])
async def test_chat_only_checkpoints_transcripts_with_a_saved_message(chat_setup, stage):
    binary, lab, _ = chat_setup
    task = asyncio.create_task(
        ClaudeChat(lab).run(binary, {**lab.env, "FAKE_STALL": stage}, "Start", continuous=False)
    )
    try:
        async with asyncio.timeout(4):
            while not ((lab.root / "stall-ready").exists() and lab.state.get("chat_available")):
                await asyncio.sleep(0.01)
        assert not lab.thread_file.exists()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert lab.thread_file.exists() == (stage == "user")
    assert lab.state.get("thread_id") == (SESSION_ID if stage == "user" else None)


async def test_chat_reaps_claude_without_waiting_for_detached_stdout(chat_setup, monkeypatch):
    binary, lab, _ = chat_setup
    monkeypatch.setattr("canary_vllm.claude_chat.STOP_TIMEOUT", 0.15)
    helper_record = lab.root / "helper.pid"
    try:
        async with asyncio.timeout(3):
            await ClaudeChat(lab).run(
                binary, {**lab.env, "FAKE_DETACHED_STDOUT": "yes"}, "Start", continuous=False
            )
        with pytest.raises(ProcessLookupError):
            os.kill(int((lab.root / "child.pid").read_text()), 0)
    finally:
        if helper_record.exists():
            try:
                os.kill(int(helper_record.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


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
        await ClaudeChat(lab).run(
            binary, {**lab.env, "FAKE_ERROR": failure}, "Start", continuous=False
        )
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
        await ClaudeChat(lab).run(binary, lab.env, "Start", continuous=False)
    with pytest.raises(ProcessLookupError):
        os.kill(int((lab.root / "child.pid").read_text()), 0)
