"""Claude Code streaming transport for the existing research lab."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

from .artifacts import atomic_json, read_json
from .interaction import conversation, message, update_message


def add_research_backend_options(parser):
    parser.add_argument("--research-backend", choices=("codex", "claude-code"), default="codex")
    parser.add_argument("--claude-binary", default="claude")
    parser.add_argument("--claude-model", help="Exact provider model for Claude Code")
    parser.add_argument("--claude-home", type=Path, help="Private Claude Code session directory")


@asynccontextmanager
async def claude_process(binary, model, workspace, env, *, tools, session=None, persist=True):
    command = [
        binary,
        "--bare",
        "--print",
        "--model",
        model,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--replay-user-messages",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--tools",
        tools,
        "--allowedTools",
        tools,
        "--permission-mode",
        "dontAsk",
    ]
    if session:
        command += ["--resume", session]
    if not persist:
        command.append("--no-session-persistence")
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=workspace,
        env={**env, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=16 * 1024 * 1024,
        start_new_session=True,
    )
    try:
        yield process
    finally:
        process.stdin.close()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            try:
                async with asyncio.timeout(5 if sig == signal.SIGTERM else None):
                    while await process.stdout.read(65536):
                        pass
                    await process.wait()
                break
            except TimeoutError:
                continue


async def send_turn(process, text, turn_id):
    event = {"type": "user", "uuid": turn_id, "message": {"role": "user", "content": text}}
    process.stdin.write((json.dumps(event) + "\n").encode())
    await process.stdin.drain()


async def events(process):
    try:
        async for raw in process.stdout:
            event = json.loads(raw)
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                raise ValueError
            yield event
    except ValueError:
        raise ValueError("Malformed Claude Code event") from None
    raise ConnectionError("Claude Code disconnected before completing the turn")


def content_blocks(event):
    envelope = event.get("message")
    blocks = envelope.get("content") if isinstance(envelope, dict) else None
    return (
        [block for block in blocks if isinstance(block, dict)] if isinstance(blocks, list) else []
    )


def check_result(event):
    if event.get("error") in ("rate_limit", "server_error", "overloaded") or event.get(
        "api_error_status"
    ) in (429, 500, 502, 503, 504, 529):
        raise ConnectionError("Claude Code provider temporarily unavailable")
    if event.get("error") or (
        event["type"] == "result" and (event.get("is_error") or event.get("subtype") != "success")
    ):
        raise ValueError(
            "Claude Code turn failed; check the configured provider, model and session"
        )


class ClaudeChat:
    def __init__(self, lab):
        self.lab = lab
        self.session = None
        self.turn_id = None
        self.guidance = []

    def trace(self, kind):
        path = self.lab.root / "researcher-trace.jsonl"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as output:
            os.fchmod(output.fileno(), 0o600)
            output.write(
                json.dumps(
                    dict(
                        event=kind, time=time.time(), session_id=self.session, turn_id=self.turn_id
                    )
                )
                + "\n"
            )

    def accept_session(self, session):
        if session is None:
            return
        try:
            if str(UUID(session)) != session:
                raise ValueError
        except (AttributeError, TypeError, ValueError):
            raise ValueError("Invalid Claude Code session ID") from None
        if self.session and session != self.session:
            raise ValueError("Claude Code returned a different researcher session")
        if not self.lab.state.get("chat_available"):
            self.session = session
            atomic_json(self.lab.thread_file, {"thread_id": session})
            self.lab.state.update(thread_id=session, chat_available=True)
            self.lab.save()
            self.trace("connected")

    async def turn(self, process, text, guidance, secrets):
        self.turn_id = str(uuid4())
        self.guidance = guidance
        for item in guidance:
            update_message(self.lab.root, item, status="delivery_pending", turn_id=self.turn_id)
        await send_turn(process, text, self.turn_id)
        self.lab.state.update(
            status="researching", agent_turn=self.lab.state.get("agent_turn", 0) + 1
        )
        self.lab.save()
        self.trace("turn_started")
        async for event in events(process):
            kind = event["type"]
            if kind in ("assistant", "result"):
                check_result(event)
            self.accept_session(event.get("session_id"))
            if kind == "user" and event.get("uuid") == self.turn_id:
                for item in guidance:
                    update_message(
                        self.lab.root, item, status="delivered", delivered_at=time.time()
                    )
            elif kind == "assistant":
                reply = "\n".join(
                    block["text"]
                    for block in content_blocks(event)
                    if block.get("type") == "text" and isinstance(block.get("text"), str)
                ).strip()
                for secret in secrets:
                    reply = reply.replace(secret, "[REDACTED]")
                if reply.strip():
                    message(self.lab.root, reply[:16000], role="assistant", status="received")
            elif kind == "result":
                if not self.lab.state.get("chat_available"):
                    raise ValueError("Claude Code did not confirm its session ID")
                for item in guidance:
                    status = (
                        "turn_finished" if item["status"] == "delivered" else "delivery_unknown"
                    )
                    update_message(self.lab.root, item, status=status)
                self.guidance = []
                self.trace("turn_finished")
                return

    async def run(self, binary, env, prompt, *, continuous):
        self.session = read_json(self.lab.thread_file, {}).get("thread_id")
        for item in conversation(self.lab.root):
            if item["role"] == "user" and item["status"] in ("delivery_pending", "delivered"):
                update_message(self.lab.root, item, status="delivery_unknown")
        secrets = sorted(
            {
                value
                for key, value in env.items()
                if len(value) >= 4 and key.endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))
            },
            key=len,
            reverse=True,
        )
        try:
            async with claude_process(
                binary,
                self.lab.model,
                self.lab.workspace,
                env,
                session=self.session,
                tools="Bash,Read,Write,Edit,Glob,Grep",
            ) as process:
                while True:
                    async with self.lab.lock:
                        self.lab.sync_round()
                    queued = [
                        item
                        for item in conversation(self.lab.root)
                        if item["role"] == "user" and item["status"] == "queued"
                    ]
                    guidance = "\n\n".join(item["text"] for item in queued)
                    text = f"{prompt}\n\nOperator guidance:\n{guidance}" if queued else prompt
                    await self.turn(process, text, queued, secrets)
                    if not continuous:
                        return
                    prompt = (
                        "Continue researching against the current baseline. "
                        "Read research-notes.md, RESEARCH_TASK.md and lab_client status."
                    )
        finally:
            self.lab.state["chat_available"] = False
            for item in self.guidance:
                update_message(self.lab.root, item, status="delivery_unknown")
            self.lab.save()
