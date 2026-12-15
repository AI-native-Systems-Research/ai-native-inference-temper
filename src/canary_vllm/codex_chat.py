"""Codex app-server transport with durable, acknowledged researcher steering."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time

from .artifacts import atomic_json, read_json
from .interaction import conversation, message, update_message


class CodexChat:
    def __init__(self, lab):
        self.lab = lab
        self.pending = {}
        self.sequence = 0
        self.thread = None
        self.turn = None
        self.completed = set()
        self.failure = None
        self.seen_items = set()

    async def send(self, value):
        self.process.stdin.write((json.dumps(value) + "\n").encode())
        await self.process.stdin.drain()

    async def rpc(self, method, params):
        self.sequence += 1
        key = self.sequence
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        try:
            await self.send(dict(id=key, method=method, params=params))
            return await asyncio.wait_for(future, 30)
        finally:
            self.pending.pop(key, None)

    async def receive(self):
        try:
            async for raw in self.process.stdout:
                event = json.loads(raw)
                if "id" in event and ("result" in event or "error" in event):
                    future = self.pending.get(event["id"])
                    if future and not future.done():
                        if "error" in event:
                            future.set_exception(ValueError(str(event["error"])))
                        else:
                            future.set_result(event["result"])
                    continue
                method, params = event.get("method"), event.get("params", {})
                if "id" in event:
                    # Unexpected permission/tool requests never grant extra access.
                    await self.send(
                        {
                            "id": event["id"],
                            "error": {"code": -32601, "message": "Unsupported client request"},
                        }
                    )
                    continue
                if method == "turn/started":
                    self.turn = params["turn"]["id"]
                elif method == "turn/completed":
                    turn = params["turn"]
                    self.completed.add(turn["id"])
                    if self.turn == turn["id"]:
                        self.turn = None
                    if turn.get("error"):
                        self.lab.state["last_error"] = str(turn["error"])[:1000]
                    for item in conversation(self.lab.root):
                        if item.get("turn_id") == turn["id"] and item["status"] == "delivered":
                            update_message(
                                self.lab.root,
                                item,
                                status="turn_finished",
                                completed_at=time.time(),
                            )
                elif method == "item/completed":
                    item = params.get("item", {})
                    identity = item.get("id")
                    if (
                        item.get("type") == "agentMessage"
                        and item.get("text")
                        and identity not in self.seen_items
                    ):
                        self.seen_items.add(identity)
                        message(
                            self.lab.root,
                            item["text"][:16000],
                            role="assistant",
                            status="received",
                            turn_id=params.get("turnId"),
                            item_id=identity,
                        )
                        self.lab.state["messages"] = (
                            self.lab.state["messages"]
                            + [{"text": item["text"][:2000], "time": time.time()}]
                        )[-12:]
                    elif item.get("type") == "commandExecution":
                        self.lab.state["activity"] = {
                            "type": "command",
                            "status": item.get("status"),
                            "time": time.time(),
                        }
                self.lab.save()
        except Exception as exc:
            self.failure = exc
        finally:
            self.failure = self.failure or RuntimeError("Codex app-server connection closed")
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(self.failure)

    async def deliver(self, queued):
        params = {
            "threadId": self.thread,
            "input": [
                {
                    "type": "text",
                    "text": "\n\n".join(
                        "User message " + m["id"] + ":\n" + m["text"] for m in queued
                    ),
                }
            ],
        }
        old_turn = self.turn
        if old_turn:
            params["expectedTurnId"] = old_turn
        try:
            result = await self.rpc("turn/steer" if old_turn else "turn/start", params)
        except ValueError as exc:
            # A completed-turn race is retryable. Other rejections stay visible and queued.
            self.lab.state["chat_error"] = str(exc)[:500]
            return False
        except (asyncio.TimeoutError, ConnectionError) as exc:
            for item in queued:
                update_message(
                    self.lab.root,
                    item,
                    status="delivery_unknown",
                    error=str(exc) or "Codex acknowledgement timed out",
                )
            raise
        turn_id = old_turn or result["turn"]["id"]
        if not old_turn and turn_id not in self.completed:
            self.turn = turn_id
        for item in queued:
            update_message(
                self.lab.root,
                item,
                status="turn_finished" if turn_id in self.completed else "delivered",
                turn_id=turn_id,
                delivered_at=time.time(),
            )
        self.lab.state.pop("chat_error", None)
        return True

    async def run(self, binary, env, prompt, *, continuous):
        with (self.lab.root / "codex-stderr.log").open("a") as error_log:
            # Read the installed CLI contract; protocol releases have used different enum spellings.
            schema_dir = self.lab.root / "codex-protocol"
            schema = await asyncio.create_subprocess_exec(
                binary,
                "app-server",
                "generate-json-schema",
                "--out",
                str(schema_dir),
                env=env,
                stdout=error_log,
                stderr=error_log,
            )
            try:
                await asyncio.wait_for(schema.wait(), 30)
            finally:
                if schema.returncode is None:
                    schema.kill()
                    await schema.wait()
            if schema.returncode:
                raise ValueError("The installed Codex CLI cannot export its app-server schema")
            choices = []
            for path in schema_dir.rglob("ThreadStartParams.json"):
                choices += (
                    read_json(path).get("definitions", {}).get("SandboxMode", {}).get("enum", [])
                )
            sandbox = next(
                (mode for mode in ("danger-full-access", "dangerFullAccess") if mode in choices),
                None,
            )
            if not sandbox:
                raise ValueError(
                    "The installed Codex app-server schema has no supported full-access sandbox mode"
                )
            self.process = await asyncio.create_subprocess_exec(
                binary,
                "app-server",
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=error_log,
                limit=16 * 1024 * 1024,
                start_new_session=True,
            )
            reader = asyncio.create_task(self.receive())
            try:
                await self.rpc(
                    "initialize", {"clientInfo": {"name": "canary_lab", "version": "0.2.0"}}
                )
                await self.send({"method": "initialized", "params": {}})
                saved = read_json(self.lab.root / "codex-thread.json", {})
                params = dict(
                    model=self.lab.codex_model,
                    cwd=str(self.lab.workspace),
                    approvalPolicy="never",
                    sandbox=sandbox,
                )
                if saved.get("thread_id"):
                    params["threadId"] = saved["thread_id"]
                result = await self.rpc("thread/resume" if saved else "thread/start", params)
                self.thread = result["thread"]["id"]
                atomic_json(self.lab.root / "codex-thread.json", {"thread_id": self.thread})
                self.lab.state.update(
                    thread_id=self.thread, continuous=continuous, chat_available=True
                )
                first = True
                while True:
                    if self.failure:
                        raise self.failure
                    queued = [
                        m
                        for m in conversation(self.lab.root)
                        if m["role"] == "user" and m["status"] == "queued"
                    ]
                    if queued and not first:
                        await self.deliver(queued)
                    elif not self.turn:
                        if not first and not continuous:
                            return
                        async with self.lab.lock:
                            self.lab.sync_round()
                        content = (
                            prompt
                            if first
                            else "Continue researching against the current baseline. Read user guidance and lab_client status. Keep the optimization loop running."
                        )
                        result = await self.rpc(
                            "turn/start",
                            {"threadId": self.thread, "input": [{"type": "text", "text": content}]},
                        )
                        turn_id = result["turn"]["id"]
                        if turn_id not in self.completed:
                            self.turn = turn_id
                        first = False
                        self.lab.state.update(
                            status="researching", agent_turn=self.lab.state.get("agent_turn", 0) + 1
                        )
                        self.lab.save()
                    await asyncio.sleep(0.5)
            finally:
                self.lab.state["chat_available"] = False
                if self.process.returncode is None:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(self.process.wait(), 10)
                    except asyncio.TimeoutError:
                        os.killpg(self.process.pid, signal.SIGKILL)
                        await self.process.wait()
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
