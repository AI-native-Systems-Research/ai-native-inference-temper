"""Verify the selected Claude model can successfully use a local Read tool."""

import argparse
import asyncio
import json
import os
import secrets
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .claude_chat import check_result, claude_process, content_blocks, events, send_turn


async def check_provider(binary, model, *, timeout=120):
    executable = shutil.which(binary)
    if not executable:
        raise RuntimeError("Claude Code executable not found")
    try:
        async with asyncio.timeout(timeout):
            with TemporaryDirectory(prefix="canary-claude-check-") as directory:
                root = Path(directory).resolve()
                fixture = root / "challenge.txt"
                challenge = secrets.token_hex(16)
                fixture.write_text(challenge)
                env = {
                    **os.environ,
                    "CLAUDE_CONFIG_DIR": str(root / "home"),
                    "CUDA_VISIBLE_DEVICES": "",
                }
                tool_ids = set()
                read_succeeded = False
                async with claude_process(
                    str(Path(executable).resolve()), model, root, env, tools="Read", persist=False
                ) as (process, stdout):
                    await send_turn(
                        process,
                        f"Use Read on {fixture}, then reply with exactly its contents and nothing else.",
                        str(uuid4()),
                    )
                    async for event in events(stdout):
                        if event["type"] in ("assistant", "result"):
                            check_result(event)
                        for block in content_blocks(event):
                            tool_input = block.get("input")
                            if (
                                event["type"] == "assistant"
                                and block.get("type") == "tool_use"
                                and block.get("name") == "Read"
                                and isinstance(tool_input, dict)
                                and tool_input.get("file_path") == str(fixture)
                                and isinstance(block.get("id"), str)
                            ):
                                tool_ids.add(block["id"])
                            elif (
                                event["type"] == "user"
                                and block.get("type") == "tool_result"
                                and isinstance(block.get("tool_use_id"), str)
                                and block["tool_use_id"] in tool_ids
                                and not block.get("is_error")
                                and challenge in json.dumps(block.get("content"))
                            ):
                                read_succeeded = True
                        if event["type"] == "result":
                            result = event.get("result")
                            if (
                                read_succeeded
                                and isinstance(result, str)
                                and result.strip() == challenge
                            ):
                                return
                            break
    except (ValueError, OSError, TimeoutError):
        pass
    raise RuntimeError(
        "Claude Code preflight failed: check credentials, model access, and Read permission"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    asyncio.run(check_provider(args.binary, args.model))
    print("Claude Code provider preflight passed", flush=True)


if __name__ == "__main__":
    main()
