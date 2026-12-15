from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable

import aiohttp

from .config import MODEL
from .metrics import Observation


def inference_payload(payload):
    payload = dict(payload)
    payload.update(stream=True, stream_options={"include_usage": True})
    if "max_tokens" not in payload and "max_completion_tokens" not in payload:
        payload["max_tokens"] = 4096
    return payload


def generated_delta(packet):
    return any(
        d.get("content") or d.get("reasoning") or d.get("reasoning_content") or d.get("tool_calls")
        for c in packet.get("choices", [])
        for d in [c.get("delta", {})]
    )


PacketSink = Callable[[bytes, dict], Awaitable[None]]


def context_length_error(status: int, body: str) -> dict | None:
    """Recognize structured HTTP 400 context failures without echoing upstream data."""
    if status != 400 or len(body) > 16 * 1024:
        return None
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return None
    error = value.get("error") if isinstance(value, dict) else None
    if not isinstance(error, dict) or error.get("type") not in (
        "BadRequestError",
        "Bad Request",
        "invalid_request_error",
    ):
        return None
    message = error.get("message")
    if not isinstance(message, str):
        return None
    # vLLM's early token-length check reports a lower bound, not an exact count.
    # Match its diagnostic, not arbitrary mentions of tokens or context in an error.
    match = re.match(
        r"This model's maximum context length is ([0-9]{1,10}) tokens\. "
        r"However, you requested ([0-9]{1,10}) output tokens and your prompt "
        r"contains (at least )?([0-9]{1,10}) input tokens, "
        r"for a total of (?:at least )?([0-9]{1,10}) tokens\.",
        message,
    )
    safe_message = "The request exceeds the model's maximum context length."
    if match:
        limit, output, qualifier, prompt, total = match.groups()
        if int(prompt) + int(output) != int(total) or int(total) <= int(limit):
            return None
        safe_message = (
            f"This model's maximum context length is {limit} tokens. "
            f"The prompt contains {qualifier or ''}{prompt} input tokens and "
            f"the request reserves {output} output tokens, exceeding that limit."
        )
    else:
        prompt_only = re.match(
            r"This model's maximum context length is ([0-9]{1,10}) tokens\. "
            r"However, your prompt contains (at least )?([0-9]{1,10}) input tokens, "
            r"which exceeds this limit even without any output tokens\.",
            message,
        )
        if prompt_only:
            limit, qualifier, prompt = prompt_only.groups()
            if int(prompt) <= int(limit):
                return None
            safe_message = (
                f"This model's maximum context length is {limit} tokens. "
                f"The prompt contains {qualifier or ''}{prompt} input tokens, exceeding that limit."
            )
        elif error.get("code") != "context_length_exceeded":
            return None
    # Only numeric diagnostic fields and known parameter names may reach clients.
    # Upstreams can include prompts, credentials, or tracebacks in other fields.
    param = error.get("param")
    if param not in (
        "messages",
        "input_tokens",
        "input_text",
        "max_tokens",
        "max_completion_tokens",
    ):
        param = None
    return {
        "message": safe_message + " Reduce the input prompt or requested output tokens.",
        "type": "invalid_request_error",
        "param": param,
        "code": "context_length_exceeded",
    }


def workload(index: int, *, split: str = "discovery", tokens: int = 96) -> tuple[dict, str]:
    shared, long = bool(index % 2), bool((index // 2) % 2)
    stratum = ("long" if long else "short") + ("_shared" if shared else "_unique")
    context = (
        "The observatory records weather, instrument uptime, and the quality of each measurement. "
    )
    prefix = context * (36 if long else 3)
    if not shared:
        prefix = f"Record {split}-{index}: " + prefix
    prompt = (
        prefix
        + f"\nFor case {split}-{index}, explain how to improve the measurement process. Give concrete steps."
    )
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens,
        "temperature": 0,
        "seed": 17,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }, stratum


async def infer(
    session: aiohttp.ClientSession,
    endpoint: str,
    payload: dict,
    request_id: str | None = None,
    stratum: str = "unknown",
    sink: PacketSink | None = None,
    timeout: float = 60,
) -> dict:
    obs = Observation(request_id or uuid.uuid4().hex[:12], stratum, time.monotonic())
    done = False
    usage_seen = False
    generated = False
    upstream_error = None
    try:
        async with session.post(
            endpoint + "/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            if response.status != 200:
                body = await response.text()
                upstream_error = context_length_error(response.status, body)
                detail = upstream_error["message"] if upstream_error else body[:240]
                raise RuntimeError(f"HTTP {response.status}: {detail}")
            buffer = b""
            async for chunk in response.content.iter_any():
                buffer += chunk
                while separator := re.search(rb"\r?\n\r?\n", buffer):
                    event, buffer = buffer[: separator.start()], buffer[separator.end() :]
                    data = b"\n".join(
                        line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")
                    )
                    if not data:
                        continue
                    if data == b"[DONE]":
                        done = True
                        continue
                    packet = json.loads(data)
                    if packet.get("error"):
                        raise RuntimeError(str(packet["error"])[:240])
                    content = "".join(
                        c.get("delta", {}).get("content") or "" for c in packet.get("choices", [])
                    )
                    if generated_delta(packet):
                        generated = True
                        now = time.monotonic()
                        if obs.first is None:
                            obs.first = now
                        obs.last = now
                        obs.text += content
                    usage = packet.get("usage")
                    if usage:
                        usage_seen = True
                        obs.output_tokens = int(usage.get("completion_tokens", 0))
                        obs.prompt_tokens = int(usage.get("prompt_tokens", 0))
                        if obs.output_tokens <= 0 or obs.prompt_tokens < 0:
                            raise ValueError("Invalid token usage")
                    if sink:
                        await sink(b"data: " + data + b"\n\n", packet)
            if not done:
                raise RuntimeError("Incomplete stream: missing [DONE]")
            if not usage_seen:
                raise RuntimeError("Missing token usage; cannot measure TPOT")
            if not generated:
                raise RuntimeError("Empty completion")
            if payload.get("ignore_eos") and obs.output_tokens != int(payload["max_tokens"]):
                raise RuntimeError(
                    "Controlled benchmark output length differs from the fixed token budget"
                )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        obs.error = f"{type(exc).__name__}: {exc}"
    obs.end = time.monotonic()
    result = obs.as_dict()
    if upstream_error is not None:
        result.update(upstream_status=400, upstream_error=upstream_error)
    return result


async def replay(
    session,
    endpoint,
    *,
    count=32,
    rps=1.0,
    split="discovery",
    tokens=96,
    offset=0,
    timeout=60,
    concurrency=64,
    on_result=None,
    on_request=None,
):
    if rps <= 0:
        raise ValueError("Replay rate must be positive")
    pending: set[asyncio.Task] = set()
    results = []
    started = time.monotonic()

    async def request(i, scheduled):
        payload, stratum = workload(i + offset, split=split, tokens=tokens)
        lag = max(0, time.monotonic() - scheduled)
        if on_request:
            await on_request(f"{split}-{i + offset}")
        result = await infer(
            session, endpoint, payload, f"{split}-{i + offset}", stratum, timeout=timeout
        )
        result["dispatch_lag"] = lag
        results.append(result)
        if on_result:
            await on_result(result)

    tasks = []
    try:
        for i in range(count):
            scheduled = started + i / rps
            await asyncio.sleep(max(0, scheduled - time.monotonic()))
            if len(pending) >= concurrency:
                _, stratum = workload(i + offset, split=split, tokens=tokens)
                obs = Observation(
                    f"{split}-{i + offset}",
                    stratum,
                    scheduled,
                    end=time.monotonic(),
                    error="Client overload: in-flight cap reached",
                )
                results.append(obs.as_dict())
                continue
            task = asyncio.create_task(request(i, scheduled))
            tasks.append(task)
            pending.add(task)
            task.add_done_callback(pending.discard)
        await asyncio.gather(*tasks)
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    return results


async def warmup(
    session,
    endpoint,
    *,
    seconds,
    rps,
    tokens,
    timeout=60,
    on_progress=None,
    split="warmup",
    on_request=None,
    on_result=None,
):
    """Sustain the intended workload before opening a separate measurement window."""
    started = time.monotonic()
    progress = {
        "status": "warming",
        "started_at": time.time(),
        "seconds": seconds,
        "until": time.time() + seconds,
        "elapsed": 0,
        "requests": 0,
        "split": split,
    }
    if on_progress:
        await on_progress(dict(progress))

    async def observed(result):
        if on_result:
            await on_result(result)
        progress.update(elapsed=time.monotonic() - started, requests=progress["requests"] + 1)
        if on_progress:
            await on_progress(dict(progress))

    # Last arrival is at or after the minimum duration, even if responses are fast.
    samples = await replay(
        session,
        endpoint,
        count=max(4, math.ceil(seconds * rps) + 1),
        rps=rps,
        tokens=tokens,
        timeout=timeout,
        split=split,
        on_result=observed,
        on_request=on_request,
    )
    progress.update(
        status="failed" if any(s["error"] for s in samples) else "complete",
        elapsed=time.monotonic() - started,
        requests=len(samples),
    )
    if on_progress:
        await on_progress(dict(progress))
    return {**progress, "samples": samples}


async def correctness(session, endpoint, *, timeout=60):
    cases = [
        ("Reply with exactly the word BLUE.", "blue"),
        ("What is two plus two? Reply with the digit only.", "4"),
        ("Complete this sequence with the next number only: 1, 2, 3,", "4"),
        ("Write the word hello in lowercase. Do not add anything.", "hello"),
    ]
    records = []
    for prompt, expected in cases:
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 24,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        obs = await infer(session, endpoint, payload, stratum="correctness", timeout=timeout)
        records.append(
            {
                "prompt": prompt,
                "expected": expected,
                "text": obs["text"],
                "error": obs["error"],
                "pass": not obs["error"] and obs["text"].strip().lower().strip('.!" ') == expected,
            }
        )
    return records
