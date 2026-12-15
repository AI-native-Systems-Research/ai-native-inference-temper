"""Explicit simulator. Its output is never evidence of a real GPU improvement."""

from __future__ import annotations

import asyncio
import json
import math
import time

from aiohttp import web

from .config import ServingConfig


class SimulatedEngine:
    def __init__(self, label, *args, on_status=None, **kwargs):
        self.label = label
        self.on_status = on_status or (lambda **kw: None)
        self.runner = None
        self.release = None
        self.endpoint = ""
        self.fail = False
        self.timing_factor = lambda: 1.0
        self.info = {
            "name": "Simulated A100",
            "uuid": f"simulated-{label}",
            "memory_total_mb": 40960,
            "memory_used_mb": 12288,
            "utilization": 0,
            "temperature": 38,
            "driver": "simulated",
        }

    async def start(self, release, **kwargs):
        await self.stop()
        self.fail = False
        self.on_status(status="loading", target_release=release, release=None, **self.info)
        await asyncio.sleep(0.25)
        self.release = release
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.generate)
        app.router.add_get("/health", lambda r: web.json_response({"simulated": True}))
        app.router.add_get(
            "/metrics",
            lambda r: web.Response(
                text="vllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0.1\n"
            ),
        )
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "localhost", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.endpoint = f"http://localhost:{port}"
        self.on_status(status="warming", release=release, target_release=None, **self.info)

    async def generate(self, request):
        if self.fail:
            return web.json_response({"error": "Deliberate simulator fault"}, status=503)
        payload = await request.json()
        config = ServingConfig(**self.release["config"])
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        prompt = payload["messages"][-1]["content"].lower()
        special = None
        if not payload.get("ignore_eos"):
            special = "BLUE" if "blue" in prompt else "hello" if "hello" in prompt else "4"
        n = 1 if special else payload.get("max_tokens", 96)
        gap = 0.018 * (0.65 if not config.eager else 1)
        # Each available fixture knob has its own synthetic benefit, so rejecting
        # graphs still leaves batching, prefill and caching candidates to review.
        gap *= 0.7 ** math.log2(config.max_num_seqs / 4)
        gap *= 0.8 ** math.log2(config.max_num_batched_tokens / 512)
        gap *= 0.55 if config.prefix_cache else 1
        gap *= self.timing_factor()
        await asyncio.sleep(0.012)
        started = time.monotonic()
        try:
            for i in range(n):
                if i:
                    # Schedule against a fixed clock so sub-millisecond sleeps do
                    # not accumulate a timer-resolution floor in later rounds.
                    await asyncio.sleep(max(0, started + i * gap - time.monotonic()))
                packet = {
                    "id": "simulated",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": special or " step"},
                            "finish_reason": None,
                        }
                    ],
                }
                await stream.write(("data: " + json.dumps(packet) + "\n\n").encode())
            usage = {
                "choices": [],
                "usage": {
                    "prompt_tokens": max(1, len(prompt) // 4),
                    "completion_tokens": n,
                    "total_tokens": n + len(prompt) // 4,
                },
            }
            await stream.write(("data: " + json.dumps(usage) + "\n\ndata: [DONE]\n\n").encode())
            await stream.write_eof()
        except (ConnectionResetError, RuntimeError):
            pass
        return stream

    async def stop(self):
        if self.runner:
            await self.runner.cleanup()
            self.runner = None
        self.release = None
        self.on_status(status="offline", release=None)

    async def healthy(self):
        return bool(self.runner) and not self.fail
