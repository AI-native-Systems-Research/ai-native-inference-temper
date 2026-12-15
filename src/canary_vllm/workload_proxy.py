"""Pace real coding-agent requests before they reach the measured gateway."""

import asyncio
import hmac
import math
import socket
import time
from contextlib import asynccontextmanager

import aiohttp
from aiohttp import web


@asynccontextmanager
async def paced_gateway(upstream, token, rate, *, host=None, port=0):
    lock = asyncio.Lock()
    last_request = None
    pending = 0
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True),
        timeout=aiohttp.ClientTimeout(total=600),
    ) as session:

        async def completion(request):
            nonlocal last_request, pending
            supplied = request.headers.get("Authorization", "").removeprefix("Bearer ")
            if not token or not hmac.compare_digest(supplied, token):
                return web.json_response({"error": "Invalid workload credential"}, status=401)
            if pending >= 64:
                return web.json_response({"error": "Workload queue is full"}, status=503)
            pending += 1
            response = None
            try:
                body = await request.read()
                async with lock:
                    while True:
                        rps = rate()
                        if not math.isfinite(rps) or rps <= 0:
                            raise ValueError("Workload rate must be finite and positive")
                        delay = (
                            0 if last_request is None else last_request + 1 / rps - time.monotonic()
                        )
                        if delay <= 0:
                            break
                        await asyncio.sleep(delay)
                    last_request = time.monotonic()
                async with session.post(
                    upstream + "/v1/chat/completions",
                    data=body,
                    headers={
                        "Authorization": "Bearer " + token,
                        "Content-Type": "application/json",
                        "X-Canary-User": request.headers.get("X-Canary-User", "anonymous"),
                    },
                ) as result:
                    response = web.StreamResponse(
                        status=result.status,
                        headers={
                            "Content-Type": result.headers.get("Content-Type", "application/json")
                        },
                    )
                    await response.prepare(request)
                    async for chunk in result.content.iter_any():
                        await response.write(chunk)
                    await response.write_eof()
                    return response
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if response is None:
                    return web.json_response(
                        {
                            "error": {
                                "message": "Serving gateway is unavailable",
                                "type": "server_error",
                            }
                        },
                        status=503,
                    )
                raise
            finally:
                pending -= 1

        app = web.Application(client_max_size=4 * 1024 * 1024)
        app.router.add_post("/v1/chat/completions", completion)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "", port)
            await site.start()
            actual_port = site._server.sockets[0].getsockname()[1]
            yield f"http://{host or socket.gethostname()}:{actual_port}"
        finally:
            await runner.cleanup()
