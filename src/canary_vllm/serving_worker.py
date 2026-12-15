"""One GPU and one engine, controlled by the separate production gateway."""

import argparse
import asyncio
import hmac
import os
import signal
import socket
from pathlib import Path

import aiohttp
from aiohttp import web

from .engine import Engine, allocated_gpus, diagnostic_telemetry, telemetry, validate_model
from .web_support import json_object


def application(engine, session, token, state):
    lock = asyncio.Lock()
    loading = None
    target = None

    @web.middleware
    async def access(request, handler):
        if request.path.startswith(("/engine/", "/v1/")) or request.path == "/metrics":
            supplied = request.headers.get("Authorization", "").removeprefix("Bearer ")
            if not hmac.compare_digest(supplied, token):
                return web.json_response({"error": "Invalid engine credential"}, status=401)
        try:
            return await handler(request)
        except (ValueError, KeyError) as error:
            return web.json_response({"error": str(error)}, status=400)
        except (RuntimeError, asyncio.TimeoutError) as error:
            return web.json_response({"error": str(error)}, status=503)

    app = web.Application(middlewares=[access], client_max_size=4 * 1024 * 1024)

    async def start(request):
        nonlocal loading, target
        release = (await json_object(request))["release"]
        if not isinstance(release, dict):
            raise ValueError("Release must be an object")
        async with lock:
            if engine.release and engine.release["id"] == release["id"] and await engine.healthy():
                return web.json_response({"info": engine.info})
            if not (loading and not loading.done() and target == release["id"]):
                if loading and not loading.done():
                    loading.cancel()
                    await asyncio.gather(loading, return_exceptions=True)
                target = release["id"]
                loading = asyncio.create_task(engine.start(release))
            task = loading
        await asyncio.shield(task)
        return web.json_response({"info": engine.info})

    async def stop(request):
        nonlocal loading
        async with lock:
            if loading and not loading.done():
                loading.cancel()
                await asyncio.gather(loading, return_exceptions=True)
            await engine.stop()
        return web.json_response({"ok": True})

    async def info(request):
        value = await telemetry(engine.device)
        healthy = engine.release and await engine.healthy()
        status = "ready" if healthy else "loading" if loading and not loading.done() else "offline"
        return web.json_response(
            {
                "info": {**value, "host": socket.gethostname()},
                "status": status,
                "release": engine.release,
            }
        )

    async def diagnostics(request):
        return web.json_response(await diagnostic_telemetry(engine.device))

    async def health(request):
        return web.json_response({"status": "ready"}, status=200 if await engine.healthy() else 503)

    async def proxy(request):
        if not engine.release:
            return web.json_response({"error": "Serving replica is loading"}, status=503)
        async with session.request(
            request.method,
            engine.endpoint + request.path,
            data=await request.read(),
            headers={"Content-Type": "application/json"},
        ) as upstream:
            response = web.StreamResponse(
                status=upstream.status,
                headers={"Content-Type": upstream.headers.get("Content-Type", "application/json")},
            )
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response

    async def live(request):
        return web.json_response({"status": "ok"})

    async def shutdown(app):
        if loading and not loading.done():
            loading.cancel()
            await asyncio.gather(loading, return_exceptions=True)
        await engine.stop()

    app.on_cleanup.append(shutdown)

    app.router.add_post("/engine/start", start)
    app.router.add_post("/engine/stop", stop)
    app.router.add_get("/engine/info", info)
    app.router.add_get("/engine/diagnostics", diagnostics)
    app.router.add_get("/health", health)
    app.router.add_get("/healthz", live)
    app.router.add_get("/metrics", proxy)
    app.router.add_post("/v1/chat/completions", proxy)
    return app


async def serve(args):
    token = os.environ.get("CANARY_ENGINE_TOKEN")
    if not token:
        raise ValueError("Set the private engine control credential")
    validate_model(args.model_path, args.gpu_kind)
    device = allocated_gpus(1)[0]
    state = {}
    task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True), timeout=aiohttp.ClientTimeout(total=None)
    ) as session:
        engine = Engine(
            args.side,
            device,
            args.run_dir,
            session,
            lambda **value: state.update(value),
            model_path=args.model_path,
        )
        runner = web.AppRunner(application(engine, session, token, state))
        await runner.setup()
        try:
            await web.TCPSite(runner, "", args.port).start()
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=("a", "b"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpu-kind", required=True)
    parser.add_argument("--port", type=int, default=8766)
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()
