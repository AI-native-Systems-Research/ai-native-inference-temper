from __future__ import annotations

import asyncio
import hmac
import json

import aiohttp
from aiohttp import web

from .inference_api import register_inference_routes
from .interaction import conversation, message
from .web_support import access_error, add_dashboard, json_object


def application(
    journal,
    router=None,
    controller=None,
    *,
    token=None,
    static_dir=None,
    recorder=None,
    traffic_token=None,
):
    @web.middleware
    async def access(request, handler):
        error = access_error(request, local_only=not token)
        if error is not None:
            return error
        protected = request.path.startswith(("/api/", "/v1/")) and request.path != "/api/login"
        if protected and token:
            supplied = request.headers.get("Authorization", "").removeprefix(
                "Bearer "
            ) or request.cookies.get("canary_access", "")
            expected = traffic_token if traffic_token and request.path.startswith("/v1/") else token
            if not hmac.compare_digest(supplied, expected):
                return web.json_response(
                    {"error": "Sign in with the run's access token"}, status=401
                )
        try:
            return await handler(request)
        except (ValueError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    app = web.Application(middlewares=[access], client_max_size=4 * 1024 * 1024)

    async def login(request):
        value = await json_object(request)
        if token and not hmac.compare_digest(str(value.get("token", "")), token):
            return web.json_response({"error": "Access token does not match this run"}, status=401)
        response = web.json_response({"ok": True})
        if token:
            response.set_cookie("canary_access", token, httponly=True, samesite="Strict")
        return response

    async def state(request):
        return web.json_response(journal.snapshot(), headers={"Cache-Control": "no-store"})

    async def events(request):
        response = web.StreamResponse(
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
        )
        await response.prepare(request)
        queue = asyncio.Queue(maxsize=256)
        journal.listeners.add(queue)
        try:
            await response.write(
                ("event: snapshot\ndata: " + json.dumps(journal.snapshot()) + "\n\n").encode()
            )
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=2)
                    await response.write(
                        (
                            f"id: {event['id']}\nevent: update\ndata: " + json.dumps(event) + "\n\n"
                        ).encode()
                    )
                except asyncio.TimeoutError:
                    await response.write(
                        (
                            "event: snapshot\ndata: " + json.dumps(journal.snapshot()) + "\n\n"
                        ).encode()
                    )
        except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
            pass
        finally:
            journal.listeners.discard(queue)
        return response

    async def control(request):
        if controller is None:
            return web.json_response({"error": "This is a read-only recording"}, status=409)
        action = request.match_info["action"]
        terminal = journal.state["phase"] in (
            "complete",
            "failed",
            "aborted",
            "inconclusive",
            "baseline_unresolved",
        )
        if terminal:
            return web.json_response({"error": "This run is finished"}, status=409)
        if action == "pause":
            journal.state["paused"] = True
        elif action == "resume":
            journal.state["paused"] = False
        elif action == "abort":
            controller.abort.set()
        elif action == "fault" and controller.simulate:
            controller.engines["b"].fail = True
        elif action == "load-spike" and controller.simulate:
            controller.live_rps = (controller.validated_rps or controller.live_rps) * 0.75
        else:
            return web.json_response({"error": "Unknown or unavailable control"}, status=400)
        journal.emit("control_requested", action=action)
        journal.save(True)
        return web.json_response({"ok": True})

    async def review(request):
        if controller is None:
            return web.json_response({"error": "Read-only run"}, status=409)
        return web.json_response(controller.decide(await json_object(request)))

    async def chat(request):
        if controller is None:
            return web.json_response({"error": "Read-only run"}, status=409)
        item = message(journal.root, (await json_object(request)).get("text"))
        journal.state["conversation"] = conversation(journal.root)[-100:]
        journal.save(True)
        return web.json_response(item, status=202)

    async def report(request):
        return web.json_response(
            journal.snapshot(),
            headers={
                "Content-Disposition": f'attachment; filename="{journal.state["run_id"]}-report.json"'
            },
        )

    app.router.add_post("/api/review", review)
    app.router.add_post("/api/chat", chat)
    app.router.add_post("/api/login", login)
    app.router.add_get("/api/state", state)
    app.router.add_get("/api/events", events)
    app.router.add_get("/api/report", report)
    app.router.add_post("/api/control/{action}", control)
    register_inference_routes(app, journal, router, recorder)

    async def health(request):
        return web.json_response({"status": "ok"})

    async def ready(request):
        async def healthy(engine):
            if not engine.release:
                return False
            try:
                return await asyncio.wait_for(engine.healthy(), timeout=1.5)
            except (aiohttp.ClientError, RuntimeError, asyncio.TimeoutError):
                return False

        available = False
        if router is not None and journal.state.get("serving", False):
            available = any(
                await asyncio.gather(*(healthy(engine) for engine in router.engines.values()))
            )
        return web.json_response(
            {"status": "ready" if available else "starting"},
            status=200 if available else 503,
        )

    app.router.add_get("/healthz", health)
    app.router.add_get("/readyz", ready)
    add_dashboard(app, static_dir)
    return app
