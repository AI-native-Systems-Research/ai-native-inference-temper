"""Persistent local UI for the current and recorded LSF experiments."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import shlex
import time
from pathlib import Path

from aiohttp import web

from .artifacts import Journal, atomic_json, read_json
from .web_support import access_error, add_dashboard, json_object, loopback_host


class RunHub:
    def __init__(
        self,
        root,
        *,
        host=None,
        control_path="/tmp/canary-ssh-control",
        remote_root=None,
        remote_python="python3",
    ):
        self.root, self.host, self.control_path, self.remote_root = (
            Path(root),
            host,
            control_path,
            remote_root,
        )
        self.remote_python = remote_python
        self.root.mkdir(parents=True, exist_ok=True)
        self.data = read_json(self.root / "catalog.json", {"runs": [], "observed_at": 0})
        self.connected = False
        self.error = None
        self.lock = asyncio.Lock()

    async def probe(self, run_id=None, action=None, payload=None):
        if not self.remote_root or not self.host:
            raise ValueError("Set the SSH host and remote LSF run directory before connecting")
        args = [self.remote_python, "-", self.remote_root]
        if run_id is not None:
            args += [run_id, action]
            if payload is not None:
                args += [base64.b64encode(json.dumps(payload).encode()).decode()]
        command = "bash -lc " + shlex.quote(shlex.join(args))
        process = await asyncio.create_subprocess_exec(
            "ssh",
            "-S",
            self.control_path,
            "-o",
            "BatchMode=yes",
            self.host,
            command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(Path(__file__).with_name("lsf_probe.py").read_bytes()),
                timeout=25,
            )
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        try:
            result = json.loads(stdout)
        except ValueError:
            raise RuntimeError(
                "LSF connection unavailable; reconnect the SSH control session"
            ) from None
        if process.returncode or result.get("error"):
            raise RuntimeError(result.get("error", "LSF status probe failed"))
        return result

    async def refresh(self):
        async with self.lock:
            try:
                self.data = await self.probe()
                self.connected, self.error = True, None
                atomic_json(self.root / "catalog.json", self.data)
            except Exception as exc:
                self.connected, self.error = False, str(exc)[:240]

    def catalog(self):
        runs = []
        for run in self.data["runs"]:
            state = run.get("state", {})
            runs.append(
                {
                    k: run[k]
                    for k in ("id", "created_at", "jobs", "active_roles", "queued_roles", "status")
                }
            )
            runs[-1].update(
                phase=state.get("phase", "queued"),
                source_commit=state.get("baseline", {}).get("source_commit"),
                candidate_responses=state.get("counts", {}).get("candidate_selected", 0),
            )
            if not self.connected:
                runs[-1].update(status="unknown", active_roles=[], queued_roles=[])
        runs.sort(key=lambda run: (run["created_at"], run["id"]), reverse=True)
        active = [run for run in runs if run["status"] in ("running", "queued")]
        return {
            "runs": runs,
            "default_run": (active or runs or [{}])[0].get("id"),
            "connected": self.connected,
            "error": self.error,
            "observed_at": self.data["observed_at"],
        }

    def find(self, run_id=None):
        run_id = run_id or self.catalog()["default_run"]
        for run in self.data["runs"]:
            if run["id"] == run_id:
                return run
        raise web.HTTPNotFound(text="Run not found")

    def snapshot(self, run_id=None):
        run = self.find(run_id)
        state = Journal(self.root, run["id"], "live").state
        state.update(copy.deepcopy(run["state"]))
        live = self.connected and run["production_live"]
        research_live = self.connected and "research" in run["active_roles"]
        if not run["state"].get("phase"):
            state.update(
                phase="queued" if run["queued_roles"] else "starting",
                phase_detail=f"A/B {run['jobs'].get('production', {}).get('status', 'pending')}: {state.get('hardware', {}).get('label', 'matching GPUs')}. Both start on the default configuration and continuously serve requests while research runs.",
            )
        state.update(
            run_id=run["id"],
            mode="live"
            if live
            or (research_live and state["phase"] == "research")
            or state["phase"] in ("queued", "starting")
            else "recording",
            recorded_mode="live",
            recent_events=copy.deepcopy(run["events"][-30:]),
            hub={
                "connected": self.connected,
                "error": self.error,
                "production_live": live,
                "research_live": research_live,
                "jobs": run["jobs"],
                "observed_at": self.data["observed_at"],
            },
        )
        if not live:
            state["paused"] = False
        return state


def application(hub, static_dir=None):
    @web.middleware
    async def access(request, handler):
        error = access_error(request, local_only=True)
        if error is not None:
            return error
        try:
            return await handler(request)
        except (ValueError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    app = web.Application(middlewares=[access])

    async def catalog(request):
        return web.json_response(hub.catalog(), headers={"Cache-Control": "no-store"})

    async def state(request):
        snapshot = hub.snapshot(request.query.get("run"))
        headers = {"Cache-Control": "no-store"}
        if request.path == "/api/report":
            headers["Content-Disposition"] = (
                f'attachment; filename="{snapshot["run_id"]}-report.json"'
            )
        return web.json_response(snapshot, headers=headers)

    async def events(request):
        run_id = hub.find(request.query.get("run"))["id"]
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        await response.prepare(request)
        last_id = max((e["id"] for e in hub.find(run_id)["events"]), default=0)
        try:
            while True:
                snapshot = hub.snapshot(run_id)
                await response.write(
                    ("event: snapshot\ndata: " + json.dumps(snapshot) + "\n\n").encode()
                )
                for event in hub.find(run_id)["events"]:
                    if event["id"] <= last_id:
                        continue
                    last_id = event["id"]
                    if snapshot["hub"]["production_live"] and time.time() - event["time"] < 12:
                        await response.write(
                            ("event: update\ndata: " + json.dumps(event) + "\n\n").encode()
                        )
                await asyncio.sleep(1)
        except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
            pass
        return response

    async def control(request):
        run = hub.find(request.query.get("run"))
        action = request.match_info["action"]
        if (
            not hub.connected
            or not run["production_live"]
            or action not in {"pause", "resume", "abort"}
        ):
            return web.json_response(
                {"error": "No verified live controller for this run"}, status=409
            )
        try:
            result = await hub.probe(run["id"], action)
            await hub.refresh()
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=409)

    async def interact(request):
        run = hub.find(request.query.get("run"))
        if not hub.connected or not run["production_live"]:
            return web.json_response(
                {"error": "No verified live controller for this run"}, status=409
            )
        try:
            result = await hub.probe(
                run["id"], request.match_info["action"], await json_object(request)
            )
            await hub.refresh()
            return web.json_response(result)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=409)

    app.router.add_post("/api/{action:chat|review}", interact)
    app.router.add_get("/api/runs", catalog)
    app.router.add_get("/api/state", state)
    app.router.add_get("/api/events", events)
    app.router.add_get("/api/report", state)
    app.router.add_post("/api/control/{action}", control)
    add_dashboard(app, static_dir)
    return app


async def serve_hub(args):
    if not loopback_host(args.host):
        raise ValueError("The run browser must stay on loopback")
    hub = RunHub(
        args.run_dir.resolve(),
        host=args.ssh_host,
        control_path=args.ssh_control,
        remote_root=args.lsf_runs,
        remote_python=args.lsf_python,
    )
    runner = web.AppRunner(application(hub, args.static_dir))
    await runner.setup()
    await web.TCPSite(runner, args.host, args.port).start()
    print(f"LSF run browser: http://{args.host}:{args.port}", flush=True)
    try:
        while True:
            await hub.refresh()
            await asyncio.sleep(3)
    finally:
        await runner.cleanup()
