"""Engine interface for an independently scheduled Kubernetes serving replica."""

import asyncio
import time

import aiohttp


class RemoteEngine:
    remote = True

    def __init__(self, side, endpoint, token, session, on_status):
        self.label, self.device = side, f"remote-{side}"
        self.endpoint, self.token, self.session = endpoint.rstrip("/"), token, session
        self.on_status = on_status
        self.release, self.info = None, {}
        self.status = "offline"
        self.recovery = None
        self.on_recovery = None
        self.lock = asyncio.Lock()

    async def recover(self, release):
        if self.on_recovery:
            await self.on_recovery(release)
        else:
            await self.start(release)

    async def request(self, path, *, payload=None, timeout=15):
        method = "GET" if payload is None else "POST"
        async with self.session.request(
            method,
            self.endpoint + path,
            json=payload,
            headers={"Authorization": "Bearer " + self.token},
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            value = await response.json()
            if response.status != 200:
                raise RuntimeError(
                    value.get("error", f"Serving replica returned {response.status}")
                )
            return value

    async def start(self, release, *, timeout=900):
        if (
            self.recovery
            and not self.recovery.done()
            and self.recovery is not asyncio.current_task()
        ):
            self.recovery.cancel()
            await asyncio.gather(self.recovery, return_exceptions=True)
        async with self.lock:
            self.status = "loading"
            self.on_status(status="loading", target_release=release, release=None)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    async with self.session.get(
                        self.endpoint + "/healthz", timeout=aiohttp.ClientTimeout(total=3)
                    ) as response:
                        if response.status == 200:
                            break
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(2)
            else:
                raise TimeoutError("Serving replica did not start")
            value = await self.request(
                "/engine/start",
                payload={"release": release},
                timeout=max(1, deadline - time.monotonic()),
            )
            self.release, self.info = release, value["info"]
            self.status = "warming"
            self.on_status(status="warming", release=release, target_release=None, **self.info)

    async def stop(self):
        if self.recovery and not self.recovery.done():
            self.recovery.cancel()
            await asyncio.gather(self.recovery, return_exceptions=True)
        async with self.lock:
            self.status = "offline"
            self.release = None
            await self.request("/engine/stop", payload={}, timeout=60)
            self.on_status(status="offline", release=None)

    def mark_ready(self):
        self.status = "ready"

    async def healthy(self):
        try:
            async with self.session.get(
                self.endpoint + "/health", timeout=aiohttp.ClientTimeout(total=3)
            ) as response:
                return response.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def telemetry(self):
        value = await self.request("/engine/info")
        unavailable = value.get("status") != "loading" and (
            not value.get("release") or value.get("status") == "offline"
        )
        if (
            self.release
            and unavailable
            and not self.lock.locked()
            and (not self.recovery or self.recovery.done())
        ):
            self.recovery = asyncio.create_task(self.recover(self.release))

            def completed(task):
                if not task.cancelled():
                    try:
                        task.result()
                    except Exception as error:
                        self.status = "offline"
                        self.on_status(status="offline", error=str(error))

            self.recovery.add_done_callback(completed)
        self.info = value["info"]
        same_release = (
            self.release and value.get("release") and self.release["id"] == value["release"]["id"]
        )
        status = self.status if same_release and value["status"] == "ready" else value["status"]
        if unavailable and self.recovery and not self.recovery.done():
            status = "loading"
        return {**self.info, "status": status, "release": value["release"]}

    async def diagnostics(self):
        return await self.request("/engine/diagnostics")
