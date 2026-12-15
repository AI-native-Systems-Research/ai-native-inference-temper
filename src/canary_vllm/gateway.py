from __future__ import annotations

import asyncio
import time
import uuid
from collections import Counter, deque

from .benchmark import generated_delta, infer
from .config import cohort


class Router:
    def __init__(self, engines, session, journal, policy):
        self.engines, self.session, self.journal, self.policy = engines, session, journal, policy
        self.mode = "a_only"
        self.exposure = 0
        self.inflight = Counter()
        self.pairs = deque(maxlen=20000)
        self.tasks: set[asyncio.Task] = set()
        self.accepting = True
        self.arrivals = deque()
        self.started_at = time.monotonic()

    def observed_rps(self, window=10):
        now = time.monotonic()
        while self.arrivals and self.arrivals[0] < now - window:
            self.arrivals.popleft()
        return len(self.arrivals) / max(1, min(window, now - self.started_at))

    def selected(self, user: str) -> str:
        bucket = cohort(user, self.journal.state["run_id"])
        if self.mode == "b_only":
            return "b"
        if self.mode == "balanced":
            return "a" if bucket % 2 == 0 else "b"
        if self.mode == "mirror":
            return "b" if bucket < self.exposure * 100 else "a"
        return "a"

    async def dispatch(self, payload: dict, user: str, stratum: str, sink=None, request_id=None):
        if not self.accepting:
            raise RuntimeError("Gateway is not accepting requests")
        self.arrivals.append(time.monotonic())
        selected = self.selected(user)
        sides = ("a", "b") if self.mode == "mirror" else (selected,)
        phase = self.journal.state["phase"]
        round_id = self.journal.state.get("round", 1)
        baseline_id = (self.journal.state.get("baseline") or {}).get("id")
        exposure = self.exposure
        request_id = request_id or uuid.uuid4().hex[:12]
        releases = {s: self.engines[s].release for s in sides}
        if any(not r for r in releases.values()):
            raise RuntimeError("Requested engine is not loaded")
        if any(self.inflight[s] >= 64 for s in sides):
            self.journal.state["counts"]["failures"] += 1
            self.journal.emit(
                "request_rejected",
                request_id=request_id,
                reason="In-flight limit reached",
                phase=phase,
            )
            raise RuntimeError("In-flight limit reached")
        counts = self.journal.state["counts"]
        counts["requests"] += 1
        candidate = self.journal.state.get("candidate")
        is_candidate = candidate and releases[selected]["id"] == candidate["release"]["id"]
        counts["candidate_selected" if is_candidate else "baseline_selected"] += 1
        self.journal.emit(
            "request_dispatched",
            request_id=request_id,
            sides=list(sides),
            selected=selected,
            phase=phase,
            exposure=exposure,
            stratum=stratum,
            releases={s: r["id"] for s, r in releases.items()},
        )
        fallback_packets = []
        fallback_bytes = 0

        async def side_request(side, output_sink, response_selected=None):
            first = True
            prefix_packets = []
            response_selected = side == selected if response_selected is None else response_selected

            async def packet(raw, data):
                nonlocal first, fallback_bytes
                content = generated_delta(data)
                if side == "a" and selected == "b" and len(sides) == 2:
                    fallback_bytes += len(raw)
                    if fallback_bytes <= 4 * 1024 * 1024:
                        fallback_packets.append((raw, data))
                if first and content:
                    first = False
                    self.journal.emit(
                        "first_token", request_id=request_id, gpu=side, selected=response_selected
                    )
                if output_sink:
                    if first:
                        prefix_packets.append((raw, data))
                    else:
                        for saved_raw, saved_data in prefix_packets:
                            await output_sink(saved_raw, saved_data)
                        prefix_packets.clear()
                        await output_sink(raw, data)

            try:
                result = await infer(
                    self.session,
                    self.engines[side].endpoint,
                    payload,
                    request_id,
                    stratum,
                    packet,
                    timeout=self.policy.request_timeout,
                )
                self.journal.emit(
                    "request_finished",
                    request_id=request_id,
                    gpu=side,
                    selected=response_selected,
                    error=result["error"],
                    tpot=result["tpot"],
                    ttft=result["ttft"],
                    output_tokens=result["output_tokens"],
                )
                return result
            finally:
                self.inflight[side] -= 1

        for side in sides:
            self.inflight[side] += 1

        async def balanced_request():
            result = await side_request(selected, sink)
            peer = "b" if selected == "a" else "a"
            peer_release = self.engines[peer].release
            if (
                self.mode not in ("balanced", peer + "_only")
                or not result["error"]
                or result["first"] is not None
                or result["error"].startswith("RuntimeError: HTTP 4")
                or not peer_release
                or peer_release["id"] != releases[selected]["id"]
                or self.inflight[peer] >= 64
            ):
                return result
            self.inflight[peer] += 1
            self.journal.emit(
                "request_failover",
                request_id=request_id,
                from_gpu=selected,
                to_gpu=peer,
                reason=result["error"],
            )
            self.journal.emit(
                "request_dispatched",
                request_id=request_id,
                sides=[peer],
                selected=peer,
                phase=phase,
                exposure=exposure,
                stratum=stratum,
                releases={peer: peer_release["id"]},
                retry=True,
            )
            retry = await side_request(peer, sink, response_selected=True)
            counts["failover_attempts"] = counts.get("failover_attempts", 0) + 1
            if not retry["error"]:
                counts["fallbacks"] = counts.get("fallbacks", 0) + 1
            return {
                **retry,
                "start": result["start"],
                "latency": retry["end"] - result["start"],
                "ttft": retry["first"] - result["start"] if retry["first"] is not None else None,
                "response_gpu": peer,
                "failover_attempts": [{"gpu": selected, **result}, {"gpu": peer, **retry}],
            }

        futures = {
            s: asyncio.create_task(
                balanced_request()
                if self.mode == "balanced"
                else side_request(s, sink if s == selected else None)
            )
            for s in sides
        }

        async def collect():
            results = dict(zip(sides, await asyncio.gather(*(futures[s] for s in sides))))
            record = {
                "request_id": request_id,
                "user_id": user,
                "phase": phase,
                "round": round_id,
                "baseline_release_id": baseline_id,
                "exposure": exposure,
                "selected": selected,
                "releases": {s: r["id"] for s, r in releases.items()},
                **results,
            }
            self.journal.record("requests", record)
            if any(r["error"] for r in results.values()):
                counts["failures"] += 1
            if len(results) == 2:
                self.pairs.append(record)
            self.journal.save()

        collector = asyncio.create_task(collect())
        self.tasks.add(collector)
        collector.add_done_callback(self.tasks.discard)
        # Deliberately do not await the shadow collector on the user's response path.
        result = await futures[selected]
        if result["error"] and result["first"] is None and selected == "b" and "a" in futures:
            baseline_result = await futures["a"]
            if not baseline_result["error"] and fallback_bytes <= 4 * 1024 * 1024:
                if sink:
                    for raw, packet in fallback_packets:
                        await sink(raw, packet)
                counts["fallbacks"] = counts.get("fallbacks", 0) + 1
                self.journal.emit(
                    "response_fallback",
                    request_id=request_id,
                    from_gpu="b",
                    to_gpu="a",
                    reason=result["error"],
                )
                return baseline_result
        return result

    def phase_pairs(self, phase):
        return [
            p
            for p in self.pairs
            if p["phase"] == phase and p.get("round", 1) == self.journal.state.get("round", 1)
        ]

    async def drain(self, side=None, timeout=None):
        timeout = self.policy.request_timeout + 5 if timeout is None else timeout
        deadline = time.monotonic() + timeout
        while self.inflight[side] if side else sum(self.inflight.values()):
            if time.monotonic() >= deadline:
                raise TimeoutError("Could not drain active streams before replacing the engine")
            await asyncio.sleep(0.1)
        if self.tasks and side is None:
            await asyncio.gather(*tuple(self.tasks))
