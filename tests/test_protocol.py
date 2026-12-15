import asyncio

import aiohttp
import pytest
from aiohttp import web

from canary_vllm.artifacts import Journal
from canary_vllm.benchmark import infer, workload
from canary_vllm.config import Policy, ServingConfig, cohort, make_release
from canary_vllm.gateway import Router
from canary_vllm.simulator import SimulatedEngine


@pytest.mark.parametrize(
    "ending,error",
    [(b"data: [DONE]\n\n", None), (b"data: [DONE]\r\n\r\n", None), (b"", "missing [DONE]")],
)
async def test_split_sse_and_usage(ending, error):
    async def handler(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        first = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        await response.write(first[:13])
        await response.write(first[13:])
        await asyncio.sleep(0.02)
        await response.write(b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n')
        await response.write(
            b'data: {"choices":[],"usage":{"completion_tokens":5,"prompt_tokens":3}}\n\n' + ending
        )
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", 0)
    await site.start()
    endpoint = "http://localhost:" + str(site._server.sockets[0].getsockname()[1])
    try:
        async with aiohttp.ClientSession() as session:
            result = await infer(session, endpoint, {})
        assert result["output_tokens"] == 5
        assert result["tpot"] == pytest.approx((result["last"] - result["first"]) / 4)
        assert (error in result["error"]) if error else result["error"] is None
    finally:
        await runner.cleanup()


async def test_shadow_does_not_block_selected_stream(tmp_path):
    async with aiohttp.ClientSession() as session:
        a, b = SimulatedEngine("a"), SimulatedEngine("b")
        fast = make_release(
            ServingConfig(eager=False), {"runtime": {"vllm": "simulated"}, "source_commit": "test"}
        )
        slow = make_release(
            ServingConfig(), {"runtime": {"vllm": "simulated"}, "source_commit": "test"}
        )
        await a.start(fast)
        await b.start(slow)
        journal = Journal(tmp_path, "test", "simulated")
        router = Router({"a": a, "b": b}, session, journal, Policy())
        router.mode = "mirror"
        try:
            payload, stratum = workload(0, tokens=40)
            result = await router.dispatch(payload, "u", stratum)
            assert result["error"] is None
            assert router.inflight["b"] == 1
            assert len(router.pairs) == 0
            await router.drain()
            assert len(router.pairs) == 1
            assert router.pairs[0]["a"]["request_id"] == router.pairs[0]["b"]["request_id"]
        finally:
            await a.stop()
            await b.stop()


def test_cohorts_stable_and_exposure_monotone():
    users = [f"user-{i}" for i in range(1000)]
    groups = [
        {u for u in users if cohort(u, "experiment") < pct * 100} for pct in (1, 5, 25, 50, 100)
    ]
    assert all(a <= b for a, b in zip(groups, groups[1:]))
    assert len(groups[-1]) == 1000
    assert cohort("fixed", "exp") == cohort("fixed", "exp")


async def test_failed_candidate_falls_back_before_content_but_keeps_failed_evidence(tmp_path):
    async with aiohttp.ClientSession() as session:
        a, b = SimulatedEngine("a"), SimulatedEngine("b")
        release = make_release(
            ServingConfig(), {"runtime": {"vllm": "simulated"}, "source_commit": "test"}
        )
        await a.start(release)
        await b.start(release)
        b.fail = True
        journal = Journal(tmp_path, "fallback-test", "simulated")
        router = Router({"a": a, "b": b}, session, journal, Policy())
        router.mode, router.exposure = "mirror", 100
        packets = []

        async def sink(raw, packet):
            packets.append(packet)

        try:
            payload, stratum = workload(0, tokens=4)
            result = await router.dispatch(payload, "u", stratum, sink)
            await router.drain()
            assert result["error"] is None and packets
            assert router.pairs[0]["b"]["error"] is not None
            assert journal.state["counts"]["fallbacks"] == 1
            assert journal.state["counts"]["failures"] == 1
        finally:
            await a.stop()
            await b.stop()
