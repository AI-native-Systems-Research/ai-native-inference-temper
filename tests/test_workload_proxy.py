import asyncio
import json
import time

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from canary_vllm.workload_proxy import paced_gateway


async def test_pacing_preserves_real_payloads_streams_and_validation_errors():
    received = []
    events = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'

    async def completion(request):
        received.append(
            (time.monotonic(), await request.read(), request.headers.get("X-Canary-User"))
        )
        if json.loads(received[-1][1]).get("overflow"):
            return web.json_response({"error": {"code": "context_length_exceeded"}}, status=400)
        return web.Response(body=events, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completion)
    async with TestServer(app) as upstream:
        async with paced_gateway(
            str(upstream.make_url("")).rstrip("/"), "private", lambda: 20, host="localhost"
        ) as endpoint:
            async with aiohttp.ClientSession() as session:

                async def send(payload):
                    async with session.post(
                        endpoint + "/v1/chat/completions",
                        data=payload,
                        headers={"Authorization": "Bearer private", "X-Canary-User": "cohort"},
                    ) as response:
                        return response.status, await response.read()

                bodies = [b'{"messages":[],"stream":true}', b'{"overflow":true}']
                results = await asyncio.gather(*(send(body) for body in bodies))
                assert results[0] == (200, events)
                assert results[1][0] == 400
                assert json.loads(results[1][1])["error"]["code"] == "context_length_exceeded"
                assert received[1][0] - received[0][0] >= 0.04
                assert sorted(item[1] for item in received) == sorted(bodies)
                assert all(item[2] == "cohort" for item in received)
                async with session.post(endpoint + "/v1/chat/completions", json={}) as response:
                    assert response.status == 401
                assert len(received) == 2


async def test_upstream_connection_failure_is_a_structured_503():
    server = TestServer(web.Application())
    await server.start_server()
    upstream = str(server.make_url("")).rstrip("/")
    await server.close()
    async with paced_gateway(upstream, "private", lambda: 20, host="localhost") as endpoint:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                endpoint + "/v1/chat/completions",
                json={},
                headers={"Authorization": "Bearer private"},
            ) as response:
                assert response.status == 503
                assert (await response.json())["error"]["type"] == "server_error"


async def test_queued_request_rechecks_a_reduced_rate():
    received = []
    rps = 20

    async def completion(request):
        received.append(time.monotonic())
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completion)
    async with TestServer(app) as upstream:
        async with paced_gateway(
            str(upstream.make_url("")).rstrip("/"), "private", lambda: rps, host="localhost"
        ) as endpoint:
            async with aiohttp.ClientSession(
                headers={"Authorization": "Bearer private"}
            ) as session:
                async with session.post(endpoint + "/v1/chat/completions", json={}) as response:
                    assert response.status == 200
                second = asyncio.create_task(
                    session.post(endpoint + "/v1/chat/completions", json={})
                )
                await asyncio.sleep(0.02)
                rps = 5
                async with await second as response:
                    assert response.status == 200
                assert received[1] - received[0] >= 0.18


async def test_sse_first_chunk_arrives_before_upstream_completion():
    finish = asyncio.Event()
    first = b'data: {"choices":[]}\n\n'

    async def completion(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(first)
        await finish.wait()
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completion)
    async with TestServer(app) as upstream:
        async with paced_gateway(
            str(upstream.make_url("")).rstrip("/"), "private", lambda: 20, host="localhost"
        ) as endpoint:
            async with aiohttp.ClientSession(
                headers={"Authorization": "Bearer private"}
            ) as session:
                async with session.post(endpoint + "/v1/chat/completions", json={}) as response:
                    try:
                        async with asyncio.timeout(2):
                            assert await response.content.readuntil(b"\n\n") == first
                    finally:
                        finish.set()
                    assert await response.read() == b"data: [DONE]\n\n"


async def test_workload_queue_rejects_overflow_without_forwarding():
    all_received, finish = asyncio.Event(), asyncio.Event()
    received = 0

    async def completion(request):
        nonlocal received
        received += 1
        if received == 64:
            all_received.set()
        await finish.wait()
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completion)
    async with TestServer(app) as upstream:
        async with paced_gateway(
            str(upstream.make_url("")).rstrip("/"), "private", lambda: 1e6, host="localhost"
        ) as endpoint:
            async with aiohttp.ClientSession(
                headers={"Authorization": "Bearer private"}
            ) as session:
                tasks = [
                    asyncio.create_task(session.post(endpoint + "/v1/chat/completions", json={}))
                    for _ in range(64)
                ]
                try:
                    async with asyncio.timeout(3):
                        await all_received.wait()
                        async with session.post(
                            endpoint + "/v1/chat/completions", json={}
                        ) as response:
                            assert response.status == 503
                        assert received == 64
                finally:
                    finish.set()
                    responses = await asyncio.gather(*tasks)
                    for response in responses:
                        response.release()
