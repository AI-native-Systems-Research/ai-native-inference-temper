"""OpenAI-compatible inference endpoint and streamed response handling."""

from __future__ import annotations

import json

from aiohttp import web

from .benchmark import generated_delta, inference_payload
from .web_support import json_object


def register_inference_routes(app, journal, router, recorder=None):
    async def completion(request):
        if router is None:
            return web.json_response({"error": "No live gateway in recording mode"}, status=503)
        raw_body = await request.read()
        payload = await json_object(request)
        if payload.get("model") != journal.state["model_id"]:
            raise ValueError("Use the configured model")
        budget = payload.get("max_tokens", payload.get("max_completion_tokens", 4096))
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or not 1 <= budget <= 4096
            or not isinstance(payload.get("messages"), list)
        ):
            raise ValueError("Invalid messages or token budget")
        if not journal.state.get("serving"):
            return web.json_response({"error": "Serving engines are not ready yet"}, status=503)
        sequence = recorder.append(request, raw_body) if recorder else None
        streaming = payload.get("stream", False)
        payload = inference_payload(payload)
        user = request.headers.get("X-Canary-User", "anonymous")[:128]
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        buffer = []
        packets = []
        sent_content = False

        async def sink(raw, packet):
            nonlocal sent_content
            if not streaming:
                packets.append(packet)
                return
            if not sent_content:
                buffer.append(raw)
                if not generated_delta(packet):
                    return
                await response.prepare(request)
                sent_content = True
                for saved in buffer:
                    await response.write(saved)
                buffer.clear()
            else:
                await response.write(raw)

        try:
            result = await router.dispatch(
                payload,
                user,
                "coding" if recorder else "external",
                sink,
                **(
                    {"request_id": f"trace-{sequence}"}
                    if recorder and getattr(recorder, "link_outcomes", False)
                    else {}
                ),
            )
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=503)
        if not streaming and not result["error"]:
            from .streaming import completion_from_packets

            return web.json_response(completion_from_packets(packets))
        if result["error"] and not sent_content:
            upstream_error = result.get("upstream_error")
            if (
                result.get("upstream_status") == 400
                and isinstance(upstream_error, dict)
                and upstream_error.get("code") == "context_length_exceeded"
            ):
                return web.json_response({"error": upstream_error}, status=400)
            return web.json_response({"error": result["error"]}, status=502)
        if not sent_content:
            return web.json_response({"error": "No response content"}, status=502)
        if result["error"]:
            await response.write(
                ("data: " + json.dumps({"error": result["error"]}) + "\n\n").encode()
            )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    app.router.add_post("/v1/chat/completions", completion)
