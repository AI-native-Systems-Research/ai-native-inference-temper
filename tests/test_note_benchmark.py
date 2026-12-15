import json
import sys
import types

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from test_context_errors import PROMPT_ONLY_MESSAGE, SUCCESS

from canary_vllm.config import MODEL
from canary_vllm.note_benchmark import standalone_benchmark


@pytest.mark.parametrize("status", [200, 400])
async def test_published_benchmark_executes_without_repository_imports(monkeypatch, status):
    module = types.ModuleType("standalone_note_benchmark")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = standalone_benchmark(MODEL)
    assert "canary_vllm" not in source
    exec(compile(source, "note-benchmark.py", "exec"), module.__dict__)

    async def upstream(request):
        if status == 400:
            return web.json_response(
                {"error": {"type": "BadRequestError", "message": PROMPT_ONLY_MESSAGE, "code": 400}},
                status=400,
            )
        return web.Response(
            text="".join("data: " + json.dumps(p) + "\n\n" for p in SUCCESS) + "data: [DONE]\n\n",
            content_type="text/event-stream",
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", upstream)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        result = await module.infer(
            session,
            str(server.make_url("")).rstrip("/"),
            {"model": MODEL, "messages": [{"role": "user", "content": "test"}]},
        )
    if status == 200:
        assert result["error"] is None and result["output_tokens"] == 2
    else:
        assert result["upstream_error"]["code"] == "context_length_exceeded"
