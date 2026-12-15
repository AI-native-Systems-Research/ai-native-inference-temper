import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from canary_vllm.api import application
from canary_vllm.artifacts import Journal


async def test_readiness_tracks_available_replicas_through_replacement(tmp_path):
    journal = Journal(tmp_path, "readiness", "live")
    engines = {
        side: SimpleNamespace(release=None, healthy=AsyncMock(return_value=True))
        for side in ("a", "b")
    }
    router = SimpleNamespace(engines=engines)
    async with TestClient(TestServer(application(journal, router))) as client:
        assert (await client.get("/healthz")).status == 200
        assert (await client.get("/readyz")).status == 503
        journal.state["serving"] = True
        engines["a"].release = {"id": "baseline"}
        assert (await client.get("/readyz")).status == 200
        engines["b"].release = {"id": "candidate"}
        engines["a"].release = None
        assert (await client.get("/readyz")).status == 200
        engines["b"].release = None
        assert (await client.get("/readyz")).status == 503


async def test_readiness_checks_live_health_with_stale_release_metadata(tmp_path):
    journal = Journal(tmp_path, "lost-replicas", "live")
    journal.state["serving"] = True
    engines = {
        side: SimpleNamespace(release={"id": "baseline"}, healthy=AsyncMock(return_value=False))
        for side in ("a", "b")
    }
    async with TestClient(
        TestServer(application(journal, SimpleNamespace(engines=engines)))
    ) as client:
        assert (await client.get("/readyz")).status == 503
        engines["b"].healthy.return_value = True
        assert (await client.get("/readyz")).status == 200


async def test_recording_is_live_but_not_ready_to_serve(tmp_path):
    journal = Journal(tmp_path, "recording", "recording")
    journal.state["serving"] = True
    async with TestClient(TestServer(application(journal))) as client:
        assert (await client.get("/healthz")).status == 200
        assert (await client.get("/readyz")).status == 503


@pytest.mark.parametrize("one_healthy, expected", [(True, 200), (False, 503)])
async def test_readiness_is_bounded_when_a_replica_times_out(tmp_path, one_healthy, expected):
    async def stalled():
        await asyncio.sleep(10)

    journal = Journal(tmp_path, "health-timeout", "live")
    journal.state["serving"] = True
    engines = {
        "a": SimpleNamespace(release={"id": "baseline"}, healthy=stalled),
        "b": SimpleNamespace(
            release={"id": "baseline"},
            healthy=AsyncMock(return_value=True) if one_healthy else stalled,
        ),
    }
    async with TestClient(
        TestServer(application(journal, SimpleNamespace(engines=engines)))
    ) as client:
        async with asyncio.timeout(3):
            assert (await client.get("/readyz")).status == expected
