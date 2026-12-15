import asyncio
from types import SimpleNamespace

import pytest

from canary_vllm.artifacts import Journal
from canary_vllm.rollout import Controller


@pytest.mark.parametrize("simulate", [False, True])
async def test_host_stall_reschedules_only_simulation_without_catch_up_bursts(
    tmp_path, monkeypatch, simulate
):
    clock = 100.0
    interrupted = False
    dispatched = []
    journal = Journal(tmp_path, "fixture", "simulated" if simulate else "live")
    policy = SimpleNamespace(traffic_mode="synthetic", live_rps=4, output_tokens=1)

    async def dispatch(*args):
        dispatched.append(clock)
        if len(dispatched) == 4:
            controller.stop.set()

    controller = Controller(
        {}, SimpleNamespace(dispatch=dispatch), journal, None, policy, {}, simulate=simulate
    )

    async def sleep(delay):
        nonlocal clock, interrupted
        await asyncio.sleep(0)
        clock += delay
        if not interrupted:
            clock += 0.75
            interrupted = True
        await asyncio.sleep(0)

    monkeypatch.setattr("canary_vllm.rollout.time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(
        "canary_vllm.rollout.asyncio",
        SimpleNamespace(
            sleep=sleep,
            create_task=asyncio.create_task,
            gather=asyncio.gather,
        ),
    )
    await controller.load()
    events = list(journal.events)
    if simulate:
        assert not controller.abort.is_set()
        assert len(dispatched) >= 4
        assert all(b - a >= 1 / policy.live_rps for a, b in zip(dispatched, dispatched[1:]))
        assert [event["type"] for event in events] == ["simulation_load_rescheduled"]
        assert events[0]["dispatch_lag"] == 0.75
    else:
        assert controller.abort.is_set()
        assert dispatched == []
        assert events[0]["type"] == "load_limit"


async def test_simulation_request_failure_still_aborts(tmp_path):
    journal = Journal(tmp_path, "fixture", "simulated")
    policy = SimpleNamespace(traffic_mode="synthetic", live_rps=4, output_tokens=1)

    async def dispatch(*args):
        controller.stop.set()
        raise RuntimeError("Fixture request failure")

    controller = Controller(
        {}, SimpleNamespace(dispatch=dispatch), journal, None, policy, {}, simulate=True
    )
    await asyncio.wait_for(controller.load(), 2)
    assert controller.abort.is_set()
    assert any(event["type"] == "request_failed" for event in journal.events)
