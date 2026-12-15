import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from canary_vllm.artifacts import Journal, atomic_json, read_json
from canary_vllm.codex_chat import CodexChat
from canary_vllm.codex_research import ResearchLab
from canary_vllm.config import Policy, ServingConfig, make_release
from canary_vllm.interaction import conversation, message, rejected, review_id
from canary_vllm.rollout import Controller, RolloutStopped


def fixture(root):
    baseline = make_release(
        ServingConfig(),
        {
            "runtime": {"vllm": "simulated"},
            "source_commit": "test",
            "mode": "simulated",
            "gpu_kind": "a100-80gb",
        },
    )
    candidate = make_release(
        ServingConfig(eager=False), {k: v for k, v in baseline.items() if k not in ("id", "config")}
    )
    journal = Journal(root, root.name, "simulated")
    engines = {
        side: SimpleNamespace(
            release=baseline, start=AsyncMock(), healthy=AsyncMock(return_value=True)
        )
        for side in ("a", "b")
    }
    controller = Controller(
        engines, SimpleNamespace(mode="balanced"), journal, None, Policy(), baseline, simulate=True
    )
    controller.guard = AsyncMock()
    controller.accept_candidate(
        {
            "run_id": root.name,
            "round": 1,
            "mode": "simulated",
            "baseline": baseline,
            "release": candidate,
        }
    )
    return controller


@pytest.mark.parametrize("decision", ["approved", "rejected"])
async def test_approval_waits_without_touching_gpus_and_binds_exact_candidate(tmp_path, decision):
    c = fixture(tmp_path)
    with pytest.raises(RolloutStopped, match="not been approved"):
        c.require_approval()
    pending = asyncio.create_task(c.await_approval())
    await asyncio.sleep(0.01)
    assert not pending.done()
    assert all(e.start.await_count == 0 and e.release == c.baseline for e in c.engines.values())
    with pytest.raises(ValueError, match="changed"):
        c.decide({"review_id": "stale", "decision": decision})
    c.decide(
        {
            "review_id": review_id(c.candidate),
            "decision": decision,
            "reason": "Try a different algorithm",
        }
    )
    assert await asyncio.wait_for(pending, 1) == (decision == "approved")
    with pytest.raises(ValueError, match="No candidate"):
        c.decide({"review_id": review_id(c.candidate), "decision": decision})
    if decision == "rejected":
        with pytest.raises(RolloutStopped, match="not been approved"):
            c.require_approval()
        assert rejected(tmp_path, c.candidate)
        assert conversation(tmp_path)[0]["kind"] == "rejection"
    else:
        c.require_approval()
        c.candidate["writeup"] = {"what_changed": "Different content after approval"}
        with pytest.raises(RolloutStopped, match="not been approved"):
            c.require_approval()


@pytest.mark.parametrize("codex_model", [None, "example-provider/gpt-6-astra"])
@pytest.mark.parametrize("resume", [False, True])
async def test_codex_chat_steers_active_turn_and_continues(tmp_path, codex_model, resume):
    # Executable protocol fixture: no model access or GPUs.
    binary = tmp_path / "fake-codex"
    binary.write_text(
        "#!"
        + sys.executable
        + "\n"
        + """
import sys,json,os
from pathlib import Path
if 'generate-json-schema' in sys.argv:
 d=Path(sys.argv[-1]);d.mkdir(parents=True,exist_ok=True)
 (d/'ThreadStartParams.json').write_text(json.dumps({'definitions':{'SandboxMode':{'enum':['danger-full-access']}}}))
 sys.exit(0)
n=0
def send(x): print(json.dumps(x),flush=True)
for line in sys.stdin:
 x=json.loads(line); method=x['method']
 if 'id' not in x: continue
 if method=='initialize': result={}
 elif method in ('thread/start', 'thread/resume'):
  assert method==os.environ['EXPECTED_METHOD']
  assert x['params']['model']==os.environ['EXPECTED_MODEL']
  assert x['params']['sandbox']=='danger-full-access'
  if method=='thread/resume': assert x['params']['threadId']=='research-thread'
  result={'thread':{'id':'research-thread'}}
 elif method=='turn/start':
  n+=1; result={'turn':{'id':str(n)}}
 elif method=='turn/steer':
  assert x['params']['expectedTurnId']==str(n)
  result={}
 else: raise Exception(method)
 send({'id':x['id'],'result':result})
 if method=='turn/start':send({'method':'turn/started','params':{'turn':{'id':str(n)}}})
 if method=='turn/steer':
  send({'method':'item/completed','params':{'turnId':str(n),'item':{'id':'reply','type':'agentMessage','text':'I will profile the real tool calls.' + ' Details.' * 10000}}})
  send({'method':'turn/completed','params':{'turn':{'id':str(n),'status':'completed'}}})
"""
    )
    binary.chmod(0o700)
    lab = ResearchLab(
        tmp_path,
        SimpleNamespace(gpu="a100-80gb"),
        None,
        Policy(),
        {"mode": "live", "source_commit": "test"},
        **({"codex_model": codex_model} if codex_model else {}),
    )
    if resume:
        atomic_json(tmp_path / "codex-thread.json", {"thread_id": "research-thread"})
    expected_model = codex_model or "gpt-6-astra"
    env = {
        "EXPECTED_MODEL": expected_model,
        "EXPECTED_METHOD": "thread/resume" if resume else "thread/start",
    }
    chat = CodexChat(lab)
    task = asyncio.create_task(chat.run(str(binary), env, "Research continuously", continuous=True))
    try:

        async def started():
            while chat.turn != "1":
                await asyncio.sleep(0.01)

        await asyncio.wait_for(started(), 3)
        item = message(tmp_path, "Profile the real tool calls")

        async def continued():
            while chat.turn != "2":
                await asyncio.sleep(0.01)

        await asyncio.wait_for(continued(), 4)
        items = conversation(tmp_path)
        assert next(m for m in items if m["id"] == item["id"])["status"] == "turn_finished"
        assert any(m["role"] == "assistant" and "profile" in m["text"] for m in items)
        assert lab.state["agent_turn"] == 2
        assert read_json(tmp_path / "research.json")["model"] == expected_model
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
