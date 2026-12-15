"""Exercise human decisions through the actual local demo HTTP server."""

import asyncio
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

import aiohttp


async def test_reject_then_two_deployments_keep_serving_and_propose_again(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            dict(
                traffic_mode="synthetic",
                live_rps=24,
                output_tokens=12,
                min_pairs=32,
                stage_pairs=24,
                min_seconds=0.2,
                stage_seconds=0.2,
                min_stratum=4,
                warmup_seconds=0.1,
                aa_pairs=16,
                aa_warmup_pairs=16,
                aa_warmup_seconds=0.2,
                aa_confirmation_pairs=32,
                aa_confirmation_seconds=0.2,
                aa_hold_seconds=1,
                aa_max_difference=0.3,
                max_regression=0.6,
                bootstrap_draws=100,
                request_timeout=5,
                stage_timeout=10,
            )
        )
    )
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    root = tmp_path / "simulation"
    with (tmp_path / "server.log").open("w") as log:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "canary_vllm.cli",
            "simulate",
            "--run-dir",
            str(root),
            "--port",
            str(port),
            "--policy",
            str(policy),
            "--loop",
            "--keep-serving",
            cwd=repo,
            env={**os.environ, "PYTHONPATH": str(repo / "src")},
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            async with aiohttp.ClientSession() as session:
                url = f"http://localhost:{port}"
                serving_started = False

                async def wait_review(round_id, *, previous=None):
                    nonlocal serving_started
                    deadline = time.monotonic() + 70
                    last = {}
                    while time.monotonic() < deadline:
                        assert process.returncode is None, (tmp_path / "server.log").read_text()
                        try:
                            async with session.get(url + "/api/state") as response:
                                last = await response.json()
                        except aiohttp.ClientError:
                            await asyncio.sleep(0.1)
                            continue
                        assert last["phase"] not in (
                            "failed",
                            "aborted",
                            "inconclusive",
                            "baseline_unresolved",
                        ), last.get("phase_detail")
                        if serving_started:
                            assert last["serving"] and last["counts"]["failures"] == 0
                            assert any(last["gpus"][side].get("release") for side in ("a", "b"))
                        serving_started |= bool(last.get("serving"))
                        review = last.get("review") or {}
                        if (
                            last["round"] == round_id
                            and review.get("status") == "pending"
                            and review["id"] != previous
                        ):
                            return last
                        await asyncio.sleep(0.1)
                    raise AssertionError(
                        f"Demo did not offer another candidate: {last.get('phase_detail')} / {last.get('research')}"
                    )

                async def decide(state, decision):
                    async with session.post(
                        url + "/api/review",
                        json={"review_id": state["review"]["id"], "decision": decision},
                    ) as response:
                        assert response.status == 200, await response.text()

                first = await wait_review(1)
                baseline = first["baseline"]["id"]
                await decide(first, "rejected")
                second = await wait_review(1, previous=first["review"]["id"])
                assert second["baseline"]["id"] == baseline
                assert second["candidate"]["direction"] != first["candidate"]["direction"]
                assert second["counts"]["candidate_selected"] == 0
                assert all(second["gpus"][side]["release"]["id"] == baseline for side in ("a", "b"))
                await decide(second, "approved")
                third = await wait_review(2)
                winner = second["candidate"]["release"]["id"]
                assert third["baseline"]["id"] == third["candidate"]["baseline"]["id"] == winner
                assert all(third["gpus"][side]["release"]["id"] == winner for side in ("a", "b"))
                assert third["candidate"]["direction"] != first["candidate"]["direction"]
                assert third["counts"]["candidate_selected"] > 0
                assert third["counts"]["requests"] > second["counts"]["requests"]
                await decide(third, "approved")
                fourth = await wait_review(3)
                assert fourth["baseline"]["id"] == third["candidate"]["release"]["id"]
                assert len(fourth["completed_rounds"]) == 2
                for round_id in (1, 2):
                    report = json.loads(
                        (root / "rounds" / f"{round_id:04d}" / "report.json").read_text()
                    )
                    assert report["phase"] == "complete"
                phases = {
                    event.get("phase")
                    for event in map(json.loads, (root / "events.jsonl").read_text().splitlines())
                }
                assert {
                    "shadow",
                    "canary_1",
                    "canary_5",
                    "canary_25",
                    "canary_50",
                    "canary_100",
                    "replacing",
                    "verifying",
                    "complete",
                } <= phases
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(process.wait(), 15)
                except asyncio.TimeoutError:
                    os.killpg(process.pid, signal.SIGKILL)
                    await process.wait()
