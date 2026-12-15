import json

from canary_vllm.artifacts import atomic_json
from canary_vllm.recording import load_recording


def test_later_research_updates_recording_without_changing_rollout(tmp_path):
    original = {
        "mode": "live",
        "phase": "inconclusive",
        "counts": {"candidate_selected": 0},
        "baseline": {"id": "baseline"},
        "metrics": {"paired": 48},
        "research": {"status": "measuring"},
        "gpus": {"a": {"release": {"id": "baseline"}}},
    }
    atomic_json(tmp_path / "report.json", original)
    (tmp_path / "gates.jsonl").write_text(json.dumps({"phase": "aa"}) + "\n")
    assert load_recording(tmp_path)["research"]["status"] == "measuring"
    atomic_json(
        tmp_path / "research.json",
        {"status": "complete", "trials": [{"index": 1}], "gpu": {"status": "offline"}},
    )
    atomic_json(tmp_path / "candidate.json", {"release": {"id": "candidate"}})
    for i in range(3):
        atomic_json(
            tmp_path / "notes-outbox" / f"{i}.json",
            {
                "id": str(i),
                "status": "published",
                "url": f"https://example.test/{i}",
                "evidence": {"trial": i + 1},
            },
        )
    state = load_recording(tmp_path)
    assert state["research"]["status"] == "complete"
    assert len(state["research"]["notes"]) == 3
    assert state["candidate"]["release"]["id"] == "candidate"
    assert state["phase"] == "inconclusive" and state["counts"]["candidate_selected"] == 0
    assert state["metrics_window"] == {
        "phase": "aa",
        "releases": {"a": "baseline", "b": "baseline"},
    }
    assert state["gpus"]["a"]["release"]["id"] == "baseline"
    assert state["mode"] == "recording" and state["recorded_mode"] == "live"
    assert json.loads((tmp_path / "report.json").read_text()) == original
