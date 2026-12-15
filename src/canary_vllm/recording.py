"""Compose independently finishing serving and research evidence for the UI."""

from pathlib import Path

from .artifacts import read_json


def load_recording(root: Path) -> dict:
    saved = read_json(root / "report.json") or read_json(root / "state.json")
    if not saved:
        raise RuntimeError("No saved report or state in the run directory")
    state = {**saved, "mode": "recording", "recorded_mode": saved.get("mode"), "paused": False}
    research = read_json(root / "research.json")
    if research:
        state["research"] = research
        state["gpus"] = {
            **state.get("gpus", {}),
            "c": {"label": "Research", **research.get("gpu", {})},
        }
    candidate = read_json(root / "candidate.json")
    if candidate:
        state["candidate"] = candidate
    notes = []
    for path in sorted((root / "notes-outbox").glob("*.json")):
        record = read_json(path)
        if record:
            notes.append(
                {
                    **{k: record[k] for k in ("id", "status", "url", "error") if k in record},
                    "trial": record.get("evidence", {}).get("trial"),
                }
            )
    if notes:
        state["research"] = {**state.get("research", {}), "notes": notes}
    if not state.get("metrics_window") and state.get("metrics"):
        # Older runs did not label their A/A metrics; the recorded gate identifies them.
        gate_path = root / "gates.jsonl"
        if gate_path.exists():
            import json

            gates = [
                json.loads(line) for line in gate_path.read_text().splitlines() if line.strip()
            ]
            if gates and gates[-1].get("phase") == "aa":
                baseline_id = state.get("baseline", {}).get("id")
                state["metrics_window"] = {
                    "phase": "aa",
                    "releases": {"a": baseline_id, "b": baseline_id},
                }
    return state
