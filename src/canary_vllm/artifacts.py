from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import os
import time
from collections import deque
from pathlib import Path

from .config import MODEL, MODEL_LABEL


def atomic_json(path: Path, value: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class RunLock:
    def __init__(self, root: Path, role: str):
        root.mkdir(parents=True, exist_ok=True)
        self.file = (root / f".{role}.lock").open("a")
        fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def close(self):
        self.file.close()


class Journal:
    def __init__(self, root: Path, run_id: str, mode: str = "live"):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.sequence = 0
        self.events: deque = deque(maxlen=1500)
        self.listeners: set[asyncio.Queue] = set()
        self.state = {
            "run_id": run_id,
            "mode": mode,
            "phase": "starting",
            "phase_detail": "Preparing the experiment",
            "exposure": 0,
            "paused": False,
            "updated_at": time.time(),
            "started_at": time.time(),
            "model": MODEL_LABEL,
            "model_id": MODEL,
            "gpus": {},
            "research": {
                "status": "waiting",
                "direction": "Waiting for the research job",
                "trials": [],
            },
            "counts": {
                "requests": 0,
                "candidate_selected": 0,
                "baseline_selected": 0,
                "failures": 0,
            },
            "metrics": None,
            "gate": None,
            "history": [],
            "candidate": None,
            "live_rps": None,
            "validated_rps": None,
            "versions": {},
        }
        self._last_save = 0.0

    def emit(self, kind: str, **data):
        self.sequence += 1
        event = {
            "id": self.sequence,
            "type": kind,
            "time": time.time(),
            "run_id": self.state["run_id"],
            "round": self.state.get("round", 1),
            **data,
        }
        self.events.append(event)
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
        for queue in tuple(self.listeners):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)
        self.save()
        return event

    def save(self, force: bool = False):
        if force or time.monotonic() - self._last_save >= 1:
            self.state["updated_at"] = time.time()
            atomic_json(self.root / "state.json", self.state)
            self._last_save = time.monotonic()

    def snapshot(self) -> dict:
        return copy.deepcopy(
            {**self.state, "last_event_id": self.sequence, "recent_events": list(self.events)[-30:]}
        )

    def phase(self, name: str, detail: str):
        self.state.update(phase=name, phase_detail=detail)
        item = {
            "phase": name,
            "detail": detail,
            "time": time.time(),
            "exposure": self.state["exposure"],
            "round": self.state.get("round", 1),
        }
        self.state["history"].append(item)
        self.emit("phase_changed", **item)
        self.save(True)

    def record(self, name: str, value: object):
        if isinstance(value, dict):
            value = {"round": self.state.get("round", 1), **value}
        with (self.root / f"{name}.jsonl").open("a") as f:
            f.write(json.dumps(value, allow_nan=False) + "\n")
