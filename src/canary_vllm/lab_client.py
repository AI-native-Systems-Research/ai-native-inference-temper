"""Small tool the Codex researcher calls; observations are computed by the supervisor."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["direction", "trial", "document", "experiment", "status", "traces", "replay"],
    )
    p.add_argument("--trace-id")
    p.add_argument(
        "--minutes", type=int, default=30, help="Experiment GPU wall limit, 1–120 minutes"
    )
    p.add_argument("--direction")
    p.add_argument("--hypothesis")
    p.add_argument(
        "--writeup",
        type=Path,
        help="JSON explanation and reproduction instructions for the shared note",
    )
    p.add_argument(
        "--note-id", help="Private outbox ID to repair documentation without repeating measurement"
    )
    p.add_argument("--candidate", help="Directory containing a self-contained launch.sh")
    p.add_argument("--summary", default="{}", help="JSON summary of the configuration/code change")
    args = p.parse_args()
    if args.action in {"direction", "trial", "experiment"} and not (
        args.direction and args.hypothesis
    ):
        p.error("direction and trial require --direction and --hypothesis")
    if args.action in {"trial", "document"} and not args.writeup:
        p.error("trial and document require --writeup")
    if args.action in {"trial", "experiment", "replay"} and not args.candidate:
        p.error("trial and experiment require --candidate")
    body = {
        "trace_id": args.trace_id,
        "minutes": args.minutes,
        "direction": args.direction,
        "hypothesis": args.hypothesis,
        "candidate": args.candidate,
        "summary": json.loads(args.summary),
        "note_id": args.note_id,
        "writeup": json.loads(args.writeup.read_text()) if args.writeup else None,
    }
    request = urllib.request.Request(
        os.environ["CANARY_LAB_URL"] + "/" + args.action,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["CANARY_LAB_TOKEN"],
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=21600) as response:
            print(json.dumps(json.load(response), indent=2))
    except urllib.error.HTTPError as exc:
        raise SystemExit(exc.read().decode()) from None


if __name__ == "__main__":
    main()
