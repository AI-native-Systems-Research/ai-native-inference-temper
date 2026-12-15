"""Portable, topic-based research notes with supervisor-owned measurements."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path, PurePosixPath

from .bundles import verified_bundle
from .config import ServingConfig
from .note_benchmark import standalone_benchmark


def fence(text, language=""):
    delimiter = "`" * max(3, max((len(m.group()) + 1 for m in re.finditer(r"`+", text)), default=3))
    return f"{delimiter}{language}\n{text.rstrip()}\n{delimiter}\n"


def validate_writeup(value):
    fields = ("slug", "title", "what_changed", "why_it_worked", "how_it_works", "limitations")
    if not isinstance(value, dict) or any(
        not isinstance(value.get(k), str) or not value[k].strip() for k in fields
    ):
        raise ValueError(
            "Writeup needs slug, title, what_changed, why_it_worked, how_it_works and limitations"
        )
    if (
        not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+){1,15}", value["slug"])
        or len(value["slug"]) > 120
    ):
        raise ValueError(
            "Use a descriptive lowercase topic slug with hyphens, without a date or run ID"
        )
    return value


def source_files(root, evidence, writeup, *, prefix="candidate"):
    release = evidence["release"]
    files = {}
    binary = []
    if release.get("bundle_sha256"):
        directory = verified_bundle(root, release["bundle_sha256"])
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.name in {"RESEARCH.md", "README.md"}:
                continue
            name = prefix + "/" + path.relative_to(directory).as_posix()
            if path.stat().st_size > 256_000:
                binary.append(name)
                continue
            try:
                content = path.read_text()
                if "\x00" in content:
                    raise UnicodeError()
                files[name] = content
            except UnicodeError:
                binary.append(name)
    else:
        files[prefix + "/launch.sh"] = launcher(ServingConfig(**release["config"]))
    extras = writeup.get("source_files", {})
    for name, content in extras.items():
        if prefix != "candidate" and name.startswith("candidate/"):
            name = prefix + name[len("candidate") :]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Every source file must contain complete text")
        if name in files and files[name] != content:
            raise ValueError(f"Documented source differs from the measured source: {name}")
        files[name] = content
    for name in files:
        if (
            not name.startswith(prefix + "/")
            or ".." in PurePosixPath(name).parts
            or not re.fullmatch(r"[a-zA-Z0-9_./=,+()-]+", name)
        ):
            raise ValueError("Source filenames must be safe relative paths under candidate/")
    if binary and not (extras and writeup.get("build_commands")):
        raise ValueError(
            "Binary/large artifacts need complete inline source_files and build_commands: "
            + ", ".join(binary)
        )
    if prefix + "/launch.sh" not in files:
        raise ValueError("A complete candidate/launch.sh is required")
    if sum(len(s) for s in files.values()) > 2_000_000:
        raise ValueError(
            "Split this optimization into a reviewable note with at most 2 MB of source"
        )
    return files


def launcher(config):
    return (
        '#!/usr/bin/env bash\nset -euo pipefail\ncd "$CANARY_RELEASE_DIR"\n'
        + 'exec "$CANARY_PYTHON" -m vllm.entrypoints.openai.api_server \\\n  --model "$CANARY_MODEL_PATH" --served-model-name "$CANARY_SERVED_MODEL" \\\n  --host localhost --port "$CANARY_PORT" '
        + shlex.join(config.flags())
        + "\n"
    )


def render_note(root: Path, evidence: dict):
    writeup = validate_writeup(evidence.get("writeup"))
    files = source_files(root, evidence, writeup)
    baseline_writeup = {
        **evidence.get("baseline_writeup", {}),
        "build_commands": writeup.get("baseline_build_commands"),
    }
    baseline_files = source_files(
        root, {"release": evidence["baseline_release"]}, baseline_writeup, prefix="baseline"
    )
    release = evidence["release"]
    measured = evidence.get("measurement", {})
    replayed = bool(measured.get("trace_id"))
    if not measured.get("warmup_description"):
        raise ValueError("Record the actual measurement warm-up protocol")
    sections = [
        f"# {writeup['title']}\n",
        "## What we changed\n\n" + writeup["what_changed"],
        "## Why it worked\n\n" + writeup["why_it_worked"],
        "## How it works\n\n" + writeup["how_it_works"],
        "## Measured speedup\n",
    ]
    for index, round_ in enumerate(evidence["rounds"], 1):
        a, b = round_["baseline"], round_["candidate"]
        ratio = b["e2e_tps"] / a["e2e_tps"]
        sections.append(
            f"### Comparison {index}\n\n**{ratio:.3f}× E2E token speed (+{(ratio - 1) * 100:.1f}%).**\n\n"
            "| Metric | Baseline | Candidate |\n|---|---:|---:|\n"
            + "\n".join(
                f"| {label} | {a[key]:.3f} | {b[key]:.3f} |"
                for label, key in (
                    ("E2E tokens/s", "e2e_tps"),
                    ("p95 TPOT (ms)", "p95_tpot_ms"),
                    ("p95 TTFT (ms)", "p95_ttft_ms"),
                    ("p95 E2E latency (ms)", "p95_e2e_ms"),
                    ("Aggregate output tokens/s", "output_tps"),
                    ("Successful requests", "successful"),
                    ("Failed requests", "errors"),
                )
            )
        )
    sections.append(
        "E2E TPS = completed output tokens / summed request end-to-end latency. Timing starts at dispatch and includes queueing, prefill, decode and stream completion. This measures request-level effective token speed, not server capacity. Speedup = candidate E2E TPS / baseline E2E TPS; percent gain = (speedup − 1) × 100. TPOT uses the interval between first and last content divided by output tokens minus one. Token counts come from the server's usage records. Percentiles use linear interpolation.\n\n"
        "Aggregate output TPS divides the same tokens by wall-clock measurement duration. At a fixed low arrival rate, it is limited by offered traffic and the final request drain; a large latency improvement need not produce a large aggregate TPS change.\n\n"
        + (
            "Both comparisons replayed the same immutable recorded request window; the second reversed baseline/candidate order. "
            if replayed
            else "The first comparison measured baseline then candidate; the second used fresh prompts and reversed that order. "
        )
        + "Gains are relative to the stated baseline, not cumulative. Repetition alone does not establish statistical significance.\n\n"
        f"Workload: {evidence['workload']}. {measured['warmup_description']}\n\n"
        f"GPU: {evidence['gpu'].get('name', 'A100')}; one GPU per server. Model: `{release['model']}`, revision `{release['snapshot']}`. Model weights and requested output lengths were unchanged.\n\n"
        "Measured runtime:\n\n" + fence(json.dumps(release["runtime"], indent=2), "json")
    )
    sections.append("## What this result establishes\n\n" + writeup["limitations"])
    if evidence.get("correctness"):
        sections.append(
            "Supervisor-observed literal correctness checks (limited smoke coverage):\n\n"
            "| Comparison | Baseline passed | Candidate passed | Identical response texts |\n|---|---:|---:|---:|\n"
            + "\n".join(
                f"| {i + 1} | {sum(bool(c['pass']) for c in check['baseline'])}/{len(check['baseline'])} | "
                f"{sum(bool(c['pass']) for c in check['candidate'])}/{len(check['candidate'])} | "
                f"{sum(a['text'] == b['text'] for a, b in zip(check['baseline'], check['candidate']))}/{len(check['baseline'])} |"
                for i, check in enumerate(evidence["correctness"])
            )
        )
    sections.append(
        "## Reproduce from this note\n\nAll custom code and configuration are included below. No experiment checkout or saved artifact is required. Use a Linux machine with a compatible NVIDIA driver and one allocated GPU matching the measured hardware above. Keep the scheduler's GPU binding; on an unmanaged machine set `CUDA_VISIBLE_DEVICES` to the one GPU you own. Other models, runtimes and traffic mixes need new measurements.\n\n"
        "Create a fresh directory and Python environment, then install the measured versions and download the pinned public model (or use an existing identical snapshot):\n\n"
        + fence(
            "python3.12 -m venv .venv\nsource .venv/bin/activate\npython -m pip install "
            + shlex.join(
                [
                    f"{key}=={value}"
                    for key, value in release["runtime"].items()
                    if key in {"vllm", "torch", "transformers", "aiohttp", "numpy"}
                ]
            )
            + (" 'numpy>=2.3,<3'" if "numpy" not in release["runtime"] else "")
            + "\n"
            + "python - <<'PY'\nfrom huggingface_hub import snapshot_download\nsnapshot_download("
            + repr(release["model"])
            + ",\n                  revision="
            + repr(release["snapshot"])
            + ", local_dir='model')\nPY"
            + "\nmkdir -p baseline candidate\n",
            "bash",
        )
    )
    if writeup.get("build_commands"):
        sections.append(
            "After saving the source files below, build the candidate with:\n\n"
            + fence(writeup["build_commands"], "bash")
        )
    if writeup.get("baseline_build_commands"):
        sections.append(
            "Build the baseline from its included sources with:\n\n"
            + fence(writeup["baseline_build_commands"], "bash")
        )
    sections.append(
        "Save each following block under its indicated filename, creating parent directories as necessary. The benchmark supplies all `CANARY_*` variables used by the launchers."
    )
    for name, content in {**baseline_files, **files}.items():
        language = {
            ".sh": "bash",
            ".py": "python",
            ".json": "json",
            ".cu": "cuda",
            ".cpp": "cpp",
        }.get(Path(name).suffix, "text")
        sections.append(f"### `{name}`\n\n" + fence(content, language))
    if replayed:
        sections.append(
            "### Reproduction scope\n\nAll changed code is included in this note. The private recorded request bodies are not published. The self-contained driver below exercises the implementation with generated smoke traffic; it does not reproduce the recorded-workload speedup or establish coding task solve rate. New real coding traffic must be captured and measured to confirm that result independently."
        )
    sections.append(
        "### `benchmark.py`\n\nThis complete driver starts one server at a time, waits for readiness, warms each of the four phases for at least 180 seconds, checks four literal responses, then measures 48 requests per phase. Warm-up samples are excluded. It saves observations and server logs in the working directory. Run it inside a GPU allocation with enough time for compilation, four warm-ups and measurement.\n\n"
        + fence(standalone_benchmark(release["model"]), "python")
    )
    sections.append(
        "### Execute\n\n"
        + fence(
            f"python benchmark.py --model-path ./model --rps {measured.get('rps', 0.8)} --tokens {measured.get('tokens', 96)} --offset {measured.get('offset', 1000)} --warmup-seconds 180",
            "bash",
        )
        + "\nReview request failures, correctness text and latency distributions alongside speedup. Validate on the intended production hardware and traffic before rollout."
    )
    document = "\n\n".join(sections) + "\n"
    # Keep run-specific provenance in the private outbox, never in the shared note.
    forbidden = [evidence.get("run_id"), release.get("bundle_sha256"), release.get("source_commit")]
    if any(value and len(value) >= 8 and value in document for value in forbidden) or re.search(
        r"/(?:Users|home|u)/[^/\s]+/", document
    ):
        raise ValueError(
            "Remove run IDs, private paths and saved-artifact references from the writeup/source"
        )
    return f"breakthroughs/{writeup['slug']}.md", document
