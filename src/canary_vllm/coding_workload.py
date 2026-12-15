"""Real OpenCode sessions on pinned SWE-bench tasks, with official patch grading."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from .artifacts import atomic_json, read_json
from .config import MODEL
from .task_runtimes import DockerTasks, KubernetesTasks
from .workload_proxy import paced_gateway

DATASET = "princeton-nlp/SWE-bench_Verified"
DATASET_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
OPENCODE_VERSION = "1.18.35"


def opencode_config(endpoint, token, cohort):
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": "canary/" + MODEL,
        "small_model": "canary/" + MODEL,
        "enabled_providers": ["canary"],
        "share": "disabled",
        "autoupdate": False,
        "tool_output": {"max_lines": 100, "max_bytes": 4096},
        "compaction": {"auto": True, "reserved": 4096},
        "permission": {"*": "allow", "external_directory": "deny"},
        "provider": {
            "canary": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Canary Gemma",
                "options": {
                    "baseURL": endpoint.rstrip("/") + "/v1",
                    "apiKey": token,
                    "headers": {"X-Canary-User": cohort},
                },
                "models": {
                    MODEL: {
                        "name": "Gemma 4 26B A4B",
                        "tool_call": True,
                        "limit": {"context": 16384, "input": 12288, "output": 4096},
                    }
                },
            }
        },
    }


def prepare(directory, *, limit=4, instance_ids=None, opencode_binary=None, runtime="docker"):
    from datasets import load_dataset
    from swebench.harness.test_spec.test_spec import make_test_spec

    if directory.exists():
        raise ValueError("Use a new benchmark manifest directory")
    if not opencode_binary or not opencode_binary.is_file():
        raise ValueError("prepare requires the pinned Linux --opencode-binary")
    version = subprocess.check_output(
        [str(opencode_binary.resolve()), "--version"], text=True
    ).strip()
    if version != OPENCODE_VERSION:
        raise ValueError("Expected OpenCode " + OPENCODE_VERSION)
    client = None
    if runtime == "docker":
        import docker

        client = docker.from_env()
        client.ping()
    dataset = load_dataset(DATASET, revision=DATASET_REVISION, split="test")
    selected = [
        dict(row) for row in dataset if not instance_ids or row["instance_id"] in instance_ids
    ]
    selected.sort(key=lambda row: row["instance_id"])
    selected = selected[:limit]
    if not selected or instance_ids and set(instance_ids) != {r["instance_id"] for r in selected}:
        raise ValueError("Benchmark instance selection is empty or incomplete")
    directory.mkdir(parents=True, mode=0o700)
    tasks = []
    for row in selected:
        spec = make_test_spec(row, namespace="swebench")
        image_reference = spec.instance_image_key
        if client is not None:
            image = client.images.pull(spec.instance_image_key)
            client.containers.run(
                image.id,
                ["/opt/opencode", "--version"],
                volumes={str(opencode_binary.resolve()): {"bind": "/opt/opencode", "mode": "ro"}},
                remove=True,
                network_disabled=True,
            )
            image_reference = (image.attrs.get("RepoDigests") or [image.id])[0]
        tasks.append(
            {
                "instance_id": row["instance_id"],
                "problem_statement": row["problem_statement"],
                "repo": row["repo"],
                "base_commit": row["base_commit"],
                "image": image_reference,
                "image_tag": spec.instance_image_key,
            }
        )
    # Evaluation data, including reference patches, is never mounted inside agent containers.
    atomic_json(directory / "evaluation.json", selected)
    atomic_json(
        directory / "tasks.json",
        {
            "dataset": DATASET,
            "revision": DATASET_REVISION,
            "opencode_version": OPENCODE_VERSION,
            "tasks": tasks,
            "runtime_host": socket.gethostname(),
        },
    )
    return tasks


async def command(argv, *, cwd=None, env=None, timeout=1800, log=None, check=True):
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE if log is None else log,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout)
        if check and process.returncode:
            raise RuntimeError(
                f"{argv[0]} exited with {process.returncode}: {(output or b'')[-1200:].decode(errors='replace')}"
            )
        return (output or b"").decode()
    finally:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 10)
            except asyncio.TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()


def resolved_result(directory, instance):
    reports = list(directory.glob("logs/run_evaluation/**/report.json"))
    for path in reports:
        report = read_json(path, {})
        if instance in report and "resolved" in report[instance]:
            return bool(report[instance]["resolved"]), str(path)
    raise RuntimeError("Official SWE-bench report is missing; agent exit status is not a score")


@asynccontextmanager
async def workload_status(root, state):
    def save():
        atomic_json(root / "benchmark.json", {**state, "updated_at": time.time()})

    async def heartbeat():
        while True:
            save()
            await asyncio.sleep(5)

    save()
    task = asyncio.create_task(heartbeat())
    try:
        yield save
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if state["status"] in ("waiting", "running"):
            state["status"] = "stopped"
        save()


async def agent_patch(runtime, name, task, directory, prompt, seconds, env):
    error = None
    with (directory / "agent.jsonl").open("w") as log:
        try:
            await runtime.execute(
                name,
                ["/opt/opencode", "run", "--format", "json", "--model", "canary/" + MODEL, prompt],
                timeout=seconds,
                env=env,
                log=log,
            )
        except RuntimeError as exc:
            error = str(exc) or type(exc).__name__
    # A nonzero agent exit is not a benchmark score. Grade any surviving patch.
    await runtime.execute(name, ["git", "add", "-N", "."])
    patch = await runtime.execute(name, ["git", "diff", "--binary", task["base_commit"]])
    if error and not patch.strip():
        raise RuntimeError(error + "; no patch was produced")
    return patch, error


async def run(args):
    root = args.run_dir.resolve()
    task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    manifest_dir = args.manifest.resolve()
    manifest = read_json(manifest_dir / "tasks.json")
    if manifest["opencode_version"] != OPENCODE_VERSION:
        raise ValueError("OpenCode version mismatch")
    version = await command([str(args.opencode_binary.resolve()), "--version"])
    if version.strip() != OPENCODE_VERSION:
        raise ValueError("Install pinned OpenCode " + OPENCODE_VERSION)
    if getattr(args, "runtime", "docker") == "kubernetes":
        runtime = KubernetesTasks(
            command,
            os.environ["CANARY_K8S_NAMESPACE"],
            os.environ["CANARY_K8S_PVC"],
            run_id=root.name,
            seconds=args.task_seconds,
        )
    else:
        runtime = DockerTasks(command, resolved_result)
    await runtime.preflight(manifest["tasks"], args.opencode_binary, root / "workload-probes")
    atomic_json(root / "benchmark-manifest.json", manifest)
    state = dict(
        status="waiting",
        dataset=manifest["dataset"],
        revision=manifest["revision"],
        agent="OpenCode",
        agent_version=OPENCODE_VERSION,
        model=MODEL,
        tasks=[],
        solved=0,
        evaluated=0,
        failures=0,
    )
    async with workload_status(root, state) as save, AsyncExitStack() as services:
        while True:
            dashboard = read_json(root / "dashboard.json", {})
            if dashboard and (root / "traffic.token").exists():
                endpoint = f"http://{dashboard['host']}:{dashboard['port']}"
                token = (root / "traffic.token").read_text().strip()
                try:
                    current = read_json(root / "state.json", {})
                    if current.get("serving"):
                        break
                except ValueError:
                    pass
            await asyncio.sleep(2)

        def rate():
            current = read_json(root / "state.json", {})
            return current.get("live_rps") or current["policy"]["live_rps"]

        workload_host = os.environ.get("CANARY_WORKLOAD_HOST")
        endpoint = await services.enter_async_context(
            paced_gateway(
                endpoint, token, rate, host=workload_host, port=8767 if workload_host else 0
            )
        )
        semaphore = asyncio.Semaphore(args.concurrency)

        async def solve(task, cycle):
            async with semaphore:
                iid = task["instance_id"]
                attempt = f"{cycle:04d}-{iid}"
                directory = root / "coding-tasks" / attempt
                directory.mkdir(parents=True, mode=0o700)
                name = ("canary-" + root.name[-16:] + "-" + attempt)[-120:]
                item = dict(
                    instance_id=iid, attempt=attempt, status="starting", started_at=time.time()
                )
                state["tasks"].append(item)
                state["status"] = "running"
                save()
                # Only this task directory and the pinned executable enter the container.
                atomic_json(directory / "opencode.json", opencode_config(endpoint, token, attempt))
                (directory / "opencode.json").chmod(0o600)
                env = {**os.environ}
                created = False
                try:
                    await runtime.start(name, task, directory, args.opencode_binary)
                    created = True
                    item["status"] = "solving"
                    item["starting_round"] = read_json(root / "state.json", {}).get("round")
                    save()
                    prompt = (
                        "Fix this real repository issue. Inspect the repository, implement the fix, and run relevant tests. Do not commit.\n\n"
                        + task["problem_statement"]
                    )
                    patch, agent_error = await agent_patch(
                        runtime, name, task, directory, prompt, args.task_seconds, env
                    )
                    if agent_error:
                        item["agent_error"] = agent_error
                        state["failures"] += 1
                    (directory / "patch.diff").write_text(patch)
                    prediction = {
                        "instance_id": iid,
                        "model_name_or_path": "opencode-gemma4",
                        "model_patch": patch,
                    }
                    (directory / "predictions.jsonl").write_text(json.dumps(prediction) + "\n")
                    item["status"] = "evaluating"
                    save()
                    resolved, report = await runtime.grade(
                        name,
                        task,
                        prediction,
                        directory,
                        manifest_dir,
                        args.task_seconds,
                        args.opencode_binary,
                    )
                    item.update(
                        status="solved" if resolved else "unsolved",
                        resolved=resolved,
                        report=report,
                    )
                    state["evaluated"] += 1
                    state["solved"] += int(resolved)
                except Exception as exc:
                    item.update(status="failed", error=str(exc))
                    if not item.get("agent_error"):
                        state["failures"] += 1
                finally:
                    if created:
                        await runtime.stop(name)
                    item["finished_at"] = time.time()
                    item["ending_round"] = read_json(root / "state.json", {}).get("round")
                    item["release_attribution"] = (
                        "See task cohort in requests.jsonl; a task may cross exposure stages"
                    )
                    save()

        cycle = 1
        try:
            while args.cycles == 0 or cycle <= args.cycles:
                await asyncio.gather(*(solve(task, cycle) for task in manifest["tasks"]))
                cycle += 1
            state["status"] = "complete"
        finally:
            if state["status"] != "complete":
                state["status"] = "stopped"
            save()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run"])
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--runtime", choices=("docker", "kubernetes"), default="docker")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--opencode-binary", type=Path)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--instance-id", action="append")
    p.add_argument("--concurrency", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--task-seconds", type=int, default=1200)
    p.add_argument("--cycles", type=int, default=0, help="0 continues until allocation shutdown")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(
            args.manifest,
            limit=args.limit,
            instance_ids=args.instance_id,
            opencode_binary=args.opencode_binary,
            runtime=args.runtime,
        )
    else:
        if not args.run_dir or not args.opencode_binary:
            p.error("run requires --run-dir and --opencode-binary")
        try:
            asyncio.run(run(args))
        except Exception as exc:
            atomic_json(
                args.run_dir / "benchmark.json",
                {
                    **read_json(args.run_dir / "benchmark.json", {}),
                    "status": "failed",
                    "error": str(exc),
                    "updated_at": time.time(),
                },
            )
            raise


if __name__ == "__main__":
    main()
