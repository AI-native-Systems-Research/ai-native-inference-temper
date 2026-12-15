"""Isolated coding tasks and official SWE-bench grading on Docker or Kubernetes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

from .artifacts import atomic_json, read_json
from .kubernetes_api import KubernetesClient, delete_owned


class DockerTasks:
    def __init__(self, command, resolve_result):
        self.command, self.resolve_result = command, resolve_result

    async def preflight(self, tasks, binary, directory):
        await self.command(["docker", "info"], timeout=30)
        for task in tasks:
            await self.command(["docker", "image", "inspect", task["image"]], timeout=30)

    async def start(self, name, task, directory, binary):
        await self.command(
            [
                "docker",
                "create",
                "--name",
                name,
                "--network",
                "host",
                "--cpus",
                "2",
                "--memory",
                "8g",
                "--security-opt",
                "no-new-privileges",
                "--cap-drop",
                "ALL",
                "-v",
                f"{binary.resolve()}:/opt/opencode:ro",
                "-v",
                f"{directory / 'opencode.json'}:/opt/opencode.json:ro",
                "-e",
                "OPENCODE_CONFIG=/opt/opencode.json",
                "-e",
                "OPENCODE_DISABLE_AUTOUPDATE=true",
                "-w",
                "/testbed",
                task["image"],
                "sleep",
                "infinity",
            ]
        )
        try:
            await self.command(["docker", "start", name])
        except BaseException:
            await self.stop(name)
            raise

    async def execute(self, name, argv, **options):
        return await self.command(["docker", "exec", name, *argv], **options)

    async def stop(self, name):
        await self.command(["docker", "rm", "-f", name], timeout=30)

    async def grade(self, name, task, prediction, directory, manifest, seconds, binary):
        with (directory / "evaluation.log").open("w") as log:
            await self.command(
                [
                    sys.executable,
                    "-m",
                    "swebench.harness.run_evaluation",
                    "--dataset_name",
                    str(manifest / "evaluation.json"),
                    "--predictions_path",
                    str(directory / "predictions.jsonl"),
                    "--instance_ids",
                    task["instance_id"],
                    "--run_id",
                    directory.name,
                    "--max_workers",
                    "1",
                    "--timeout",
                    str(seconds),
                ],
                cwd=directory,
                timeout=seconds + 300,
                log=log,
            )
        return self.resolve_result(directory, task["instance_id"])


class KubernetesTasks:
    def __init__(
        self, command, namespace, pvc, mount_path="/canary", run_id="coding", seconds=1200
    ):
        self.command = command
        self.client = KubernetesClient(namespace)
        self.namespace, self.pvc = namespace, pvc
        self.mount_path = Path(mount_path)
        self.run_id, self.seconds = run_id, seconds
        self.names = {}
        self.uids = {}
        parent, uid = os.environ.get("CANARY_WORKLOAD_POD"), os.environ.get("CANARY_WORKLOAD_UID")
        if bool(parent) != bool(uid):
            raise ValueError("Workload Pod name and UID must be supplied together")
        self.owner = (
            [
                {
                    "apiVersion": "v1",
                    "kind": "Pod",
                    "name": parent,
                    "uid": uid,
                    "blockOwnerDeletion": False,
                }
            ]
            if parent
            else []
        )

    def pod(self, name, task, directory, binary, files=None):
        relative = str(directory.resolve().relative_to(self.mount_path))
        binary_path = str(binary.resolve().relative_to(self.mount_path))
        pod_name = "canary-task-" + re.sub(r"[^a-z0-9-]", "-", name.lower())[:36]
        pod_name += "-" + hashlib.sha256(name.encode()).hexdigest()[:8]
        mounts = [
            {"name": "repository", "mountPath": "/testbed", "subPath": "repo"},
            {
                "name": "shared",
                "mountPath": "/opt/opencode",
                "subPath": binary_path,
                "readOnly": True,
            },
            {
                "name": "shared",
                "mountPath": "/opt/opencode.json",
                "subPath": relative + "/opencode.json",
                "readOnly": True,
            },
        ]
        for source, target in (files or {}).items():
            mounts.append(
                {
                    "name": "shared",
                    "mountPath": target,
                    "subPath": relative + "/" + source,
                    "readOnly": True,
                }
            )
        return {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": pod_name,
                "namespace": self.namespace,
                "ownerReferences": self.owner,
                "labels": {
                    "app": "canary-vllm",
                    "canary-run": self.run_id,
                    "canary-role": "coding-task",
                },
            },
            "spec": {
                "restartPolicy": "Never",
                "automountServiceAccountToken": False,
                "activeDeadlineSeconds": self.seconds + 600,
                "initContainers": [
                    {
                        "name": "repository",
                        "image": task["image"],
                        "command": [
                            "/bin/bash",
                            "-lc",
                            "set -euo pipefail; mkdir -p /workspace/repo; cp -r /testbed/. /workspace/repo; chmod -R u+rwX /workspace/repo",
                        ],
                        "volumeMounts": [{"name": "repository", "mountPath": "/workspace"}],
                        "resources": {"requests": {"cpu": "1", "memory": "2Gi"}},
                    }
                ],
                "containers": [
                    {
                        "name": "task",
                        "image": task["image"],
                        "workingDir": "/testbed",
                        "command": ["sleep", "infinity"],
                        "volumeMounts": mounts,
                        "env": [
                            {"name": "HOME", "value": "/tmp"},
                            {
                                "name": "PATH",
                                "value": "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                            },
                            {"name": "CONDA_PREFIX", "value": "/opt/miniconda3/envs/testbed"},
                            {"name": "CONDA_DEFAULT_ENV", "value": "testbed"},
                            {"name": "OPENCODE_CONFIG", "value": "/opt/opencode.json"},
                            {"name": "OPENCODE_DISABLE_AUTOUPDATE", "value": "true"},
                        ],
                        "resources": {
                            "requests": {"cpu": "2", "memory": "8Gi"},
                            "limits": {"memory": "8Gi"},
                        },
                    }
                ],
                "volumes": [
                    {"name": "repository", "emptyDir": {}},
                    {"name": "shared", "persistentVolumeClaim": {"claimName": self.pvc}},
                ],
            },
        }

    async def start(self, name, task, directory, binary, files=None):
        pod = self.pod(name, task, directory, binary, files)
        pod_name = pod["metadata"]["name"]
        created = await asyncio.to_thread(
            self.client.run, "create", "-f", "-", "-o", "json", input=json.dumps(pod)
        )
        if created.returncode:
            raise RuntimeError("Coding task Pod creation was not confirmed")
        metadata = json.loads(created.stdout).get("metadata", {})
        if metadata.get("name") != pod_name or not metadata.get("uid"):
            raise RuntimeError("Coding task Pod identity was not confirmed")
        self.names[name] = pod_name
        self.uids[name] = metadata["uid"]
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                result = await asyncio.to_thread(
                    self.client.run, "get", "pod", pod_name, "-o", "json"
                )
                if result.returncode:
                    raise RuntimeError("Unable to inspect coding task Pod")
                current = json.loads(result.stdout)
                if current.get("metadata", {}).get("uid") != self.uids[name]:
                    raise RuntimeError("Coding task Pod identity changed")
                status = current.get("status", {})
                if status.get("phase") == "Running" and any(
                    container.get("name") == "task"
                    and container.get("ready")
                    and container.get("state", {}).get("running") is not None
                    for container in status.get("containerStatuses", [])
                ):
                    return
                if status.get("phase") == "Failed":
                    raise RuntimeError("Coding task Pod failed during startup")
                await asyncio.sleep(2)
            raise RuntimeError("Coding task Pod did not become ready")
        except BaseException:
            await self.stop(name)
            raise

    async def execute(self, name, argv, **options):
        return await self.command(
            self.client.argv("exec", self.names[name], "-c", "task", "--", *argv), **options
        )

    async def stop(self, name):
        pod_name = self.names.get(name)
        if pod_name:
            result = await asyncio.to_thread(
                delete_owned, self.client.run, self.namespace, "pods", pod_name, self.uids[name]
            )
            if result != "EXIT":
                raise RuntimeError("Coding task Pod deletion was not confirmed")
            self.names.pop(name)
            self.uids.pop(name)

    async def preflight(self, tasks, binary, directory):
        for task in tasks:
            name = "probe-" + task["instance_id"]
            root = directory / "probes" / hashlib.sha256(name.encode()).hexdigest()[:12]
            root.mkdir(parents=True, exist_ok=False)
            atomic_json(root / "opencode.json", {})
            await self.start(name, task, root, binary)
            try:
                await self.execute(name, ["/opt/opencode", "--version"], timeout=30)
                await self.execute(
                    name,
                    [
                        "python",
                        "-c",
                        "import sys; assert sys.prefix == '/opt/miniconda3/envs/testbed', sys.prefix",
                    ],
                    timeout=30,
                )
                result = await asyncio.to_thread(
                    self.client.run, "get", "pod", self.names[name], "-o", "json"
                )
                image_id = json.loads(result.stdout)["status"]["containerStatuses"][0]["imageID"]
                if "@sha256:" in image_id:
                    task["image"] = image_id.removeprefix("docker-pullable://")
                else:
                    raise RuntimeError("Benchmark image digest is missing")
            finally:
                await self.stop(name)

    async def grade(self, name, task, prediction, directory, manifest, seconds, binary):
        from swebench.harness.grading import get_eval_report
        from swebench.harness.run_evaluation import GIT_APPLY_CMDS
        from swebench.harness.test_spec.test_spec import make_test_spec

        row = next(
            row
            for row in read_json(manifest / "evaluation.json")
            if row["instance_id"] == task["instance_id"]
        )
        spec = make_test_spec(row, namespace="swebench")
        evaluator = directory / "evaluation"
        evaluator.mkdir()
        atomic_json(evaluator / "opencode.json", {})
        (evaluator / "eval.sh").write_text(spec.eval_script)
        (evaluator / "patch.diff").write_text(prediction["model_patch"])
        eval_name = name + "-evaluation"
        await self.start(
            eval_name,
            task,
            evaluator,
            binary,
            {"eval.sh": "/eval.sh", "patch.diff": "/tmp/patch.diff"},
        )
        try:
            for apply in GIT_APPLY_CMDS:
                try:
                    await self.execute(
                        eval_name, [*shlex.split(apply), "/tmp/patch.diff"], timeout=30
                    )
                    break
                except RuntimeError:
                    continue
            else:
                raise RuntimeError("Official SWE-bench patch application failed")
            output = evaluator / "test_output.txt"
            with output.open("w") as log:
                await self.execute(
                    eval_name, ["/bin/bash", "/eval.sh"], timeout=seconds, log=log, check=False
                )
            report = get_eval_report(
                test_spec=spec,
                prediction=prediction,
                test_log_path=str(output),
                include_tests_status=True,
            )
            report_path = evaluator / "report.json"
            atomic_json(report_path, report)
            return bool(report[task["instance_id"]]["resolved"]), str(report_path)
        finally:
            await self.stop(eval_name)
