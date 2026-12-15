"""Namespace-scoped Kubernetes jobs for one research GPU at a time."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

from .artifacts import atomic_json, read_json
from .hardware import gpu_kind
from .kubernetes_api import KubernetesClient, delete_owned, runtime_environment


def _name(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", value) or len(value) > 63:
        raise ValueError(f"Invalid Kubernetes resource name: {value}")
    return value


class KubernetesScheduler:
    filename = "worker.json"

    def __init__(
        self, *, namespace, image, pvc, mount_path, gpu_selector, runtime_prefix=None, owner=None
    ):
        self.namespace = _name(namespace)
        self.image = image
        self.pvc = _name(pvc)
        self.mount_path = Path(mount_path)
        if not self.mount_path.is_absolute() or not image or len(gpu_selector) != 1:
            raise ValueError("Kubernetes worker requires an image, mount path and GPU selector")
        self.gpu_selector = gpu_selector
        self.runtime_env = runtime_environment(runtime_prefix)
        self.client = KubernetesClient(self.namespace)
        self.kubeconfig = self.client.kubeconfig
        self.owned_jobs = {}
        self.owner = [owner] if owner else []

    @classmethod
    def from_environment(cls):
        selector = json.loads(os.environ["CANARY_K8S_GPU_SELECTOR"])
        parent, uid = os.environ.get("CANARY_RESEARCH_POD"), os.environ.get("CANARY_RESEARCH_UID")
        if bool(parent) != bool(uid):
            raise ValueError("Research Pod name and UID must be supplied together")
        return cls(
            namespace=os.environ["CANARY_K8S_NAMESPACE"],
            image=os.environ["CANARY_K8S_IMAGE"],
            pvc=os.environ["CANARY_K8S_PVC"],
            mount_path=os.environ["CANARY_K8S_MOUNT_PATH"],
            gpu_selector=selector,
            runtime_prefix=os.environ.get("CANARY_K8S_RUNTIME_PREFIX"),
            owner={
                "apiVersion": "v1",
                "kind": "Pod",
                "name": parent,
                "uid": uid,
                "blockOwnerDeletion": False,
            }
            if parent
            else None,
        )

    def render(self, root, directory, gpu, minutes):
        gpu_kind(gpu)
        root = Path(root).resolve()
        if not root.is_relative_to(self.mount_path):
            raise ValueError("The run directory must be inside the shared PVC mount")
        if root == self.mount_path:
            raise ValueError("Use a private run subdirectory on the shared PVC")
        if not 1 <= minutes <= 120:
            raise ValueError("Expected a bounded GPU wall time, 1–120 minutes")
        name = _name(f"canary-gpu-{directory.name}")
        job = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": name,
                "namespace": self.namespace,
                "labels": {"app": "canary-vllm", "canary-run": root.name},
                "ownerReferences": self.owner,
            },
            "spec": {
                "parallelism": 1,
                "completions": 1,
                "backoffLimit": 0,
                "activeDeadlineSeconds": minutes * 60,
                "template": {
                    "metadata": {"labels": {"app": "canary-vllm", "canary-run": root.name}},
                    "spec": {
                        "restartPolicy": "Never",
                        "automountServiceAccountToken": False,
                        "nodeSelector": self.gpu_selector,
                        "containers": [
                            {
                                "name": "gpu-worker",
                                "image": self.image,
                                "command": [sys.executable, "-m", "canary_vllm.gpu_worker"],
                                "args": ["--run-dir", str(root), "--job-dir", str(directory)],
                                "env": [
                                    *self.runtime_env,
                                    {"name": "CUDA_VISIBLE_DEVICES", "value": "0"},
                                    {"name": "CANARY_RUNTIME", "value": "kubernetes"},
                                    {
                                        "name": "CANARY_SOURCE_COMMIT",
                                        "value": os.environ.get("CANARY_SOURCE_COMMIT", ""),
                                    },
                                    {"name": "HF_HUB_OFFLINE", "value": "1"},
                                    {"name": "VLLM_NO_USAGE_STATS", "value": "1"},
                                ],
                                "resources": {
                                    "requests": {
                                        "cpu": "8",
                                        "memory": "64Gi",
                                        "nvidia.com/gpu": 1,
                                    },
                                    "limits": {"memory": "64Gi", "nvidia.com/gpu": 1},
                                },
                                "volumeMounts": [
                                    {
                                        "name": "shared",
                                        "mountPath": str(self.mount_path),
                                        "readOnly": True,
                                    },
                                    {
                                        "name": "shared",
                                        "mountPath": str(root),
                                        "subPath": str(root.relative_to(self.mount_path)),
                                    },
                                    {"name": "shm", "mountPath": "/dev/shm"},
                                ],
                            }
                        ],
                        "volumes": [
                            {"name": "shared", "persistentVolumeClaim": {"claimName": self.pvc}},
                            {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}},
                        ],
                    },
                },
            },
        }
        return json.dumps(job, indent=2) + "\n"

    def _oc(self, *args, input=None, timeout=30):
        return self.client.run(*args, input=input, timeout=timeout)

    def submit(self, script, receipt):
        if receipt.exists():
            old = read_json(receipt, {})
            if old.get("job_id") and old.get("job_uid"):
                self.owned_jobs[old["job_id"]] = old["job_uid"]
                return old["job_id"]
            raise RuntimeError(f"Submission needs reconciliation before retry: {receipt}")
        manifest = json.loads(Path(script).read_text())
        name = manifest["metadata"]["name"]
        atomic_json(receipt, {"status": "submitting", "intended_name": name, "time": time.time()})
        result = self._oc("create", "-f", "-", "-o", "json", input=json.dumps(manifest))
        if result.returncode:
            atomic_json(receipt, {"status": "unknown", "intended_name": name, "time": time.time()})
            raise RuntimeError(f"GPU job submission needs reconciliation: {name}")
        confirmed = json.loads(result.stdout)["metadata"]
        if confirmed.get("name") != name or not confirmed.get("uid"):
            raise RuntimeError("Kubernetes Job creation was not confirmed")
        self.owned_jobs[name] = confirmed["uid"]
        atomic_json(
            receipt,
            {"status": "PEND", "job_id": name, "job_uid": confirmed["uid"], "time": time.time()},
        )
        return name

    def status(self, job):
        result = self._oc("get", "job", _name(str(job)), "-o", "json")
        if result.returncode:
            return "UNKNOWN"
        value = json.loads(result.stdout)
        if job in self.owned_jobs and value.get("metadata", {}).get("uid") != self.owned_jobs[job]:
            return "UNKNOWN"
        status = value.get("status", {})
        if status.get("succeeded"):
            return "DONE"
        if status.get("failed"):
            return "EXIT"
        pods = self._oc("get", "pods", "-l", f"job-name={job}", "-o", "json")
        if pods.returncode:
            return "UNKNOWN"
        phases = [item.get("status", {}).get("phase") for item in json.loads(pods.stdout)["items"]]
        return "RUN" if "Running" in phases else "PEND"

    def cancel(self, job):
        job = _name(str(job))
        uid = self.owned_jobs.get(job)
        if not uid:
            return "UNKNOWN"
        return delete_owned(self._oc, self.namespace, "jobs", job, uid)
