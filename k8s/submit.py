#!/usr/bin/env python3
"""Render and optionally create one isolated canary run in an existing namespace."""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from canary_vllm.claude_chat import add_research_backend_options
from canary_vllm.config import CODEX_MODEL, Policy
from canary_vllm.hardware import GPU_KINDS
from canary_vllm.kubernetes_api import runtime_environment
from canary_vllm.kubernetes_cleanup import save_receipt

GIT_AUTH_SETUP = """from pathlib import Path
import os
import shutil
for name in ("id_ed25519", "known_hosts"):
    destination = Path("/home") / name
    shutil.copyfile(Path("/auth") / name, destination)
    os.chmod(destination, 0o600)
"""
CODEX_AUTH_SETUP = """from pathlib import Path
import os
import shutil
for name in ("auth.json", "config.toml"):
    source = Path("/auth") / name
    if source.is_file():
        destination = Path("/home") / name
        shutil.copyfile(source, destination)
        os.chmod(destination, 0o600)
"""
CLAUDE_SECRET_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")


def name(value):
    if len(value) > 32 or not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", value):
        raise ValueError(f"Use a lowercase Kubernetes name of at most 32 characters: {value}")
    return value


def container(image, command, *, gpu=0, cpu="4", memory="16Gi", mounts=(), env=()):
    resources = {
        "requests": {"cpu": cpu, "memory": memory},
        "limits": {"memory": memory},
    }
    if gpu:
        resources["requests"]["nvidia.com/gpu"] = gpu
        resources["limits"]["nvidia.com/gpu"] = gpu
    return {
        "name": "app",
        "image": image,
        "command": command,
        "resources": resources,
        "env": list(env),
        "volumeMounts": list(mounts),
    }


def job(
    namespace,
    run_id,
    role,
    image,
    command,
    pvc,
    *,
    gpu=0,
    selector=None,
    env=(),
    secret=None,
    auth_mode="api-key",
    native_workload=False,
):
    cpu, memory = {
        "production": ("4", "16Gi"),
        "research": ("4", "16Gi"),
        "research-preflight": ("1", "1Gi"),
        "workload": ("8", "32Gi"),
        "a": ("8", "64Gi"),
        "b": ("8", "64Gi"),
    }[role]
    pod = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": role == "research" or native_workload,
        "containers": [
            container(
                image,
                command,
                gpu=gpu,
                cpu=cpu,
                memory=memory,
                mounts=[{"name": "shared", "mountPath": "/canary"}],
                env=env,
            )
        ],
        "volumes": [{"name": "shared", "persistentVolumeClaim": {"claimName": pvc}}],
    }
    if selector:
        pod["nodeSelector"] = selector
    if role == "workload" and native_workload:
        pod["serviceAccountName"] = f"canary-{run_id}-workload"
    if role == "research":
        pod["serviceAccountName"] = f"canary-{run_id}-research"
        pod["containers"][0]["env"] += [
            {
                "name": "CANARY_RESEARCH_POD",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
            },
            {
                "name": "CANARY_RESEARCH_UID",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.uid"}},
            },
        ]
        if auth_mode == "codex-home":
            pod["volumes"] += [
                {"name": "codex-auth", "secret": {"secretName": secret}},
                {"name": "codex-home", "emptyDir": {}},
            ]
            pod["initContainers"] = [
                {
                    "name": "codex-auth",
                    "image": image,
                    "command": [
                        "python3",
                        "-c",
                        CODEX_AUTH_SETUP,
                    ],
                    "volumeMounts": [
                        {"name": "codex-auth", "mountPath": "/auth", "readOnly": True},
                        {"name": "codex-home", "mountPath": "/home"},
                    ],
                }
            ]
            pod["containers"][0]["volumeMounts"].append(
                {"name": "codex-home", "mountPath": "/codex-home"}
            )
            pod["containers"][0]["env"].append({"name": "CODEX_HOME", "value": "/codex-home"})
        elif secret:
            pod["containers"][0]["env"].append(
                {
                    "name": "OPENAI_API_KEY",
                    "valueFrom": {"secretKeyRef": {"name": secret, "key": "OPENAI_API_KEY"}},
                }
            )
    if gpu:
        pod["volumes"].append({"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}})
        pod["containers"][0]["volumeMounts"].append({"name": "shm", "mountPath": "/dev/shm"})
        pod["containers"][0]["env"].append(
            {"name": "CUDA_VISIBLE_DEVICES", "value": ",".join(map(str, range(gpu)))}
        )
    if role != "workload":
        pod["containers"][0]["volumeMounts"][0]["readOnly"] = True
        pod["containers"][0]["volumeMounts"].append(
            {"name": "shared", "mountPath": f"/canary/runs/{run_id}", "subPath": f"runs/{run_id}"}
        )
    pod_labels = {"app": "canary-vllm", "canary-run": run_id, "canary-role": role}
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": f"canary-{run_id}-{role}",
            "namespace": namespace,
            "labels": pod_labels,
        },
        "spec": {
            "parallelism": 1,
            "completions": 1,
            "backoffLimit": 0,
            "template": {"metadata": {"labels": pod_labels}, "spec": pod},
        },
    }


def manifests(args):
    namespace, run_id = name(args.namespace), name(args.run_id)
    claude = getattr(args, "research_backend", "codex") == "claude-code"
    research_secret = getattr(args, "claude_secret", None) if claude else args.codex_secret
    if not research_secret or (claude and not getattr(args, "claude_model", None)):
        raise ValueError(
            "Claude Code requires --claude-model and --claude-secret"
            if claude
            else "Codex requires --codex-secret"
        )
    policy = Policy(live_rps=getattr(args, "live_rps", 0.8))
    policy.validate_live()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_commit):
        raise ValueError("Set --source-commit to the exact image source commit")
    if args.gpu_kind not in ("a100-80gb", "h100-80gb"):
        raise ValueError("This Gemma profile requires matching 80GB GPUs")
    if "=" not in args.gpu_node_selector:
        raise ValueError("Set --gpu-node-selector KEY=VALUE for one GPU hardware class")
    key, value = args.gpu_node_selector.split("=", 1)
    if not key or not value:
        raise ValueError("GPU node selector needs a nonempty key and value")
    selector = {key: value}
    root = f"/canary/runs/{run_id}"
    base = ["python3", "-m", "canary_vllm.cli"]
    common = [
        "--run-dir",
        root,
        "--model-path",
        args.model_path,
        "--gpu-kind",
        args.gpu_kind,
        "--runtime",
        "kubernetes",
        "--loop",
        "--policy",
        "/canary-policy/policy.json",
    ]
    service = f"canary-{run_id}"
    env = [
        *runtime_environment(getattr(args, "runtime_prefix", None)),
        {"name": "HF_HUB_OFFLINE", "value": "1"},
        {"name": "VLLM_NO_USAGE_STATS", "value": "1"},
        {"name": "CANARY_SOURCE_COMMIT", "value": args.source_commit},
    ]
    engine_secret_name = f"canary-{run_id}-engines"
    engine_credential = {
        "name": "CANARY_ENGINE_TOKEN",
        "valueFrom": {"secretKeyRef": {"name": engine_secret_name, "key": "token"}},
    }
    production = job(
        namespace,
        run_id,
        "production",
        args.image,
        base
        + [
            "production",
            *common,
            "--host",
            "",
            "--port",
            "8765",
            "--keep-serving",
            "--engine-a-url",
            f"http://canary-{run_id}-a.{namespace}.svc:8766",
            "--engine-b-url",
            f"http://canary-{run_id}-b.{namespace}.svc:8766",
        ],
        args.pvc,
        env=[
            *env,
            engine_credential,
            {"name": "CANARY_DASHBOARD_HOST", "value": f"{service}.{namespace}.svc"},
        ],
    )
    production["spec"]["template"]["spec"]["containers"][0]["readinessProbe"] = {
        "httpGet": {"path": "/readyz", "port": 8765},
        "periodSeconds": 5,
        "failureThreshold": 3,
        "timeoutSeconds": 3,
    }
    research_command = base + ["research", *common]
    claude_env = []
    probe = []
    if claude:
        claude_env = [
            {
                "name": key,
                "valueFrom": {
                    "secretKeyRef": {
                        "name": research_secret,
                        "key": key,
                        "optional": True,
                    }
                },
            }
            for key in CLAUDE_SECRET_KEYS
        ]
        research_command += [
            "--research-backend",
            "claude-code",
            "--claude-binary",
            args.claude_binary,
            "--claude-model",
            args.claude_model,
            "--claude-home",
            str(getattr(args, "claude_home", None) or "/tmp/canary-claude"),
        ]
        check = job(
            namespace,
            run_id,
            "research-preflight",
            args.image,
            [
                "python3",
                "-m",
                "canary_vllm.claude_preflight",
                "--binary",
                args.claude_binary,
                "--model",
                args.claude_model,
            ],
            args.pvc,
            env=[*env, *claude_env],
        )
        check["spec"]["activeDeadlineSeconds"] = 150
        check["spec"]["template"]["spec"]["automountServiceAccountToken"] = False
        probe.append(check)
    else:
        research_command += ["--codex-model", args.codex_model]
    if getattr(args, "notes_remote", None):
        research_command += ["--notes-remote", args.notes_remote]
    if not getattr(args, "auto_publish", True):
        research_command.append("--no-auto-publish")
    research = job(
        namespace,
        run_id,
        "research",
        args.image,
        research_command,
        args.pvc,
        env=[
            *env,
            *claude_env,
            {"name": "CANARY_K8S_NAMESPACE", "value": namespace},
            {"name": "CANARY_K8S_IMAGE", "value": args.image},
            {"name": "CANARY_K8S_PVC", "value": args.pvc},
            {"name": "CANARY_K8S_MOUNT_PATH", "value": "/canary"},
            {"name": "CANARY_K8S_GPU_SELECTOR", "value": json.dumps(selector)},
        ],
        secret=None if claude else research_secret,
        auth_mode="api-key" if claude else getattr(args, "codex_auth_mode", "api-key"),
    )
    native_workload = getattr(args, "workload_runtime", "docker") == "kubernetes"
    if getattr(args, "git_secret", None):
        pod = research["spec"]["template"]["spec"]
        pod["volumes"] += [
            {"name": "git-auth", "secret": {"secretName": args.git_secret}},
            {"name": "git-home", "emptyDir": {}},
        ]
        pod.setdefault("initContainers", []).append(
            {
                "name": "git-auth",
                "image": args.image,
                "command": ["python3", "-c", GIT_AUTH_SETUP],
                "volumeMounts": [
                    {"name": "git-auth", "mountPath": "/auth", "readOnly": True},
                    {"name": "git-home", "mountPath": "/home"},
                ],
            }
        )
        pod["containers"][0]["volumeMounts"].append(
            {"name": "git-home", "mountPath": "/git-home", "readOnly": True}
        )
        pod["containers"][0]["env"].append(
            {
                "name": "GIT_SSH_COMMAND",
                "value": "ssh -i /git-home/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=/git-home/known_hosts",
            }
        )
    workload_command = [
        "python3",
        "-m",
        "canary_vllm.coding_workload",
        "run",
        "--run-dir",
        root,
        "--manifest",
        args.benchmark_manifest,
        "--opencode-binary",
        args.opencode_binary,
    ]
    if native_workload:
        workload_command += ["--runtime", "kubernetes"]
    else:
        if not args.workload_entrypoint:
            raise ValueError("Docker workload requires --workload-entrypoint")
        workload_command.insert(0, args.workload_entrypoint)
    workload = job(
        namespace,
        run_id,
        "workload",
        args.workload_image,
        workload_command,
        args.pvc,
        native_workload=native_workload,
        env=[
            *runtime_environment(getattr(args, "runtime_prefix", None)),
            {"name": "CANARY_K8S_NAMESPACE", "value": namespace},
            {"name": "CANARY_K8S_PVC", "value": args.pvc},
            {"name": "CANARY_WORKLOAD_HOST", "value": f"canary-{run_id}-workload.{namespace}.svc"},
            {
                "name": "CANARY_WORKLOAD_POD",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
            },
            {
                "name": "CANARY_WORKLOAD_UID",
                "valueFrom": {"fieldRef": {"fieldPath": "metadata.uid"}},
            },
        ],
    )
    account = f"canary-{run_id}-research"
    labels = {"app": "canary-vllm", "canary-run": run_id}
    service_account = {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {"name": account, "namespace": namespace, "labels": labels},
    }
    role = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "Role",
        "metadata": {"name": account, "namespace": namespace, "labels": labels},
        "rules": [
            {"apiGroups": ["batch"], "resources": ["jobs"], "verbs": ["create", "get", "delete"]},
            {"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list"]},
        ],
    }
    binding = {
        "apiVersion": "rbac.authorization.k8s.io/v1",
        "kind": "RoleBinding",
        "metadata": {"name": account, "namespace": namespace, "labels": labels},
        "subjects": [{"kind": "ServiceAccount", "name": account, "namespace": namespace}],
        "roleRef": {"kind": "Role", "name": account, "apiGroup": "rbac.authorization.k8s.io"},
    }
    service_manifest = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": service, "namespace": namespace, "labels": labels},
        "spec": {
            "type": "ClusterIP",
            "selector": {"canary-run": run_id, "canary-role": "production"},
            "ports": [{"port": 8765, "targetPort": 8765}],
        },
    }
    owner = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "canary-run-owner", "namespace": namespace, "labels": labels},
        "immutable": True,
        "data": {"run-id": run_id},
    }
    engine_secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": engine_secret_name, "namespace": namespace, "labels": labels},
        "stringData": {"token": secrets.token_urlsafe(32)},
    }
    serving_sets = []
    worker_services = []
    for side in ("a", "b"):
        worker = job(
            namespace,
            run_id,
            side,
            args.image,
            [
                "python3",
                "-m",
                "canary_vllm.serving_worker",
                "--side",
                side,
                "--run-dir",
                root,
                "--model-path",
                args.model_path,
                "--gpu-kind",
                args.gpu_kind,
            ],
            args.pvc,
            gpu=1,
            selector=selector,
            env=[*env, engine_credential],
        )
        pod = worker["spec"]["template"]
        pod["spec"]["restartPolicy"] = "Always"
        pod["spec"]["containers"][0]["readinessProbe"] = {
            "httpGet": {"path": "/healthz", "port": 8766},
            "periodSeconds": 3,
        }
        worker_name = worker["metadata"]["name"]
        serving_sets.append(
            {
                "apiVersion": "apps/v1",
                "kind": "StatefulSet",
                "metadata": worker["metadata"],
                "spec": {
                    "replicas": 1,
                    "serviceName": worker_name,
                    "selector": {"matchLabels": pod["metadata"]["labels"]},
                    "updateStrategy": {"type": "OnDelete"},
                    "template": pod,
                },
            }
        )
        worker_services.append(
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": worker_name, "namespace": namespace, "labels": labels},
                "spec": {
                    "clusterIP": "None",
                    "selector": pod["metadata"]["labels"],
                    "ports": [{"port": 8766, "targetPort": 8766}],
                },
            }
        )
    setup = [owner, engine_secret, service_account, role, binding, *worker_services]
    if native_workload:
        workload_account = f"canary-{run_id}-workload"
        setup += [
            {
                "apiVersion": "v1",
                "kind": "ServiceAccount",
                "metadata": {"name": workload_account, "namespace": namespace, "labels": labels},
            },
            {
                "apiVersion": "rbac.authorization.k8s.io/v1",
                "kind": "Role",
                "metadata": {"name": workload_account, "namespace": namespace, "labels": labels},
                "rules": [
                    {
                        "apiGroups": [""],
                        "resources": ["pods"],
                        "verbs": ["create", "get", "list", "delete"],
                    },
                    {"apiGroups": [""], "resources": ["pods/exec"], "verbs": ["get", "create"]},
                    {"apiGroups": [""], "resources": ["pods/log"], "verbs": ["get"]},
                ],
            },
            {
                "apiVersion": "rbac.authorization.k8s.io/v1",
                "kind": "RoleBinding",
                "metadata": {"name": workload_account, "namespace": namespace, "labels": labels},
                "subjects": [
                    {"kind": "ServiceAccount", "name": workload_account, "namespace": namespace}
                ],
                "roleRef": {
                    "kind": "Role",
                    "name": workload_account,
                    "apiGroup": "rbac.authorization.k8s.io",
                },
            },
        ]
    policy_map = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": f"canary-{run_id}-policy", "namespace": namespace, "labels": labels},
        "data": {"policy.json": json.dumps(policy.as_dict())},
    }
    for document in (production, research):
        pod = document["spec"]["template"]["spec"]
        pod["volumes"].append(
            {"name": "policy", "configMap": {"name": policy_map["metadata"]["name"]}}
        )
        pod["containers"][0]["volumeMounts"].append(
            {"name": "policy", "mountPath": "/canary-policy", "readOnly": True}
        )
    workload_service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": f"canary-{run_id}-workload", "namespace": namespace, "labels": labels},
        "spec": {
            "selector": {"app": "canary-vllm", "canary-run": run_id, "canary-role": "workload"},
            "ports": [{"port": 8767, "targetPort": 8767}],
        },
    }
    return [
        *setup,
        policy_map,
        workload_service,
        service_manifest,
        *probe,
        workload,
        *serving_sets,
        production,
        research,
    ]


def oc(namespace, *args, input=None):
    result = subprocess.run(
        ["oc", "-n", namespace, *args],
        input=input,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip()[-500:])
    return result.stdout


def preflight(args):
    if getattr(args, "git_secret", None):
        secret = json.loads(oc(args.namespace, "get", "secret", args.git_secret, "-o", "json"))
        if not all(secret.get("data", {}).get(key) for key in ("id_ed25519", "known_hosts")):
            raise RuntimeError(
                "Git Secret requires a dedicated note-repository key and trusted known_hosts"
            )
    jobs = json.loads(oc(args.namespace, "get", "jobs", "-l", "app=canary-vllm", "-o", "json"))[
        "items"
    ]
    if any(
        not job.get("status", {}).get("succeeded") and not job.get("status", {}).get("failed")
        for job in jobs
    ):
        raise RuntimeError("A canary run is already active in this namespace")
    replicas = json.loads(
        oc(args.namespace, "get", "statefulsets", "-l", "app=canary-vllm", "-o", "json")
    )
    if any(item.get("spec", {}).get("replicas", 1) > 0 for item in replicas.get("items", [])):
        raise RuntimeError("Existing canary serving replicas must be stopped before a new run")
    pods = json.loads(oc(args.namespace, "get", "pods", "-l", "app=canary-vllm", "-o", "json"))
    if any(
        item.get("status", {}).get("phase") not in ("Succeeded", "Failed")
        and any(
            container.get("resources", {}).get("limits", {}).get("nvidia.com/gpu", 0)
            for container in item.get("spec", {}).get("containers", [])
        )
        for item in pods.get("items", [])
    ):
        raise RuntimeError("Existing canary GPU Pods must finish terminating before a new run")
    claim = json.loads(oc(args.namespace, "get", "pvc", args.pvc, "-o", "json"))
    if (
        claim.get("status", {}).get("phase") != "Bound"
        or "ReadWriteMany" not in claim["spec"]["accessModes"]
    ):
        raise RuntimeError("The run requires a bound ReadWriteMany PVC")
    if getattr(args, "research_backend", "codex") == "claude-code":
        secret = json.loads(oc(args.namespace, "get", "secret", args.claude_secret, "-o", "json"))
        data = secret.get("data", {})
        if sum(bool(data.get(key)) for key in CLAUDE_SECRET_KEYS[:2]) != 1:
            raise RuntimeError(
                "Claude Secret needs exactly one of ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN"
            )
        return
    secret = json.loads(oc(args.namespace, "get", "secret", args.codex_secret, "-o", "json"))
    key = (
        "auth.json"
        if getattr(args, "codex_auth_mode", "api-key") == "codex-home"
        else "OPENAI_API_KEY"
    )
    if key not in secret.get("data", {}):
        raise RuntimeError(f"Codex Secret needs a {key} key")


def create(args, documents):
    created = []
    save_receipt(args, created)
    preflight(args)

    def create_owned(item):
        result = json.loads(
            oc(args.namespace, "create", "-f", "-", "-o", "json", input=json.dumps(item))
        )
        metadata = result.get("metadata", {})
        if (
            metadata.get("name") != item["metadata"]["name"]
            or metadata.get("namespace") != args.namespace
            or not metadata.get("uid")
        ):
            raise RuntimeError("Resource creation identity was not confirmed")
        created.append(
            {
                "kind": item["kind"],
                "name": metadata["name"],
                "namespace": args.namespace,
                "uid": metadata["uid"],
                "role": item["metadata"].get("labels", {}).get("canary-role"),
            }
        )
        save_receipt(args, created)
        return metadata["uid"]

    for item in documents:
        if item["kind"] in ("Job", "StatefulSet"):
            continue
        create_owned(item)
    probe = next(
        (
            item
            for item in documents
            if item["kind"] == "Job"
            and item["metadata"]["labels"]["canary-role"] == "research-preflight"
        ),
        None,
    )
    if probe is not None:
        probe_uid = create_owned(probe)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            observed = json.loads(
                oc(args.namespace, "get", "job", probe["metadata"]["name"], "-o", "json")
            )
            if observed.get("metadata", {}).get("uid") != probe_uid:
                raise RuntimeError(
                    "Claude Code preflight Job was replaced; no serving GPUs were requested"
                )
            status = observed.get("status", {})
            if status.get("succeeded"):
                break
            if status.get("failed"):
                raise RuntimeError("Claude Code preflight failed; no serving GPUs were requested")
            time.sleep(2)
        else:
            raise RuntimeError("Claude Code preflight timed out; no serving GPUs were requested")
    workload_document = next(
        item
        for item in documents
        if item["kind"] == "Job" and item["metadata"]["labels"]["canary-role"] == "workload"
    )
    create_owned(workload_document)
    deadline = time.monotonic() + getattr(args, "workload_ready_seconds", 900)
    workload = workload_document["metadata"]["name"]
    while time.monotonic() < deadline:
        result = subprocess.run(
            [
                "oc",
                "-n",
                args.namespace,
                "exec",
                f"job/{workload}",
                "--",
                "cat",
                f"/canary/runs/{args.run_id}/benchmark.json",
            ],
            text=True,
            capture_output=True,
            timeout=15,
        )
        if result.returncode == 0:
            status = json.loads(result.stdout)
            if status.get("status") == "waiting":
                break
            if status.get("status") == "failed":
                raise RuntimeError("The coding workload preflight failed")
        else:
            status = json.loads(oc(args.namespace, "get", "job", workload, "-o", "json"))
            if status.get("status", {}).get("failed"):
                raise RuntimeError(
                    "The coding workload preflight failed; inspect workload Job logs"
                )
        time.sleep(3)
    else:
        raise RuntimeError("The coding workload did not become ready; no GPUs were requested")
    for item in documents:
        if item["kind"] == "StatefulSet":
            create_owned(item)
    for item in documents:
        if item["kind"] == "Job" and item is not workload_document and item is not probe:
            create_owned(item)
    return created


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--image", required=True, help="Pinned serving and research image")
    parser.add_argument("--source-commit", required=True, help="Commit baked into the pinned image")
    parser.add_argument(
        "--runtime-prefix", help="Optional pre-staged source/tools path on the /canary PVC"
    )
    parser.add_argument("--workload-image", required=True, help="Prepared OpenCode workload image")
    parser.add_argument(
        "--workload-runtime", choices=("docker", "kubernetes"), default="kubernetes"
    )
    parser.add_argument("--workload-ready-seconds", type=int, default=900)
    parser.add_argument("--no-auto-publish", dest="auto_publish", action="store_false")
    parser.add_argument("--notes-remote", default=os.environ.get("CANARY_NOTES_REMOTE"))
    parser.add_argument(
        "--workload-entrypoint",
        required=False,
        help="Script inside the workload image that starts Docker, then execs its arguments",
    )
    parser.add_argument(
        "--pvc", required=True, help="Existing ReadWriteMany claim in the namespace"
    )
    parser.add_argument("--codex-secret", help="Existing Codex credential Secret")
    parser.add_argument("--claude-secret", help="Existing Claude credential Secret")
    parser.add_argument(
        "--git-secret",
        help="Optional note-repository deploy key Secret with id_ed25519 and trusted known_hosts",
    )
    parser.add_argument("--codex-auth-mode", choices=("api-key", "codex-home"), default="api-key")
    parser.add_argument(
        "--gpu-node-selector", required=True, help="Label KEY=VALUE for matching GPUs"
    )
    parser.add_argument("--gpu-kind", choices=list(GPU_KINDS), default="a100-80gb")
    parser.add_argument(
        "--model-path", required=True, help="Pinned model path inside serving image"
    )
    parser.add_argument("--benchmark-manifest", required=True, help="Pinned tasks path inside PVC")
    parser.add_argument("--opencode-binary", required=True, help="Pinned binary path inside PVC")
    parser.add_argument("--codex-model", default=CODEX_MODEL)
    add_research_backend_options(parser)
    parser.add_argument(
        "--live-rps",
        type=float,
        default=0.8,
        help="Offered live requests per second; capacity checks use twice this rate",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    documents = manifests(args)
    args.output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    for index, item in enumerate(documents):
        path = args.output_dir / f"{index:02d}-{item['kind'].lower()}.json"
        path.write_text(json.dumps(item, indent=2) + "\n")
        path.chmod(0o600)
    if args.submit:
        create(args, documents)
    print(f"Rendered {len(documents)} Kubernetes resources in {args.output_dir}")


if __name__ == "__main__":
    main()
