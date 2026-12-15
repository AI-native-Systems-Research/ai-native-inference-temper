"""Namespace-scoped Kubernetes CLI access with projected-token rotation."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path


def delete_owned(run, namespace, resource, name, uid):
    """Delete one confirmed identity and wait for its dependent resources to disappear."""
    if resource not in ("pods", "jobs"):
        raise ValueError("Unsupported owned resource")
    prefix = "/api/v1" if resource == "pods" else "/apis/batch/v1"
    options = {
        "apiVersion": "v1",
        "kind": "DeleteOptions",
        "propagationPolicy": "Foreground",
        "preconditions": {"uid": uid},
    }
    result = run(
        "delete",
        f"--raw={prefix}/namespaces/{namespace}/{resource}/{name}",
        "-f",
        "-",
        input=json.dumps(options),
    )
    if result.returncode:
        return "EXIT" if resource == "pods" and "NotFound" in result.stderr else "UNKNOWN"
    deadline = time.monotonic() + 75
    while time.monotonic() < deadline:
        current = run("get", resource, name, "-o", "json")
        if current.returncode:
            return "EXIT" if "NotFound" in current.stderr else "UNKNOWN"
        if json.loads(current.stdout).get("metadata", {}).get("uid") != uid:
            return "EXIT"
        time.sleep(2)
    return "UNKNOWN"


def runtime_environment(prefix):
    environment = [
        {"name": "HOME", "value": "/tmp"},
        {"name": "XDG_CONFIG_HOME", "value": "/tmp/canary-config"},
        {"name": "XDG_DATA_HOME", "value": "/tmp/canary-data"},
        {"name": "XDG_CACHE_HOME", "value": "/tmp/canary-cache"},
    ]
    if not prefix:
        return environment
    path = Path(prefix)
    if not path.is_absolute() or not path.is_relative_to("/canary"):
        raise ValueError("Runtime prefix must be inside the shared /canary volume")
    return [
        *environment,
        {"name": "PYTHONPATH", "value": f"{prefix}/src:{prefix}/python"},
        {
            "name": "PATH",
            "value": f"{prefix}/bin:{prefix}/node/bin:/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        },
        {"name": "CANARY_K8S_RUNTIME_PREFIX", "value": str(path)},
    ]


class KubernetesClient:
    def __init__(self, namespace):
        self.namespace = namespace
        self.kubeconfig = self._in_cluster_kubeconfig()

    def _in_cluster_kubeconfig(self):
        host = os.environ.get("KUBERNETES_SERVICE_HOST")
        if not host:
            return None
        credentials = Path("/var/run/secrets/kubernetes.io/serviceaccount")
        server = f"https://{host}:{os.environ.get('KUBERNETES_SERVICE_PORT', '443')}"
        config = {
            "apiVersion": "v1",
            "kind": "Config",
            "clusters": [
                {
                    "name": "cluster",
                    "cluster": {
                        "server": server,
                        "certificate-authority": str(credentials / "ca.crt"),
                    },
                }
            ],
            "users": [{"name": "research", "user": {"tokenFile": str(credentials / "token")}}],
            "contexts": [
                {
                    "name": "research",
                    "context": {
                        "cluster": "cluster",
                        "user": "research",
                        "namespace": self.namespace,
                    },
                }
            ],
            "current-context": "research",
        }
        with tempfile.NamedTemporaryFile(
            mode="w", prefix="canary-kubeconfig-", delete=False
        ) as file:
            json.dump(config, file)
            path = file.name
        os.chmod(path, 0o600)
        atexit.register(os.unlink, path)
        return path

    def argv(self, *args):
        command = ["oc"]
        if self.kubeconfig:
            command += ["--kubeconfig", self.kubeconfig]
        return [*command, "--namespace", self.namespace, *args]

    def run(self, *args, input=None, timeout=30):
        return subprocess.run(
            self.argv(*args),
            input=input,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
