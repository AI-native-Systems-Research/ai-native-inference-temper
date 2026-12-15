"""Delete only resource identities confirmed by a successful create response."""

import argparse
import json
import time
from pathlib import Path

from .artifacts import atomic_json
from .kubernetes_api import KubernetesClient

RESOURCES = {
    "Job": ("/apis/batch/v1", "jobs"),
    "StatefulSet": ("/apis/apps/v1", "statefulsets"),
    "ConfigMap": ("/api/v1", "configmaps"),
    "Secret": ("/api/v1", "secrets"),
    "Service": ("/api/v1", "services"),
    "ServiceAccount": ("/api/v1", "serviceaccounts"),
    "Role": ("/apis/rbac.authorization.k8s.io/v1", "roles"),
    "RoleBinding": ("/apis/rbac.authorization.k8s.io/v1", "rolebindings"),
}


def save_receipt(args, resources):
    value = {
        "version": 1,
        "namespace": args.namespace,
        "run_id": args.run_id,
        "resources": resources,
    }
    args.created_resources = list(resources)
    directory = getattr(args, "output_dir", None)
    if directory is not None:
        path = Path(directory) / "submission.receipt.json"
        atomic_json(path, value)
        path.chmod(0o600)


def cleanup(client, receipt, *, timeout=150):
    namespace, run_id = receipt["namespace"], receipt["run_id"]
    if receipt.get("version") != 1 or client.namespace != namespace:
        raise ValueError("Receipt namespace/version does not match the selected client")
    resources = receipt["resources"]

    def get(item):
        _, resource = RESOURCES[item["kind"]]
        result = client.run("get", resource, item["name"], "-o", "json")
        if result.returncode:
            if "NotFound" in result.stderr:
                return None
            raise RuntimeError("Unable to verify resource identity")
        metadata = json.loads(result.stdout)["metadata"]
        if (
            metadata.get("uid") != item["uid"]
            or metadata.get("labels", {}).get("canary-run") != run_id
        ):
            raise RuntimeError("Refusing cleanup of a replaced or foreign resource")
        return metadata

    # Validate all identities before making any deletion request.
    for item in resources:
        if item["namespace"] != namespace or item["kind"] not in RESOURCES or not item["uid"]:
            raise ValueError("Invalid resource identity in receipt")
        get(item)

    def order(item):
        if item["name"] == "canary-run-owner":
            return 4
        if item["kind"] == "Job":
            return {"research": 0, "workload": 1}.get(item.get("role"), 2)
        return 3 if item["kind"] == "StatefulSet" else 4

    ordered = sorted(resources, key=lambda item: (item["name"] == "canary-run-owner", order(item)))
    for item in ordered:
        if get(item) is None:
            continue
        prefix, resource = RESOURCES[item["kind"]]
        options = {
            "apiVersion": "v1",
            "kind": "DeleteOptions",
            "propagationPolicy": "Foreground",
            "preconditions": {"uid": item["uid"]},
        }
        result = client.run(
            "delete",
            f"--raw={prefix}/namespaces/{namespace}/{resource}/{item['name']}",
            "-f",
            "-",
            input=json.dumps(options),
        )
        if result.returncode and "NotFound" not in result.stderr:
            raise RuntimeError("UID-protected resource deletion was not confirmed")
        deadline = time.monotonic() + timeout
        while get(item) is not None:
            if time.monotonic() >= deadline:
                raise TimeoutError("Resource deletion did not complete")
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    cleanup(KubernetesClient(args.namespace), json.loads(args.receipt.read_text()))


if __name__ == "__main__":
    main()
