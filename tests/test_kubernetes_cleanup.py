import json
from types import SimpleNamespace

import pytest

from canary_vllm.artifacts import read_json
from canary_vllm.kubernetes_cleanup import cleanup, save_receipt


def identity(name, kind="Job", role="research"):
    return {"name": name, "kind": kind, "role": role, "namespace": "team", "uid": "uid-" + name}


class Client:
    namespace = "team"

    def __init__(self, resources):
        self.resources = {item["name"]: dict(item) for item in resources}
        self.deletions = []

    def run(self, *args, input=None):
        if args[0] == "get":
            item = self.resources.get(args[2])
            if not item:
                return SimpleNamespace(returncode=1, stderr="NotFound", stdout="")
            metadata = {"uid": item["uid"], "labels": {"canary-run": "demo"}}
            return SimpleNamespace(
                returncode=0, stderr="", stdout=json.dumps({"metadata": metadata})
            )
        name = args[1].rsplit("/", 1)[1]
        options = json.loads(input)
        assert options["preconditions"]["uid"] == self.resources[name]["uid"]
        assert options["propagationPolicy"] == "Foreground"
        self.deletions.append(name)
        del self.resources[name]
        return SimpleNamespace(returncode=0, stderr="", stdout="")


def receipt(resources):
    return {"version": 1, "namespace": "team", "run_id": "demo", "resources": resources}


def test_cleanup_validates_all_identities_before_deleting():
    resources = [identity("first"), identity("replaced")]
    client = Client(resources)
    client.resources["replaced"]["uid"] = "foreign-uid"
    with pytest.raises(RuntimeError, match="replaced or foreign"):
        cleanup(client, receipt(resources))
    assert client.deletions == []


def test_cleanup_is_uid_protected_idempotent_and_releases_owner_last():
    resources = [
        identity("canary-run-owner", "ConfigMap"),
        identity("production", role="production"),
        identity("research"),
    ]
    client = Client(resources)
    cleanup(client, receipt(resources))
    assert client.deletions == ["research", "production", "canary-run-owner"]
    cleanup(client, receipt(resources))
    assert len(client.deletions) == 3


def test_empty_failed_submission_receipt_never_deletes_other_runs(tmp_path):
    args = SimpleNamespace(namespace="team", run_id="demo", output_dir=tmp_path)
    save_receipt(args, [])
    saved = read_json(tmp_path / "submission.receipt.json")
    client = Client([identity("canary-run-owner", "ConfigMap")])
    cleanup(client, saved)
    assert client.deletions == []
    assert (tmp_path / "submission.receipt.json").stat().st_mode & 0o777 == 0o600


def test_receipt_contains_identities_and_no_secret_values(tmp_path):
    args = SimpleNamespace(namespace="team", run_id="demo", output_dir=tmp_path)
    save_receipt(args, [identity("credential", "Secret")])
    saved = read_json(tmp_path / "submission.receipt.json")
    assert set(saved["resources"][0]) == {"name", "kind", "role", "namespace", "uid"}
    with pytest.raises(ValueError, match="namespace"):
        cleanup(Client([]), saved | {"namespace": "other-team"})
