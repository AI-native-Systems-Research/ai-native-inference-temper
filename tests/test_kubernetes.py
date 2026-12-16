import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from canary_vllm.artifacts import read_json
from canary_vllm.kubernetes_jobs import KubernetesScheduler


def launcher():
    path = Path(__file__).resolve().parents[1] / "k8s/submit.py"
    spec = importlib.util.spec_from_file_location("k8s_submit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options(**changes):
    value = dict(
        namespace="canary-team",
        run_id="demo-001",
        image="registry.example/canary@sha256:abc",
        source_commit="a" * 40,
        workload_image="registry.example/workload@sha256:def",
        workload_entrypoint="/usr/local/bin/canary-workload-init",
        pvc="canary-rwx",
        codex_secret="canary-codex",
        gpu_node_selector="gpu.example/type=a100-80gb",
        gpu_kind="a100-80gb",
        model_path="/models/gemma/snapshot",
        benchmark_manifest="/canary/benchmark",
        opencode_binary="/canary/bin/opencode",
        codex_model="gpt-6-astra",
    )
    return SimpleNamespace(**(value | changes))


def test_manifests_request_two_serving_and_one_research_gpu():
    documents = launcher().manifests(options())
    jobs = {
        item["metadata"]["labels"]["canary-role"]: item
        for item in documents
        if item["kind"] == "Job"
    }
    assert set(jobs) == {"production", "research", "workload"}
    production = jobs["production"]["spec"]["template"]["spec"]
    for role in ("production", "research", "workload"):
        pod = jobs[role]["spec"]["template"]["spec"]
        assert "nvidia.com/gpu" not in pod["containers"][0]["resources"]["limits"]
    serving = [d for d in documents if d["kind"] == "StatefulSet"]
    assert {d["metadata"]["labels"]["canary-role"] for d in serving} == {"a", "b"}
    for replica in serving:
        assert replica["spec"]["replicas"] == 1
        assert replica["spec"]["updateStrategy"] == {"type": "OnDelete"}
        pod = replica["spec"]["template"]["spec"]
        assert pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == 1
        assert pod["nodeSelector"] == {"gpu.example/type": "a100-80gb"}
        mounts = pod["containers"][0]["volumeMounts"]
        assert next(m for m in mounts if m["mountPath"] == "/canary")["readOnly"]
        assert (
            next(m for m in mounts if m["mountPath"] == "/canary/runs/demo-001")["subPath"]
            == "runs/demo-001"
        )
        assert {"name": "shm", "mountPath": "/dev/shm"} in pod["containers"][0]["volumeMounts"]
        assert (
            next(v for v in pod["volumes"] if v["name"] == "shm")["emptyDir"]["medium"] == "Memory"
        )
    assert "--engine-a-url" in production["containers"][0]["command"]
    workload_command = jobs["workload"]["spec"]["template"]["spec"]["containers"][0]["command"]
    assert workload_command[0] == options().workload_entrypoint
    role = next(item for item in documents if item["kind"] == "Role")
    assert role["rules"] == [
        {"apiGroups": ["batch"], "resources": ["jobs"], "verbs": ["create", "get", "delete"]},
        {"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list"]},
    ]
    assert all(item["metadata"]["namespace"] == "canary-team" for item in documents)


def test_preflight_requires_idle_namespace_and_bound_shared_storage(monkeypatch):
    module = launcher()

    def fake_oc(namespace, *args):
        if args[1] == "jobs":
            return json.dumps({"items": []})
        if args[1] == "pvc":
            return json.dumps(
                {"status": {"phase": "Bound"}, "spec": {"accessModes": ["ReadWriteMany"]}}
            )
        return json.dumps({"data": {"OPENAI_API_KEY": "opaque"}})

    monkeypatch.setattr(module, "oc", fake_oc)
    module.preflight(options())
    monkeypatch.setattr(
        module,
        "oc",
        lambda namespace, *args: json.dumps({"items": [{"status": {"active": 1}}]}),
    )
    with pytest.raises(RuntimeError, match="already active"):
        module.preflight(options())


def test_worker_job_is_single_gpu_and_bounded(tmp_path):
    scheduler = KubernetesScheduler(
        namespace="canary-team",
        image="registry.example/canary@sha256:abc",
        pvc="canary-rwx",
        mount_path=tmp_path,
        gpu_selector={"gpu.example/type": "a100-80gb"},
    )
    root = tmp_path / "runs/demo-001"
    directory = root / "gpu-jobs/abc123"
    directory.mkdir(parents=True)
    manifest = json.loads(scheduler.render(root, directory, "a100-80gb", 90))
    spec = manifest["spec"]
    pod = spec["template"]["spec"]
    assert spec["parallelism"] == spec["completions"] == 1
    assert spec["backoffLimit"] == 0
    assert spec["activeDeadlineSeconds"] == 5400
    assert pod["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert pod["automountServiceAccountToken"] is False
    assert pod["nodeSelector"] == {"gpu.example/type": "a100-80gb"}
    assert all("OPENAI_API_KEY" != env["name"] for env in pod["containers"][0]["env"])
    assert {"name": "shm", "mountPath": "/dev/shm"} in pod["containers"][0]["volumeMounts"]
    with pytest.raises(ValueError, match="shared PVC"):
        scheduler.render(Path("/outside"), directory, "a100-80gb", 90)


@pytest.mark.parametrize("in_cluster", [False, True])
def test_worker_submission_receipt_and_release(tmp_path, monkeypatch, in_cluster):
    if in_cluster:
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "cluster.example.invalid")
    else:
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    scheduler = KubernetesScheduler(
        namespace="canary-team",
        image="image",
        pvc="canary-rwx",
        mount_path=tmp_path,
        gpu_selector={"gpu.example/type": "a100-80gb"},
    )
    root = tmp_path / "run"
    directory = root / "gpu-jobs/abc123"
    directory.mkdir(parents=True)
    script = directory / "worker.json"
    script.write_text(scheduler.render(root, directory, "a100-80gb", 1))
    calls = []
    deleted = False
    deletions = []

    def run(command, **kwargs):
        nonlocal deleted
        calls.append(command)
        if "create" in command:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"metadata": {"name": "canary-gpu-abc123", "uid": "owned-uid"}}),
            )
        if "get" in command:
            if deleted:
                return SimpleNamespace(returncode=1, stdout="", stderr="NotFound")
            if "pods" in command:
                return SimpleNamespace(
                    returncode=0, stdout=json.dumps({"items": [{"status": {"phase": "Running"}}]})
                )
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"metadata": {"uid": "owned-uid"}, "status": {"active": 1}}),
            )
        if "delete" in command:
            deleted = True
            deletions.append(json.loads(kwargs["input"]))
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("canary_vllm.kubernetes_api.subprocess.run", run)
    receipt = directory / "submission.json"
    assert scheduler.submit(script, receipt) == "canary-gpu-abc123"
    assert read_json(receipt)["job_id"] == "canary-gpu-abc123"
    assert scheduler.status("canary-gpu-abc123") == "RUN"
    assert scheduler.cancel("canary-gpu-abc123") == "EXIT"
    prefix = scheduler.client.argv()
    assert all(command[: len(prefix)] == prefix for command in calls)
    assert [command[len(prefix)] for command in calls] == ["create", "get", "get", "delete", "get"]
    assert deletions == [
        {
            "apiVersion": "v1",
            "kind": "DeleteOptions",
            "propagationPolicy": "Foreground",
            "preconditions": {"uid": "owned-uid"},
        }
    ]


def test_conflicting_gpu_job_is_never_adopted_or_deleted(tmp_path, monkeypatch):
    scheduler = KubernetesScheduler(
        namespace="canary-demo",
        image="base",
        pvc="owned",
        mount_path=tmp_path,
        gpu_selector={"gpu": "h100"},
    )
    script = tmp_path / "worker.json"
    script.write_text(
        scheduler.render(tmp_path / "run", tmp_path / "run/collision", "h100-80gb", 5)
    )
    receipt = tmp_path / "receipt.json"
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1, stdout="", stderr="AlreadyExists")

    monkeypatch.setattr(scheduler, "_oc", run)
    with pytest.raises(RuntimeError, match="reconciliation"):
        scheduler.submit(script, receipt)
    assert "job_id" not in read_json(receipt)
    assert scheduler.cancel("canary-gpu-collision") == "UNKNOWN"
    with pytest.raises(RuntimeError, match="reconciliation"):
        scheduler.submit(script, receipt)
    assert len(calls) == 1


def test_replaced_job_keeps_original_uid_precondition(tmp_path, monkeypatch):
    scheduler = KubernetesScheduler(
        namespace="canary-demo",
        image="base",
        pvc="owned",
        mount_path=tmp_path,
        gpu_selector={"gpu": "h100"},
    )
    scheduler.owned_jobs["canary-gpu-owned"] = "original-uid"
    deletes = []

    def run(*args, **kwargs):
        if args[0] == "delete":
            deletes.append(json.loads(kwargs["input"]))
            return SimpleNamespace(returncode=1, stdout="", stderr="Conflict")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"metadata": {"uid": "foreign-uid"}, "status": {"succeeded": 1}}),
        )

    monkeypatch.setattr(scheduler, "_oc", run)
    assert scheduler.status("canary-gpu-owned") == "UNKNOWN"
    assert scheduler.cancel("canary-gpu-owned") == "UNKNOWN"
    assert deletes[0]["preconditions"] == {"uid": "original-uid"}
    assert scheduler.owned_jobs["canary-gpu-owned"] == "original-uid"


@pytest.mark.parametrize(
    "kind, item",
    [
        ("statefulsets", {"spec": {"replicas": 1}}),
        (
            "pods",
            {
                "metadata": {"deletionTimestamp": "now"},
                "status": {"phase": "Running"},
                "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": 1}}}]},
            },
        ),
    ],
)
def test_orphan_serving_allocations_block_a_new_run(monkeypatch, kind, item):
    module = launcher()
    monkeypatch.setattr(
        module,
        "oc",
        lambda namespace, *args: json.dumps({"items": [item] if args[1] == kind else []}),
    )
    with pytest.raises(RuntimeError, match="Existing canary"):
        module.preflight(options())


def test_submission_waits_for_workload_before_allocating_gpus(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda args: None)
    created = []

    def run(command, **kwargs):
        if "create" in command:
            created.append(json.loads(kwargs["input"]))
            value = created[-1]
            value["metadata"]["uid"] = "uid-" + value["metadata"]["name"]
            return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"status": "failed"}),
            stderr="",
        )

    monkeypatch.setattr(module.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="workload preflight failed"):
        module.create(options(), module.manifests(options()))
    assert [
        item["metadata"]["labels"].get("canary-role") for item in created if item["kind"] == "Job"
    ] == ["workload"]
    assert not any(item["kind"] == "StatefulSet" for item in created)


def test_submission_starts_production_then_cpu_research_after_ready_workload(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda args: None)
    created = []

    def run(command, **kwargs):
        if "create" in command:
            created.append(json.loads(kwargs["input"]))
            value = created[-1]
            value["metadata"]["uid"] = "uid-" + value["metadata"]["name"]
            return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr="")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "waiting"}), stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)
    module.create(options(), module.manifests(options()))
    roles = [item["metadata"]["labels"].get("canary-role") for item in created]
    assert [role for role in roles if role] == ["workload", "a", "b", "production", "research"]


@pytest.mark.parametrize("probe_status", ["succeeded", "failed", "replaced"])
def test_claude_probe_gates_gpu_submission_and_confines_credentials(monkeypatch, probe_status):
    module = launcher()
    args = options(
        research_backend="claude-code",
        claude_model="glm-model",
        claude_secret="provider-secret",
        claude_binary="/canary/bin/claude",
        codex_secret=None,
    )
    docs = module.manifests(args)
    for document in docs:
        if document["kind"] not in ("Job", "StatefulSet"):
            continue
        role = document["metadata"]["labels"]["canary-role"]
        pod = document["spec"]["template"]["spec"]
        app = pod["containers"][0]
        assert "OPENAI_API_KEY" not in json.dumps(app["env"])
        has_claude_creds = "provider-secret" in json.dumps(app["env"])
        assert has_claude_creds == (role in {"research-preflight", "research"})
        if has_claude_creds:
            assert "/canary/bin/claude" in app["command"] and "glm-model" in app["command"]
            assert "nvidia.com/gpu" not in app["resources"]["limits"]
        if role == "research-preflight":
            assert pod["automountServiceAccountToken"] is False
    monkeypatch.setattr(module, "preflight", lambda args: None)
    roles = []

    def oc(namespace, *command, input=None):
        if command[0] == "create":
            item = json.loads(input)
            item["metadata"]["uid"] = "test-uid"
            if role := item["metadata"]["labels"].get("canary-role"):
                roles.append(role)
            return json.dumps(item)
        if command[:2] == ("get", "job"):
            assert command[2].endswith("-research-preflight")
            return json.dumps(
                {
                    "metadata": {"uid": "other-uid" if probe_status == "replaced" else "test-uid"},
                    "status": {probe_status: 1},
                }
            )
        assert command[0] == "exec"
        return '{"status": "waiting"}'

    monkeypatch.setattr(module, "oc", oc)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='{"status": "waiting"}'),
    )
    if probe_status == "succeeded":
        module.create(args, docs)
        assert roles == ["research-preflight", "workload", "a", "b", "production", "research"]
    else:
        with pytest.raises(RuntimeError, match="no serving GPUs were requested"):
            module.create(args, docs)
        assert roles == ["research-preflight"]


def test_atomic_run_owner_prevents_concurrent_submission(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda args: None)
    attempts = []

    def oc(namespace, *args, input=None):
        attempts.append(json.loads(input))
        raise RuntimeError("canary-run-owner already exists")

    monkeypatch.setattr(module, "oc", oc)
    with pytest.raises(RuntimeError, match="already exists"):
        module.create(options(), module.manifests(options()))
    assert [item["kind"] for item in attempts] == ["ConfigMap"]


def test_native_workload_and_private_codex_home_are_scoped_to_cpu_roles():
    docs = launcher().manifests(
        options(workload_runtime="kubernetes", codex_auth_mode="codex-home")
    )
    pods = {
        d["metadata"]["labels"]["canary-role"]: d["spec"]["template"]["spec"]
        for d in docs
        if d["kind"] == "Job"
    }
    research = pods["research"]
    assert research["initContainers"][0]["name"] == "codex-auth"
    assert any(e["name"] == "CODEX_HOME" for e in research["containers"][0]["env"])
    assert not any(e["name"] == "OPENAI_API_KEY" for e in research["containers"][0]["env"])
    assert not any(v.get("secret") for v in pods["production"]["volumes"])
    workload = pods["workload"]
    assert workload["automountServiceAccountToken"] is True
    assert workload["containers"][0]["command"][-2:] == ["--runtime", "kubernetes"]
    assert {
        "name": "CANARY_WORKLOAD_HOST",
        "value": "canary-demo-001-workload.canary-team.svc",
    } in workload["containers"][0]["env"]
    service = next(
        d for d in docs if d["kind"] == "Service" and d["metadata"]["name"].endswith("-workload")
    )
    assert service["spec"]["selector"]["canary-role"] == "workload"
    assert service["spec"]["ports"][0]["targetPort"] == 8767
    assert "nvidia.com/gpu" not in workload["containers"][0]["resources"]["limits"]


def test_staged_runtime_is_shared_by_cpu_roles_and_gpu_workers(tmp_path):
    prefix = "/canary/runtime-test"
    docs = launcher().manifests(options(workload_runtime="kubernetes", runtime_prefix=prefix))
    for doc in docs:
        if doc["kind"] == "Job":
            env = {
                item["name"]: item.get("value")
                for item in doc["spec"]["template"]["spec"]["containers"][0]["env"]
            }
            assert env["PYTHONPATH"] == prefix + "/src:" + prefix + "/python"
            assert env["HOME"] == "/tmp"
            assert env["XDG_DATA_HOME"].startswith("/tmp/")
    scheduler = KubernetesScheduler(
        namespace="canary-demo",
        image="base",
        pvc="owned",
        mount_path=tmp_path,
        gpu_selector={"gpu": "h100"},
        runtime_prefix=prefix,
    )
    worker = json.loads(scheduler.render(tmp_path / "run", tmp_path / "run/worker", "h100-80gb", 5))
    env = {
        item["name"]: item["value"]
        for item in worker["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["PYTHONPATH"] == prefix + "/src:" + prefix + "/python"
    assert env["HOME"] == "/tmp"
    with pytest.raises(ValueError, match="shared /canary"):
        launcher().manifests(options(runtime_prefix="/etc/runtime"))


def test_image_runtime_has_writable_home_without_source_overlay():
    docs = launcher().manifests(options(workload_runtime="kubernetes"))
    for doc in docs:
        if doc["kind"] in ("Job", "StatefulSet"):
            container = doc["spec"]["template"]["spec"]["containers"][0]
            assert container["command"][0] == "python3"
            env = {item["name"]: item.get("value") for item in container["env"]}
            assert env["HOME"] == "/tmp"
            assert env["XDG_CACHE_HOME"].startswith("/tmp/")


def test_configured_load_is_shared_by_production_and_research():
    docs = launcher().manifests(options(live_rps=0.2))
    policy = next(
        d for d in docs if d["kind"] == "ConfigMap" and "policy.json" in d.get("data", {})
    )
    assert json.loads(policy["data"]["policy.json"])["live_rps"] == 0.2
    for d in docs:
        if d["kind"] == "Job" and d["metadata"]["labels"]["canary-role"] in (
            "production",
            "research",
        ):
            container = d["spec"]["template"]["spec"]["containers"][0]
            assert "/canary-policy/policy.json" in container["command"]
            assert any(m["name"] == "policy" and m["readOnly"] for m in container["volumeMounts"])
    with pytest.raises(ValueError):
        launcher().manifests(options(live_rps=0))


@pytest.mark.parametrize("rps", [0, float("inf"), float("nan")])
def test_setup_rejects_invalid_traffic_rates_before_gpu_allocation(rps):
    with pytest.raises(ValueError, match="Positive rate"):
        launcher().manifests(options(live_rps=rps))


def test_research_worker_has_parent_identity_and_only_its_run_is_writable(tmp_path):
    owner = {
        "apiVersion": "v1",
        "kind": "Pod",
        "name": "research-owned",
        "uid": "parent-uid",
        "blockOwnerDeletion": False,
    }
    scheduler = KubernetesScheduler(
        namespace="canary-demo",
        image="base",
        pvc="owned",
        mount_path=tmp_path,
        gpu_selector={"gpu": "h100"},
        owner=owner,
    )
    root = tmp_path / "runs/owned"
    worker = json.loads(scheduler.render(root, root / "job", "h100-80gb", 5))
    assert worker["metadata"]["ownerReferences"] == [owner]
    mounts = worker["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    assert next(m for m in mounts if m["mountPath"] == str(tmp_path))["readOnly"]
    assert next(m for m in mounts if m["mountPath"] == str(root))["subPath"] == "runs/owned"


def test_note_repository_credentials_are_confined_to_cpu_research():
    docs = launcher().manifests(options(git_secret="note-repository-key"))
    for d in docs:
        if d["kind"] in ("Job", "StatefulSet"):
            role = d["metadata"]["labels"]["canary-role"]
            pod = d["spec"]["template"]["spec"]
            assert any(v["name"] == "git-auth" for v in pod["volumes"]) == (role == "research")
            assert any(e["name"] == "GIT_SSH_COMMAND" for e in pod["containers"][0]["env"]) == (
                role == "research"
            )
            if role == "research":
                command = next(
                    e["value"]
                    for e in pod["containers"][0]["env"]
                    if e["name"] == "GIT_SSH_COMMAND"
                )
                assert "StrictHostKeyChecking=yes" in command and "BatchMode=yes" in command


def test_active_job_with_pending_pod_reports_queued(tmp_path, monkeypatch):
    scheduler = KubernetesScheduler(
        namespace="canary-team",
        image="image",
        pvc="canary-rwx",
        mount_path=tmp_path,
        gpu_selector={"gpu.example/type": "h100-80gb"},
    )

    def oc(*args, **kwargs):
        result = (
            {"items": [{"status": {"phase": "Pending"}}]}
            if "pods" in args
            else {"status": {"active": 1}}
        )
        return SimpleNamespace(returncode=0, stdout=json.dumps(result))

    monkeypatch.setattr(scheduler, "_oc", oc)
    assert scheduler.status("canary-gpu-abc123") == "PEND"


def test_in_cluster_auth_uses_rotating_projected_token(monkeypatch, tmp_path):
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "cluster.example.invalid")
    scheduler = KubernetesScheduler(
        namespace="canary-team",
        image="image",
        pvc="canary-rwx",
        mount_path=tmp_path,
        gpu_selector={"gpu.example/type": "h100-80gb"},
    )
    config = json.loads(Path(scheduler.kubeconfig).read_text())
    assert config["users"][0]["user"] == {
        "tokenFile": "/var/run/secrets/kubernetes.io/serviceaccount/token"
    }
