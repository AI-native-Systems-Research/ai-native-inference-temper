import json
from importlib.metadata import version
from types import SimpleNamespace

import pytest

from canary_vllm.task_runtimes import KubernetesTasks


def runtime(tmp_path):
    async def command(*args, **kwargs):
        return ""

    return KubernetesTasks(
        command, "canary-demo", "canary-owned", mount_path=tmp_path, run_id="owned-run"
    )


def test_coding_pod_mounts_only_its_workspace_and_inference_config(tmp_path):
    runner = runtime(tmp_path)
    task = {"image": "swebench/task@sha256:abc"}
    folder = tmp_path / "runs/owned-run/coding-tasks/001"
    pod = runner.pod("task-001", task, folder, tmp_path / "bin/opencode")
    spec = pod["spec"]
    assert spec["automountServiceAccountToken"] is False
    assert pod["metadata"]["labels"]["canary-run"] == "owned-run"
    mounts = spec["containers"][0]["volumeMounts"]
    assert {mount["subPath"] for mount in mounts if mount["name"] == "shared"} == {
        "runs/owned-run/coding-tasks/001/opencode.json",
        "bin/opencode",
    }
    assert {v["name"]: v for v in spec["volumes"]}["repository"] == {
        "name": "repository",
        "emptyDir": {},
    }
    assert spec["initContainers"][0]["volumeMounts"] == [
        {"name": "repository", "mountPath": "/workspace"}
    ]
    assert next(m for m in mounts if m["mountPath"] == "/testbed") == {
        "name": "repository",
        "mountPath": "/testbed",
        "subPath": "repo",
    }
    assert all(
        "nvidia.com/gpu" not in c.get("resources", {}).get("requests", {})
        for c in spec["containers"] + spec["initContainers"]
    )
    assert all(mount.get("readOnly") for mount in mounts if mount["mountPath"] != "/testbed")
    env = {item["name"]: item["value"] for item in spec["containers"][0]["env"]}
    assert env["PATH"].split(":")[0] == "/opt/miniconda3/envs/testbed/bin"
    assert env["CONDA_PREFIX"] == "/opt/miniconda3/envs/testbed"


def test_oracle_files_are_only_added_to_evaluation_pod(tmp_path):
    runner = runtime(tmp_path)
    task = {"image": "swebench/task@sha256:abc"}
    folder = tmp_path / "runs/owned-run/coding-tasks/001"
    agent = runner.pod("agent", task, folder, tmp_path / "bin/opencode")
    evaluator = runner.pod(
        "evaluation",
        task,
        folder / "evaluation",
        tmp_path / "bin/opencode",
        {"eval.sh": "/eval.sh", "patch.diff": "/tmp/patch.diff"},
    )
    assert "/eval.sh" not in {
        m["mountPath"] for m in agent["spec"]["containers"][0]["volumeMounts"]
    }
    eval_mounts = evaluator["spec"]["containers"][0]["volumeMounts"]
    assert any(
        m.get("subPath", "").endswith("/evaluation/eval.sh") and m["readOnly"] for m in eval_mounts
    )


async def test_failed_create_does_not_delete_an_existing_task_pod(tmp_path, monkeypatch):
    runner = runtime(tmp_path)
    calls = []

    def client(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(runner.client, "run", client)
    with pytest.raises(RuntimeError, match="creation was not confirmed"):
        await runner.start(
            "same-name", {"image": "image"}, tmp_path / "task", tmp_path / "bin/opencode"
        )
    assert len(calls) == 1 and calls[0][0] == "create"
    assert runner.names == {}


async def test_failed_task_start_removes_only_its_confirmed_pod(tmp_path, monkeypatch):
    runner = runtime(tmp_path)
    calls = []
    deleted = False

    def client(*args, **kwargs):
        nonlocal deleted
        calls.append(args)
        if args[0] == "create":
            pod = json.loads(kwargs["input"])
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {"metadata": {"name": pod["metadata"]["name"], "uid": "owned-uid"}}
                ),
            )
        if args[0] == "delete":
            deleted = True
            assert json.loads(kwargs["input"])["preconditions"] == {"uid": "owned-uid"}
            return SimpleNamespace(returncode=0, stdout="")
        if deleted:
            return SimpleNamespace(returncode=1, stdout="", stderr="NotFound")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"metadata": {"uid": "owned-uid"}, "status": {"phase": "Failed"}}),
        )

    monkeypatch.setattr(runner.client, "run", client)
    with pytest.raises(RuntimeError, match="failed during startup"):
        await runner.start("task", {"image": "image"}, tmp_path / "task", tmp_path / "bin/opencode")
    assert [args[0] for args in calls] == ["create", "get", "delete", "get"]
    assert "canary-task-" in calls[-2][1]
    assert runner.names == {}


async def test_task_start_waits_for_task_container_after_running_pod_phase(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    runner = runtime(tmp_path)
    reads = 0

    def client(*args, **kwargs):
        nonlocal reads
        if args[0] == "create":
            pod = json.loads(kwargs["input"])
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"metadata": {"name": pod["metadata"]["name"], "uid": "owned"}}),
            )
        assert args[0] == "get"
        reads += 1
        container = {
            "name": "task",
            "ready": False,
            "state": {"waiting": {"reason": "ContainerCreating"}},
        }
        if reads == 2:
            container = {"name": "task", "ready": True, "state": {"running": {}}}
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "metadata": {"uid": "owned"},
                    "status": {"phase": "Running", "containerStatuses": [container]},
                }
            ),
        )

    monkeypatch.setattr(runner.client, "run", client)
    monkeypatch.setattr("canary_vllm.task_runtimes.asyncio.sleep", AsyncMock())
    await runner.start("task", {"image": "image"}, tmp_path / "task", tmp_path / "bin/opencode")
    assert reads == 2 and runner.uids["task"] == "owned"


async def test_task_cleanup_accepts_already_gone_pods(tmp_path, monkeypatch):
    runner = runtime(tmp_path)
    runner.names["task"] = "canary-task-owned"
    runner.uids["task"] = "owned-uid"
    monkeypatch.setattr(
        runner.client,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="NotFound"),
    )
    await runner.stop("task")
    assert not runner.names and not runner.uids


async def test_task_exec_selects_container_without_mixing_default_warning_into_patch(tmp_path):
    from unittest.mock import AsyncMock

    runner = runtime(tmp_path)
    runner.names["task"] = "owned-pod"
    runner.command = AsyncMock(return_value="diff --git a/a.py b/a.py\n")
    assert await runner.execute("task", ["git", "diff"], timeout=30) == "diff --git a/a.py b/a.py\n"
    call = runner.command.call_args
    assert call.args[0][-7:] == ["exec", "owned-pod", "-c", "task", "--", "git", "diff"]
    assert call.kwargs == {"timeout": 30}


def test_task_owner_follows_workload_pod_without_controlling_its_job(tmp_path, monkeypatch):
    monkeypatch.setenv("CANARY_WORKLOAD_POD", "workload-owned")
    monkeypatch.setenv("CANARY_WORKLOAD_UID", "workload-uid")
    runner = runtime(tmp_path)
    pod = runner.pod("task", {"image": "image"}, tmp_path / "task", tmp_path / "bin/opencode")
    owner = pod["metadata"]["ownerReferences"][0]
    assert owner["kind"] == "Pod" and owner["uid"] == "workload-uid"
    assert not owner.get("controller") and not owner["blockOwnerDeletion"]


@pytest.fixture
def grading_case(tmp_path):
    # A local specification exercises the pinned official grader without fetching a dataset.
    assert version("swebench") == "3.0.15"
    row = {
        "instance_id": "astropy__astropy-local-grading-test",
        "repo": "astropy/astropy",
        "version": "5.1",
        "base_commit": "0" * 40,
        "test_patch": (
            "diff --git a/astropy/tests/test_canary.py b/astropy/tests/test_canary.py\n"
            "--- a/astropy/tests/test_canary.py\n"
            "+++ b/astropy/tests/test_canary.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
        ),
        "FAIL_TO_PASS": ["astropy/tests/test_canary.py::test_regression"],
        "PASS_TO_PASS": ["astropy/tests/test_canary.py::test_existing"],
    }
    manifest = tmp_path / "manifest"
    manifest.mkdir()
    (manifest / "evaluation.json").write_text(json.dumps([row]))
    directory = tmp_path / "runs/owned-run/coding-tasks/001"
    directory.mkdir(parents=True)
    prediction = {"instance_id": row["instance_id"], "model_patch": row["test_patch"]}
    return row, prediction, directory, manifest


@pytest.mark.parametrize(
    ("regression", "existing", "markers", "resolved"),
    [
        ("PASSED", "PASSED", True, True),
        ("FAILED", "PASSED", True, False),
        ("PASSED", "FAILED", True, False),
        ("PASSED", "PASSED", False, False),
    ],
)
async def test_native_grade_uses_pinned_official_parser_and_fresh_ephemeral_checkout(
    tmp_path, monkeypatch, grading_case, regression, existing, markers, resolved
):
    from swebench.harness.constants import END_TEST_OUTPUT, START_TEST_OUTPUT
    from swebench.harness.run_evaluation import GIT_APPLY_CMDS

    runner = runtime(tmp_path)
    row, prediction, directory, manifest = grading_case
    task = {**row, "image": "swebench/task@sha256:abc"}
    pods, commands, stopped = [], [], []

    async def start(name, task, folder, binary, files=None):
        pods.append(runner.pod(name, task, folder, binary, files))

    async def execute(name, argv, **options):
        commands.append(argv)
        if argv[0] != "/bin/bash":
            # Exercise the official fallback commands before a patch can be evaluated.
            if len(commands) < len(GIT_APPLY_CMDS):
                raise RuntimeError("Patch command rejected")
            return ""
        output = f"{regression} {row['FAIL_TO_PASS'][0]}\n{existing} {row['PASS_TO_PASS'][0]}\n"
        if markers:
            output = START_TEST_OUTPUT + "\n" + output + END_TEST_OUTPUT + "\n"
        options["log"].write(output)
        assert options["check"] is False
        return ""

    async def stop(name):
        stopped.append(name)

    monkeypatch.setattr(runner, "start", start)
    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(runner, "stop", stop)
    actual, path = await runner.grade(
        "task", task, prediction, directory, manifest, 30, tmp_path / "bin/opencode"
    )
    report = json.loads((directory / "evaluation/report.json").read_text())[row["instance_id"]]
    assert actual is resolved and report["resolved"] is resolved
    assert path == str(directory / "evaluation/report.json")
    assert report["patch_successfully_applied"] is markers
    assert commands[-1] == ["/bin/bash", "/eval.sh"]
    assert commands[-2][0] == "patch"
    assert stopped == ["task-evaluation"]
    spec = pods[0]["spec"]
    repo = next(v for v in spec["volumes"] if v["name"] == "repository")
    assert repo == {"name": "repository", "emptyDir": {}}
    assert spec["initContainers"][0]["volumeMounts"] == [
        {"name": "repository", "mountPath": "/workspace"}
    ]
    assert next(
        m for m in spec["containers"][0]["volumeMounts"] if m["mountPath"] == "/testbed"
    ) == {
        "name": "repository",
        "mountPath": "/testbed",
        "subPath": "repo",
    }
    assert (directory / "evaluation/eval.sh").is_file()
    assert (directory / "evaluation/patch.diff").read_text() == prediction["model_patch"]
    assert not (directory / "repo").exists()
    assert not (directory / "evaluation/repo").exists()


async def test_native_grade_rejected_patch_stops_evaluator_without_a_score(
    tmp_path, monkeypatch, grading_case
):
    from swebench.harness.run_evaluation import GIT_APPLY_CMDS

    runner = runtime(tmp_path)
    row, prediction, directory, manifest = grading_case
    commands, stopped = [], []

    async def start(*args, **kwargs):
        pass

    async def execute(name, argv, **options):
        commands.append(argv)
        raise RuntimeError("Patch rejected")

    async def stop(name):
        stopped.append(name)

    monkeypatch.setattr(runner, "start", start)
    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(runner, "stop", stop)
    with pytest.raises(RuntimeError, match="patch application failed"):
        await runner.grade(
            "task", row, prediction, directory, manifest, 30, tmp_path / "bin/opencode"
        )
    assert len(commands) == len(GIT_APPLY_CMDS)
    assert stopped == ["task-evaluation"]
    assert not (directory / "evaluation/report.json").exists()
