import asyncio
from types import SimpleNamespace

import pytest

from canary_vllm.coding_workload import agent_patch


@pytest.mark.parametrize(
    "error", [RuntimeError("agent exited 137"), RuntimeError("agent exited 1")]
)
async def test_nonzero_agent_exit_retains_patch_for_official_grading(tmp_path, error):
    commands = []

    async def execute(name, argv, **options):
        commands.append(argv)
        if argv[0] == "/opt/opencode":
            raise error
        return "diff --git a/fix.py b/fix.py\n" if argv[1] == "diff" else ""

    patch, failure = await agent_patch(
        SimpleNamespace(execute=execute), "task", {"base_commit": "base"}, tmp_path, "fix", 30, {}
    )
    assert patch.startswith("diff") and failure
    assert commands[-1] == ["git", "diff", "--binary", "base"]


async def test_agent_cancellation_does_not_start_grading(tmp_path):
    commands = []

    async def execute(name, argv, **options):
        commands.append(argv)
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await agent_patch(
            SimpleNamespace(execute=execute),
            "task",
            {"base_commit": "base"},
            tmp_path,
            "fix",
            30,
            {},
        )
    assert len(commands) == 1


async def test_timeout_does_not_collect_a_potentially_changing_remote_patch(tmp_path):
    commands = []

    async def execute(name, argv, **options):
        commands.append(argv)
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        await agent_patch(
            SimpleNamespace(execute=execute),
            "task",
            {"base_commit": "base"},
            tmp_path,
            "fix",
            30,
            {},
        )
    assert len(commands) == 1


async def test_failed_agent_without_patch_remains_failure(tmp_path):
    async def execute(name, argv, **options):
        if argv[0] == "/opt/opencode":
            raise RuntimeError("agent exited 1")
        return ""

    with pytest.raises(RuntimeError, match="no patch was produced"):
        await agent_patch(
            SimpleNamespace(execute=execute),
            "task",
            {"base_commit": "base"},
            tmp_path,
            "fix",
            30,
            {},
        )
