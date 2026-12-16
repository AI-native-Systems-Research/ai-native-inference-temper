import sys

import pytest

from canary_vllm.claude_preflight import check_provider

FAKE_PROBE = r"""
import json
import os
import re
import sys
from pathlib import Path

assert "--no-session-persistence" in sys.argv
assert sys.argv[sys.argv.index("--tools") + 1] == "Read"
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
prompt = json.loads(sys.stdin.readline())["message"]["content"]
fixture = Path(re.search(r"Use Read on (.*?), then reply", prompt)[1])
challenge = fixture.read_text()
assert challenge not in prompt
mode = os.environ.get("PROBE_SCENARIO")
tool = {"type": "tool_use", "name": "Read", "id": "read-1",
        "input": {"file_path": str(fixture) if mode != "wrong_file" else "other"}}
result = {"type": "tool_result", "content": challenge, "is_error": mode == "failed",
          "tool_use_id": "read-1" if mode != "wrong_tool" else "read-2"}
for event in [
    {"type": "assistant", "message": {"content": [tool]}},
    {"type": "user", "message": {"content": [result]}},
    {"type": "result", "subtype": "success", "is_error": False,
     "result": challenge if mode != "wrong_reply" else "wrong"},
]:
    print(json.dumps(event), flush=True)
"""


@pytest.mark.parametrize(
    "scenario", ["success", "failed", "wrong_file", "wrong_tool", "wrong_reply"]
)
async def test_preflight_requires_the_matching_successful_read(tmp_path, monkeypatch, scenario):
    binary = tmp_path / "fake-claude"
    binary.write_text(f"#!{sys.executable}\n{FAKE_PROBE}")
    binary.chmod(0o700)
    monkeypatch.setenv("PROBE_SCENARIO", scenario)
    if scenario == "success":
        await check_provider(str(binary), "explicit-provider-model", timeout=5)
    else:
        with pytest.raises(RuntimeError, match="preflight failed"):
            await check_provider(str(binary), "explicit-provider-model", timeout=5)
