#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
smoke_dir="$(mktemp -d)"
trap 'rm -rf -- "$smoke_dir"' EXIT

cd "$project_dir"
uv build --wheel --out-dir "$smoke_dir/dist"
uv export --frozen --no-dev --no-emit-project --no-hashes -o "$smoke_dir/constraints.txt" >/dev/null
uv venv --python 3.12 "$smoke_dir/venv"
uv pip install --python "$smoke_dir/venv/bin/python" \
  --constraint "$smoke_dir/constraints.txt" "$smoke_dir"/dist/*.whl

cd "$smoke_dir"
unset PYTHONPATH
"$smoke_dir/venv/bin/python" - <<'PY'
import json
import os
import signal
import subprocess
import sys
import sysconfig
import time
from importlib.resources import files
from pathlib import Path

root = Path.cwd()
cli = Path(sys.executable).with_name("oswald")
output = root / "runs"
repo = root / "repo"
repo.mkdir()
for args in (
    ["init", "-q"],
    ["-c", "user.name=Wheel", "-c", "user.email=wheel@example.test",
     "commit", "-q", "--allow-empty", "-m", "Baseline"],
):
    subprocess.run(["git", *args], cwd=repo, check=True)

assert files("oswald.cli.tui").joinpath("oswald.tcss").is_file()
for agent in ("planner", "coder", "tester", "reviewer"):
    assert files("oswald.core.agents").joinpath("prompts", f"{agent}_system.md").is_file()

# Install only the deterministic Planner fixture into the isolated smoke-test venv.
Path(sysconfig.get_path("purelib"), "wheel_smoke_planner.py").write_text(
    """import asyncio
from pathlib import Path

from oswald.core.artifacts.models import PlanSpec

class Planner:
    async def run(self, data):
        if data.request == "Interrupt me":
            Path("planner.started").touch()
            await asyncio.Event().wait()
        waiting = data.request == "Need clarification"
        print("Planner fixture output goes to stderr")
        return PlanSpec(
            task_id=data.task_id,
            summary="Wheel plan",
            content="Verify installed plan review",
            has_open_questions=waiting,
            open_questions=["Which route?"] if waiting else [],
        )

def factory(workspace):
    return Planner()
""",
    encoding="utf-8",
)
common = ["--output", str(output), "--repo", str(repo)]
planner = ["--planner", "wheel_smoke_planner:factory"]

def invoke(code, *args):
    process = subprocess.run(
        [cli, *args, *common], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == code, (process.returncode, process.stdout, process.stderr)
    return json.loads(process.stdout)

help_result = subprocess.run([cli, "--help"], check=True, capture_output=True, text=True)
assert "--approve" in help_result.stdout

waiting = invoke(3, "Need clarification", *planner)
assert waiting["input_required"] == "clarification" and waiting["questions"] == ["Which route?"]
task_id = waiting["task_id"]
result = invoke(3, "continue", task_id, "--clarification", "Use /healthz", *planner)
assert result["input_required"] == "plan_approval"
assert result == invoke(3, "continue", task_id)
assert json.loads(Path(result["plan"]["path"]).read_text())["summary"] == "Wheel plan"
assert invoke(1, "continue", task_id, "--approve", "99:" + result["plan"]["sha256"])["error"]["code"] == "stale_checkpoint"
cancelled = invoke(130, "cancel", task_id)
assert cancelled["outcome"] == "CANCELLED" and cancelled["task_id"] == task_id
assert invoke(130, "cancel", task_id) == cancelled
assert invoke(130, "continue", task_id) == cancelled
assert Path(cancelled["report_path"]).is_file()

with subprocess.Popen(
    [cli, "Interrupt me", *planner, *common], stdin=subprocess.DEVNULL,
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
) as process:
    deadline = time.monotonic() + 25
    while not Path("planner.started").exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if not Path("planner.started").exists():
        process.kill()
        raise AssertionError(process.communicate())
    os.kill(process.pid, signal.SIGINT)
    stdout, stderr = process.communicate(timeout=20)
    assert process.returncode == 130, (process.returncode, stdout, stderr)
    interrupted = json.loads(stdout)
    assert interrupted["outcome"] == "CANCELLED" and interrupted["task_id"]
    report = json.loads(Path(interrupted["report_path"]).read_text())
    assert report["status"] == "CANCELLED"
    assert not Path(report["workspace_root"]).exists()

print("Installed wheel smoke test passed.")
PY
