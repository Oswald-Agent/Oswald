"""Real Docker sandbox integration tests.

Verifies true container isolation, resource boundaries, and command execution
when a live Docker daemon is available. Automatically skipped if Docker is not
running on the host system.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from oswald.core.sandbox import DockerSandboxRuntime, SandboxConfig
from oswald.core.sandbox.docker_runtime import check_docker_available


def _is_docker_running() -> bool:
    """Check if Docker CLI exists and the daemon responds."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        res = subprocess.run(  # noqa: S603
            [docker_bin, "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


has_docker = _is_docker_running()


@pytest.mark.integration
@pytest.mark.skipif(not has_docker, reason="Live Docker daemon is not available")
async def test_real_docker_sandbox_lifecycle(tmp_path: Path) -> None:
    """Spins up a real Docker container, executes commands inside /workspace, and tears down."""
    workspace = tmp_path / "sandbox_workspace"
    workspace.mkdir()
    (workspace / "sample.py").write_text("print('OSWALD SANDBOX ACTIVE')", encoding="utf-8")

    config = SandboxConfig(
        task_id="int-test-1",
        workspace_path=workspace,
        image="python:3.12-slim",
    )

    runtime = DockerSandboxRuntime(config=config)

    async with runtime as sb:
        assert await sb.is_running()

        # Run python script from bind-mounted /workspace
        result = await sb.exec_command(["python", "sample.py"])
        assert result.exit_code == 0
        assert "OSWALD SANDBOX ACTIVE" in result.stdout

        # Dependency setup starts online by default, then agents run without networking.
        interfaces = [
            "python",
            "-c",
            "import socket; print(*[name for _, name in socket.if_nameindex()])",
        ]
        before = await sb.exec_command(interfaces)
        assert before.exit_code == 0
        assert set(before.stdout.split()) - {"lo"}

        await sb.isolate_network()
        after = await sb.exec_command(interfaces)
        assert after.exit_code == 0
        assert after.stdout.split() == ["lo"]

    # Ensure container is purged after context exit
    assert not await runtime.is_running()


@pytest.mark.integration
@pytest.mark.skipif(not has_docker, reason="Live Docker daemon is not available")
async def test_sealed_workspace_allows_host_edits_and_scratch(tmp_path: Path) -> None:
    """The runner sees host edits on a read-only mount and can use scratch files."""
    source = tmp_path / "test_sample.py"
    source.write_text("initial")
    config = SandboxConfig(
        task_id="int-sealed-workspace",
        workspace_path=tmp_path,
        image="python:3.12-slim",
    )
    async with DockerSandboxRuntime(config) as runtime:
        await runtime.seal_workspace()
        source.write_text("updated by host")
        result = await runtime.exec_command(
            ["python", "-c", "from pathlib import Path; print(Path('test_sample.py').read_text())"]
        )
        assert result.exit_code == 0
        assert result.stdout.strip() == "updated by host"
        denied = await runtime.exec_command(["touch", "test_sample.py"])
        assert denied.exit_code != 0
        assert "Read-only file system" in denied.stderr
        scratch = await runtime.exec_command(["touch", "/tmp/test-cache"])  # noqa: S108
        assert scratch.exit_code == 0


_READ_CGROUP_LIMITS_SCRIPT = """
import json
from pathlib import Path

cg = Path("/sys/fs/cgroup")
if (cg / "cpu.max").exists():
    cpu_parts = (cg / "cpu.max").read_text().strip().split()
    cpu_quota = None if cpu_parts[0] == "max" else int(cpu_parts[0])
    cpu_period = int(cpu_parts[1])
    mem_raw = (cg / "memory.max").read_text().strip()
    pids_raw = (cg / "pids.max").read_text().strip()
    version = 2
else:
    cpu_quota = int((cg / "cpu/cpu.cfs_quota_us").read_text().strip())
    cpu_period = int((cg / "cpu/cpu.cfs_period_us").read_text().strip())
    mem_raw = (cg / "memory/memory.limit_in_bytes").read_text().strip()
    pids_raw = (cg / "pids/pids.max").read_text().strip()
    version = 1

print(json.dumps({
    "cgroup_version": version,
    "cpu_quota": cpu_quota,
    "cpu_period": cpu_period,
    "memory_max": None if mem_raw == "max" else int(mem_raw),
    "pids_max": None if pids_raw == "max" else int(pids_raw),
}))
""".strip()


@pytest.mark.integration
@pytest.mark.skipif(not has_docker, reason="Live Docker daemon is not available")
async def test_docker_sandbox_enforces_default_resource_limits(tmp_path: Path) -> None:
    """Verify Docker host capabilities and effective default CPU, memory, and PID controls."""
    check_docker_available()

    workspace = tmp_path / "limits_workspace"
    workspace.mkdir()
    config = SandboxConfig(
        task_id="int-resource-limits",
        workspace_path=workspace,
        image="python:3.12-slim",
    )
    host_cpus = os.cpu_count()
    expected_cpus = (
        min(config.cpus, float(host_cpus)) if host_cpus and host_cpus > 0 else config.cpus
    )

    async with DockerSandboxRuntime(config=config) as runtime:
        _, inspect_out, _ = await runtime._run_docker(
            ["inspect", "--format", "{{json .HostConfig}}", runtime.container_name],
            timeout_seconds=10.0,
        )
        host_cfg = json.loads(inspect_out)
        assert host_cfg["Memory"] == 2 * 1024**3
        assert host_cfg["NanoCpus"] == round(expected_cpus * 1_000_000_000)
        assert host_cfg["PidsLimit"] == 512

        probe = await runtime.exec_command(["python3", "-c", _READ_CGROUP_LIMITS_SCRIPT])
        assert probe.exit_code == 0, probe.stderr
        limits = json.loads(probe.stdout)
        assert limits["cpu_quota"] is not None
        assert limits["cpu_quota"] > 0
        assert limits["cpu_quota"] / limits["cpu_period"] == pytest.approx(expected_cpus, rel=1e-3)
        assert limits["memory_max"] == 2 * 1024**3
        assert limits["pids_max"] == 512


@pytest.mark.integration
@pytest.mark.skipif(not has_docker, reason="Live Docker daemon is not available")
async def test_docker_sandbox_enforces_pids_ceiling_and_custom_limits(tmp_path: Path) -> None:
    """Verify bounded custom CPU, memory, and PID limits are actively enforced by the kernel."""
    workspace = tmp_path / "pids_workspace"
    workspace.mkdir()
    config = SandboxConfig(
        task_id="int-pids-enforce",
        workspace_path=workspace,
        image="python:3.12-slim",
        cpus=0.5,
        memory_limit="64m",
        pids_limit=32,
    )
    host_cpus = os.cpu_count()
    expected_cpus = (
        min(config.cpus, float(host_cpus)) if host_cpus and host_cpus > 0 else config.cpus
    )

    fork_probe = """
from contextlib import suppress
import subprocess

procs = []
hit_limit = False
try:
    for _ in range(48):
        try:
            procs.append(subprocess.Popen(["sleep", "5"]))
        except (BlockingIOError, OSError):
            hit_limit = True
            break
finally:
    for proc in procs:
        with suppress(ProcessLookupError):
            proc.terminate()
    for proc in procs:
        proc.wait(timeout=2)

assert hit_limit, f"expected pids-limit enforcement before {len(procs)} child processes"
print(f"enforced:{len(procs)}")
""".strip()

    async with DockerSandboxRuntime(config=config) as runtime:
        probe = await runtime.exec_command(["python3", "-c", _READ_CGROUP_LIMITS_SCRIPT])
        assert probe.exit_code == 0, probe.stderr
        limits = json.loads(probe.stdout)
        assert limits["cpu_quota"] is not None
        assert limits["cpu_quota"] > 0
        assert limits["cpu_quota"] / limits["cpu_period"] == pytest.approx(expected_cpus, rel=1e-3)
        assert limits["memory_max"] == 64 * 1024**2
        assert limits["pids_max"] == 32

        enforced = await runtime.exec_command(["python3", "-c", fork_probe], timeout_seconds=20.0)
        assert enforced.exit_code == 0, enforced.stderr
        assert "enforced:" in enforced.stdout
