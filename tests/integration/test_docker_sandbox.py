"""Real Docker sandbox integration tests.

Verifies true container isolation, resource boundaries, and command execution
when a live Docker daemon is available. Automatically skipped if Docker is not
running on the host system.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from oswald.core.sandbox import DockerSandboxRuntime, SandboxConfig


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
