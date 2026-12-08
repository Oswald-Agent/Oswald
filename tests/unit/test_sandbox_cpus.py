"""Unit tests for clamping sandbox --cpus to host CPU count."""

from pathlib import Path

import pytest

from oswald.core.sandbox.docker_runtime import DockerSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig


@pytest.mark.parametrize(
    ("host_cpus", "configured_cpus", "expected_cpus"),
    [
        (1, 2.0, "1.0"),
        (4, 2.0, "2.0"),
        (None, 2.0, "2.0"),
        (1, 0.5, "0.5"),
    ],
)
async def test_docker_sandbox_clamps_cpus_to_host_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_cpus: int | None,
    configured_cpus: float,
    expected_cpus: str,
) -> None:
    """DockerSandboxRuntime.start clamps --cpus to os.cpu_count() so 1-CPU hosts succeed."""
    cfg = SandboxConfig(task_id="cpu-clamp", workspace_path=tmp_path, cpus=configured_cpus)
    runtime = DockerSandboxRuntime(cfg)

    captured_args: list[str] = []

    async def fake_run_docker(args: list[str], **kwargs: object) -> tuple[int, str, str]:
        if args and args[0] == "run":
            captured_args.extend(args)
            return 0, "container-id-123\n", ""
        return 0, "", ""

    monkeypatch.setattr("oswald.core.sandbox.docker_runtime.os.cpu_count", lambda: host_cpus)
    monkeypatch.setattr(runtime, "_run_docker", fake_run_docker)

    await runtime.start()

    idx = captured_args.index("--cpus")
    assert captured_args[idx + 1] == expected_cpus
