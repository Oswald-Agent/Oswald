"""Unit tests for workspace ownership alignment when Oswald runs as root."""

from pathlib import Path

import pytest

from oswald.core.sandbox.docker_runtime import DockerSandboxRuntime
from oswald.core.sandbox.models import SandboxConfig


async def test_root_host_chowns_workspace_to_sandbox_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When running as root (euid=0), start() chowns non-.git workspace entries to sandbox user."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".git").write_text("gitdir: /repo/.git/worktrees/t1\n", encoding="utf-8")

    cfg = SandboxConfig(task_id="root-test", workspace_path=tmp_path, user="1000:1000")
    runtime = DockerSandboxRuntime(cfg)

    chowned: list[tuple[Path, int, int]] = []

    def fake_chown(path: Path, uid: int, gid: int) -> None:
        chowned.append((Path(path), uid, gid))

    async def fake_run_docker(args: list[str], **kwargs: object) -> tuple[int, str, str]:
        if args and args[0] == "run":
            return 0, "container-id\n", ""
        return 0, "", ""

    monkeypatch.setattr("oswald.core.sandbox.docker_runtime.os.geteuid", lambda: 0, raising=False)
    monkeypatch.setattr("oswald.core.sandbox.docker_runtime.os.chown", fake_chown, raising=False)
    monkeypatch.setattr(runtime, "_run_docker", fake_run_docker)

    await runtime.start()

    chowned_paths = {p for p, _, _ in chowned}
    assert tmp_path in chowned_paths
    assert (tmp_path / "src") in chowned_paths
    assert (tmp_path / "src" / "app.py") in chowned_paths
    assert (tmp_path / ".git") not in chowned_paths
    assert all(uid == 1000 and gid == 1000 for _, uid, gid in chowned)


async def test_non_root_host_does_not_chown_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When running as non-root, start() must not call os.chown."""
    cfg = SandboxConfig(task_id="nonroot-test", workspace_path=tmp_path, user="1000:1000")
    runtime = DockerSandboxRuntime(cfg)

    chowned: list[object] = []

    async def fake_run_docker(args: list[str], **kwargs: object) -> tuple[int, str, str]:
        if args and args[0] == "run":
            return 0, "container-id\n", ""
        return 0, "", ""

    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.os.geteuid", lambda: 1000, raising=False
    )
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.os.chown",
        lambda *a: chowned.append(a),
        raising=False,
    )
    monkeypatch.setattr(runtime, "_run_docker", fake_run_docker)

    await runtime.start()
    assert chowned == []
