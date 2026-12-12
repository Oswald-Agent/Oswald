"""Docker-based hardened container execution runtime.

Launches and manages task-scoped Docker containers with restricted capabilities:
- Isolated networking (--network none)
- Dropped capabilities (--cap-drop ALL)
- Read-only root filesystem
- Dedicated memory and CPU ceilings
- Task worktree bind-mounted at /workspace
"""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, BinaryIO

import structlog

from oswald.core.sandbox.exceptions import (
    ContainerNotRunningError,
    SandboxError,
    SandboxTimeoutError,
)
from oswald.core.sandbox.models import ExecResult, SandboxConfig, SandboxStatus

_CLEANUP_CONFIRMED_MARKER = "OSWALD_CLEANUP_CONFIRMED"
_CLEANUP_TIMEOUT_SECONDS = 10.0

_EXEC_CLEANUP_SCRIPT = """
target="OSWALD_EXEC_ID=$1"
find_pids() {
    pids=""
    for p in /proc/[0-9]*; do
        pid="${p##*/}"
        [ "$pid" = "$$" ] && continue
        if [ -r "$p/environ" ] && tr '\\0' '\\n' < "$p/environ" 2>/dev/null | grep -Fx -- "$target" >/dev/null 2>&1; then
            pids="$pids $pid"
        fi
    done
    echo "$pids"
}
expand_children() {
    all="$1"
    changed=1
    while [ "$changed" -eq 1 ]; do
        changed=0
        for p in /proc/[0-9]*; do
            pid="${p##*/}"
            [ "$pid" = "$$" ] && continue
            case " $all " in *" $pid "*) continue ;; esac
            [ -r "$p/stat" ] || continue
            stat_line=$(cat "$p/stat" 2>/dev/null) || continue
            rest=${stat_line##*) }
            set -- $rest
            state=$1
            ppid=$2
            [ "$state" = "Z" ] && continue
            case " $all " in
                *" $ppid "*) all="$all $pid"; changed=1 ;;
            esac
        done
    done
    echo "$all"
}
pids=$(find_pids)
if [ -n "$pids" ]; then
    pids=$(expand_children "$pids")
    kill -TERM $pids 2>/dev/null || true
    sleep 0.2 2>/dev/null || sleep 1
    pids=$(find_pids)
    if [ -n "$pids" ]; then
        pids=$(expand_children "$pids")
        kill -KILL $pids 2>/dev/null || true
    fi
fi
attempt=0
while [ "$attempt" -lt 10 ]; do
    rem=$(find_pids)
    if [ -z "$rem" ]; then
        echo "OSWALD_CLEANUP_CONFIRMED"
        exit 0
    fi
    rem=$(expand_children "$rem")
    kill -KILL $rem 2>/dev/null || true
    sleep 0.1 2>/dev/null || sleep 1
    attempt=$((attempt + 1))
done
echo "OSWALD_CLEANUP_UNCONFIRMED:$rem"
exit 1
""".strip()


class StreamCollector:
    """Streams command output directly to disk if logs_dir is provided, else buffers in memory."""

    def __init__(
        self,
        logs_dir: Path | None = None,
        stream_name: str = "stdout",
        max_head: int = 2 * 1024 * 1024,
        max_tail: int = 3 * 1024 * 1024,
        max_total: int = 200 * 1024 * 1024,
        task_id: str = "",
    ) -> None:
        self._logs_dir = logs_dir
        self._stream_name = stream_name
        self._max_head = max_head
        self._max_tail = max_tail
        self._max_total = max_total
        self._task_id = task_id

        self.total_bytes = 0
        self._file: BinaryIO | None = None
        self._file_path: Path | None = None
        self.log_filename: str | None = None
        self._mem_buffer: bytearray | None = bytearray() if logs_dir is None else None

    def _ensure_no_symlinks(self, target: Path) -> None:
        if self._logs_dir is None:
            return
        for candidate in (target, self._logs_dir, self._logs_dir.parent):
            if candidate.is_symlink():
                raise SandboxError(
                    f"Refusing to access symlinked log path: {candidate}",
                    task_id=self._task_id,
                )

    def _open_log_file(self) -> BinaryIO:
        if self._logs_dir is None:
            raise SandboxError("Logs directory is not configured", task_id=self._task_id)
        self._ensure_no_symlinks(self._logs_dir)
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_no_symlinks(self._logs_dir)

        timestamp = time.time_ns()
        prefix = f"{self._task_id}_" if self._task_id else ""
        self.log_filename = f"exec_{prefix}{timestamp}_{self._stream_name}.log"
        self._file_path = self._logs_dir / self.log_filename

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self._file_path, flags, 0o600)
        except OSError as exc:
            raise SandboxError(
                f"Failed to safely open log file '{self._file_path}': {exc}",
                task_id=self._task_id,
            ) from exc
        return os.fdopen(fd, "wb")

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return

        self.total_bytes += len(chunk)
        if self.total_bytes > self._max_total:
            self.close()
            raise SandboxError(
                f"Command output exceeded limit of {self._max_total} bytes",
                task_id=self._task_id,
            )

        if self._logs_dir is not None:
            if self._file is None:
                self._file = self._open_log_file()
            self._file.write(chunk)
        elif self._mem_buffer is not None:
            self._mem_buffer.extend(chunk)

    def close(self) -> None:
        if self._file is not None:
            if not self._file.closed:
                self._file.close()
            self._file = None

    def get_output(self, container_logs_prefix: str = "/workspace/.oswald/logs") -> str:
        self.close()

        if self._logs_dir is None and self._mem_buffer is not None:
            return self._mem_buffer.decode("utf-8", errors="replace")

        if self._file_path is None or not self._file_path.exists():
            return ""

        self._ensure_no_symlinks(self._file_path)
        read_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._file_path, read_flags)
        with os.fdopen(fd, "rb") as f:
            if self.total_bytes <= (self._max_head + self._max_tail):
                return f.read().decode("utf-8", errors="replace")
            head_bytes = f.read(self._max_head)
            f.seek(self.total_bytes - self._max_tail)
            tail_bytes = f.read(self._max_tail)

        head_str = head_bytes.decode("utf-8", errors="replace")
        tail_str = tail_bytes.decode("utf-8", errors="replace")
        omitted = self.total_bytes - self._max_head - self._max_tail
        container_path = f"{container_logs_prefix}/{self.log_filename}"

        marker = f"\n\n[... {omitted:,} bytes omitted. Full log saved to {container_path} ...]\n\n"
        return f"{head_str}{marker}{tail_str}"

    def __enter__(self) -> "StreamCollector":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()


async def run_docker_command(
    args: Sequence[str],
    docker_bin: str = "docker",
    timeout_seconds: float = 120.0,
    check: bool = False,
) -> tuple[int, str, str]:
    """Execute raw docker command asynchronously via authorized docker runtime module."""
    cmd = [docker_bin, *args]
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_seconds
        )
        exit_code = proc.returncode if proc.returncode is not None else 1
        return (
            exit_code,
            stdout_bytes.decode(errors="replace"),
            stderr_bytes.decode(errors="replace"),
        )
    except BaseException as exc:
        if proc is not None and proc.returncode is None:
            with suppress(Exception):
                proc.kill()
            with suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=5.0)
        if isinstance(exc, asyncio.CancelledError):
            raise
        if check:
            raise SandboxError(f"Docker command failed: {' '.join(cmd)}: {exc}") from exc
        return 1, "", str(exc)


class DockerSandboxRuntime:
    """Hardened Docker sandbox implementation conforming to SandboxRuntime protocol."""

    def __init__(
        self,
        config: SandboxConfig,
        docker_bin: str | None = None,
    ) -> None:
        self._config = config
        self._python_setup_active = config.python_setup
        self._docker_bin = docker_bin or shutil.which("docker") or "docker"
        self._workspace_path = Path(config.workspace_path).resolve()
        self._status: SandboxStatus = SandboxStatus.PENDING
        self._empty_git_file: Path | None = None
        self._image_digest: str = ""
        self._log = structlog.get_logger(
            component="sandbox.docker",
            task_id=config.task_id,
        )

    @property
    def config(self) -> SandboxConfig:
        """Retrieve sandbox configuration."""
        return self._config

    @property
    def status(self) -> SandboxStatus:
        """Current lifecycle status."""
        return self._status

    @property
    def image_digest(self) -> str:
        """Resolved image ID/digest for the running container."""
        return self._image_digest

    @property
    def container_name(self) -> str:
        """Deterministic container name for the task."""
        return f"oswald-sandbox-{self._config.task_id}"

    @staticmethod
    async def _drain_stream(stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        with suppress(Exception):
            while await stream.read(64 * 1024):
                pass

    async def _read_stream(
        self,
        stream: asyncio.StreamReader | None,
        collector: StreamCollector,
    ) -> None:
        if stream is None:
            return
        with collector:
            while chunk := await stream.read(64 * 1024):
                collector.feed(chunk)

    async def _run_docker(
        self,
        args: Sequence[str],
        timeout_seconds: float = 30.0,
        check: bool = True,
        logs_dir: Path | None = None,
    ) -> tuple[int, str, str]:
        """Execute a docker CLI command asynchronously."""
        cmd = [self._docker_bin, *args]

        out_collector = StreamCollector(
            logs_dir=logs_dir,
            stream_name="stdout",
            max_head=self._config.max_head_bytes,
            max_tail=self._config.max_tail_bytes,
            max_total=self._config.max_total_output_bytes,
            task_id=self._config.task_id,
        )
        err_collector = StreamCollector(
            logs_dir=logs_dir,
            stream_name="stderr",
            max_head=self._config.max_head_bytes,
            max_tail=self._config.max_tail_bytes,
            max_total=self._config.max_total_output_bytes,
            task_id=self._config.task_id,
        )

        proc: asyncio.subprocess.Process | None = None
        out_task: asyncio.Task[None] | None = None
        err_task: asyncio.Task[None] | None = None

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out_task = asyncio.create_task(self._read_stream(proc.stdout, out_collector))
            err_task = asyncio.create_task(self._read_stream(proc.stderr, err_collector))
            await asyncio.wait_for(
                asyncio.gather(proc.wait(), out_task, err_task),
                timeout=timeout_seconds,
            )
        except (TimeoutError, asyncio.CancelledError, SandboxError) as exc:
            if proc is not None and proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            for task in (out_task, err_task):
                if task is not None and not task.done():
                    task.cancel()
            if out_task or err_task:
                await asyncio.gather(
                    *(t for t in (out_task, err_task) if t is not None),
                    return_exceptions=True,
                )
            out_collector.close()
            err_collector.close()
            if proc is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        asyncio.gather(
                            proc.wait(),
                            self._drain_stream(proc.stdout),
                            self._drain_stream(proc.stderr),
                            return_exceptions=True,
                        ),
                        timeout=5.0,
                    )
            if isinstance(exc, TimeoutError):
                raise SandboxTimeoutError(
                    f"Docker command timed out after {timeout_seconds}s: {' '.join(cmd)}",
                    task_id=self._config.task_id,
                ) from exc
            raise
        except OSError as exc:
            out_collector.close()
            err_collector.close()
            raise SandboxError(
                f"Failed to execute docker binary '{self._docker_bin}': {exc}",
                task_id=self._config.task_id,
            ) from exc

        stdout = out_collector.get_output()
        stderr = err_collector.get_output()
        exit_code = proc.returncode if proc.returncode is not None else 1

        if check and exit_code != 0:
            raise SandboxError(
                f"Docker command failed ({exit_code}): {' '.join(cmd)}\nStderr: {stderr.strip()}",
                task_id=self._config.task_id,
                details=stderr.strip(),
            )

        return exit_code, stdout, stderr

    def _ensure_workspace_ownership(self) -> None:
        """When running as root, align workspace ownership with the non-root container UID:GID."""
        if getattr(os, "geteuid", lambda: 1000)() != 0:
            return
        chown = getattr(os, "chown", None)
        if chown is None or ":" not in self._config.user:
            return
        uid_str, _, gid_str = self._config.user.partition(":")
        if not (uid_str.isdigit() and gid_str.isdigit()):
            return
        uid, gid = int(uid_str), int(gid_str)
        if uid == 0 and gid == 0:
            return

        chown(self._workspace_path, uid, gid)
        for root_dir, dirs, files in os.walk(self._workspace_path, followlinks=False):
            dirs[:] = [d for d in dirs if d != ".git"]
            for name in dirs:
                entry = Path(root_dir) / name
                if not entry.is_symlink():
                    chown(entry, uid, gid)
            for name in files:
                if name == ".git":
                    continue
                entry = Path(root_dir) / name
                if not entry.is_symlink():
                    chown(entry, uid, gid)

    async def start(self) -> None:
        """Create and start the isolated Docker container."""
        if not self._workspace_path.is_dir():
            raise SandboxError(
                f"Workspace path does not exist or is not a directory: {self._workspace_path}",
                task_id=self._config.task_id,
            )

        await asyncio.to_thread(self._ensure_workspace_ownership)

        # Ensure any leftover container from previous runs is purged
        await self._run_docker(["rm", "-f", self.container_name], check=False)

        # Workspace path for Docker volume mounting
        workspace_access = "ro" if self._config.read_only_workspace else "rw"
        workspace_mount = f"{self._workspace_path}:/workspace:{workspace_access}"

        # Build hardened security run arguments
        run_args: list[str] = [
            "run",
            "-d",
            "--init",
            "--name",
            self.container_name,
            "-w",
            "/workspace",
            "-e",
            "HOME=/tmp",
            "-v",
            workspace_mount,
            "--memory",
            self._config.memory_limit,
            "--cpus",
            str(
                min(self._config.cpus, float(host_cpus))
                if (host_cpus := os.cpu_count()) and host_cpus > 0
                else self._config.cpus
            ),
            "--pids-limit",
            str(self._config.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
        ]

        # Python provisions into tmpfs with a read-only workspace, then isolates in place.
        if self._config.network_disabled or (
            self._config.read_only_workspace and not self._python_setup_active
        ):
            run_args.extend(["--network", "none"])
        if self._config.network_disabled:
            run_args.extend(["--pull", "never"])

        if self._config.python_setup:
            run_args.extend(["--entrypoint", "/bin/sleep", "--no-healthcheck"])

        if self._config.read_only_root:
            run_args.append("--read-only")

        if self._config.user:
            run_args.extend(["--user", self._config.user])

        for path, opts in self._config.tmpfs_mounts.items():
            if path != "/workspace/.git":
                run_args.extend(["--tmpfs", f"{path}:{opts}"])

        if self._config.dependency_cache is not None:
            dependency_cache = self._config.dependency_cache
            await asyncio.to_thread(dependency_cache.mkdir, parents=True, exist_ok=True)
            if dependency_cache.is_symlink():
                raise SandboxError("Dependency cache path must be a directory")
            chown = getattr(os, "chown", None)
            if (
                chown is not None
                and hasattr(os, "geteuid")
                and os.geteuid() == 0
                and ":" in self._config.user
            ):
                uid, gid = map(int, self._config.user.split(":", 1))
                await asyncio.to_thread(chown, dependency_cache, uid, gid)
            run_args.extend(
                [
                    "-v",
                    f"{dependency_cache}:/oswald-cache:rw",
                    "-e",
                    "GOPATH=/oswald-cache/go",
                    "-e",
                    "CARGO_HOME=/oswald-cache/cargo",
                    "-e",
                    "ZIG_GLOBAL_CACHE_DIR=/oswald-cache/zig",
                ]
            )
        if self._config.read_only_workspace:
            run_args.extend(
                [
                    "-e",
                    "CARGO_TARGET_DIR=/tmp/oswald-target",
                    "-e",
                    "ZIG_LOCAL_CACHE_DIR=/tmp/oswald-zig-local",
                ]
            )

        # Mount immutable read-only host package caches
        for host_dir, container_mount in self._config.host_cache_mounts.items():
            run_args.extend(["-v", f"{host_dir}:{container_mount}:ro"])

        # Mask /workspace/.git to eliminate host Git hook tampering.
        # In a git worktree, /workspace/.git is a pointer file; mounting tmpfs directly
        # onto a file fails in runc with ENOTDIR. For files, mask with a read-only bind mount
        # of an empty host file (cross-platform, unlike /dev/null on Windows).
        # When .git is a directory or absent, mask with an empty read-only tmpfs.
        git_target = self._workspace_path / ".git"
        if git_target.is_file():
            empty_git_file = self._ensure_empty_git_file()
            run_args.extend(["-v", f"{empty_git_file}:/workspace/.git:ro"])
        else:
            run_args.extend(["--tmpfs", "/workspace/.git:ro"])

        # Base image and keep-alive command
        run_args.append(self._config.image)
        run_args.extend(["infinity"] if self._config.python_setup else ["sleep", "infinity"])

        self._log.info(
            "sandbox.starting",
            container=self.container_name,
            image=self._config.image,
            workspace=str(self._workspace_path),
        )

        try:
            await self._run_docker(run_args, timeout_seconds=60.0)
            self._status = SandboxStatus.RUNNING
            _, image_out, _ = await self._run_docker(
                ["inspect", "--format", "{{.Image}}", self.container_name],
                timeout_seconds=10.0,
                check=False,
            )
            self._image_digest = image_out.strip()
            printenv = "/usr/bin/printenv" if self._config.python_setup else "printenv"
            _, path_out, _ = await self._run_docker(
                ["exec", self.container_name, printenv, "PATH"],
                timeout_seconds=10.0,
                check=False,
            )
            base_path = path_out.strip() or "/usr/local/bin:/usr/bin:/bin"
            if self._config.python_setup:
                image_dirs = [
                    item
                    for item in base_path.split(":")
                    if item.startswith("/")
                    and item.split("/")[1] not in {"workspace", "tmp"}
                    and ".." not in item.split("/")
                ]
                self._default_path = ":".join(image_dirs) or "/usr/local/bin:/usr/bin:/bin"
            else:
                self._default_path = (
                    f"/workspace/.venv/bin:/workspace/node_modules/.bin:{base_path}"
                )
        except asyncio.CancelledError:
            self._status = SandboxStatus.FAILED
            await self._run_docker(["rm", "-f", self.container_name], check=False)
            raise
        except Exception as exc:
            self._status = SandboxStatus.FAILED
            await self._run_docker(["rm", "-f", self.container_name], check=False)
            raise SandboxError(
                f"Failed to launch sandbox container for task '{self._config.task_id}': {exc}",
                task_id=self._config.task_id,
            ) from exc

    async def exec_command(
        self,
        cmd: list[str],
        timeout_seconds: float = 120.0,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute command inside container /workspace and return output."""
        if self._status != SandboxStatus.RUNNING:
            raise ContainerNotRunningError(
                f"Cannot execute command: sandbox container '{self.container_name}' is not running",
                task_id=self._config.task_id,
            )

        exec_id = uuid.uuid4().hex
        exec_args = ["exec", "-i", "-w", "/workspace"]
        if self._python_setup_active:
            # Only provisioning runs here. Root owns the venv in the sandbox tmpfs.
            exec_args.extend(["--user", "0:0"])

        if not env or "PATH" not in env:
            default_path = getattr(self, "_default_path", None)
            if default_path:
                exec_args.extend(["-e", f"PATH={default_path}"])

        if env:
            for k, v in env.items():
                if k == "OSWALD_EXEC_ID":
                    continue
                exec_args.extend(["-e", f"{k}={v}"])

        exec_args.extend(["-e", f"OSWALD_EXEC_ID={exec_id}"])
        exec_args.append(self.container_name)
        exec_args.extend(cmd)

        start_time = time.perf_counter()
        logs_dir = (
            self._config.report_dir / "logs"
            if self._config.report_dir is not None
            else self._workspace_path / ".oswald" / "logs"
        )
        try:
            exit_code, stdout, stderr = await self._run_docker(
                exec_args,
                timeout_seconds=timeout_seconds,
                check=False,
                logs_dir=logs_dir,
            )
        except SandboxTimeoutError:
            command_stopped = await self._terminate_exec_command(exec_id)
            if command_stopped and await self.is_running():
                # Command-level termination confirmed; keep container running so agents can recover.
                raise SandboxTimeoutError(
                    f"Command timed out after {timeout_seconds}s: {' '.join(cmd)}",
                    task_id=self._config.task_id,
                ) from None

            confirmed_container_stop = await self._force_stop_and_confirm_container()
            self._status = SandboxStatus.FAILED
            if not confirmed_container_stop:
                raise SandboxError(
                    f"Command timed out after {timeout_seconds}s and process termination could not be "
                    f"confirmed for container '{self.container_name}' "
                    f"(workspace '{self._workspace_path}'): {' '.join(cmd)}",
                    task_id=self._config.task_id,
                ) from None
            raise SandboxTimeoutError(
                f"Command timed out after {timeout_seconds}s (container '{self.container_name}' "
                f"stopped after unconfirmed command cleanup): {' '.join(cmd)}",
                task_id=self._config.task_id,
            ) from None
        except asyncio.CancelledError:
            with suppress(Exception):
                await self._force_stop_and_confirm_container()
            self._status = SandboxStatus.FAILED
            raise
        except SandboxError as exc:
            confirmed_container_stop = False
            with suppress(Exception):
                confirmed_container_stop = await self._force_stop_and_confirm_container()
            self._status = SandboxStatus.FAILED
            if not confirmed_container_stop:
                raise SandboxError(
                    f"Sandbox command failed and container termination could not be confirmed for "
                    f"container '{self.container_name}' (workspace '{self._workspace_path}'): {exc}",
                    task_id=self._config.task_id,
                    details=exc.details,
                ) from exc
            raise
        duration = time.perf_counter() - start_time

        stderr_lower = stderr.lower()
        if (
            exit_code != 0
            and "error response from daemon:" in stderr_lower
            and ("is not running" in stderr_lower or "no such container" in stderr_lower)
        ):
            self._status = SandboxStatus.STOPPED
            raise ContainerNotRunningError(
                f"Cannot execute command: sandbox container '{self.container_name}' is not running: {stderr.strip()}",
                task_id=self._config.task_id,
            )

        return ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
        )

    def _ensure_empty_git_file(self) -> Path:
        """Create and return an empty host file used to mask worktree .git files."""
        if self._empty_git_file is not None and self._empty_git_file.exists():
            return self._empty_git_file

        if self._config.report_dir is not None:
            candidate = self._config.report_dir / ".empty_git"
        else:
            candidate = Path(tempfile.gettempdir()) / f"oswald-empty-git-{self._config.task_id}"

        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_bytes(b"")
        self._empty_git_file = candidate
        return candidate

    async def _terminate_exec_command(self, exec_id: str) -> bool:
        """Terminate processes tagged with exec_id inside the container and confirm exit."""
        try:
            exit_code, stdout, _ = await self._run_docker(
                [
                    "exec",
                    self.container_name,
                    "sh",
                    "-c",
                    _EXEC_CLEANUP_SCRIPT,
                    "oswald-cleanup",
                    exec_id,
                ],
                timeout_seconds=_CLEANUP_TIMEOUT_SECONDS,
                check=False,
            )
        except (SandboxError, OSError):
            return False
        return exit_code == 0 and _CLEANUP_CONFIRMED_MARKER in stdout

    async def _force_stop_and_confirm_container(self) -> bool:
        """Kill the container and confirm via docker inspect that it is no longer running."""
        with suppress(SandboxError, OSError):
            await self._run_docker(
                ["kill", self.container_name],
                timeout_seconds=_CLEANUP_TIMEOUT_SECONDS,
                check=False,
            )
        try:
            exit_code, stdout, stderr = await self._run_docker(
                ["inspect", "-f", "{{.State.Running}}", self.container_name],
                timeout_seconds=_CLEANUP_TIMEOUT_SECONDS,
                check=False,
            )
        except (SandboxError, OSError):
            return False
        if exit_code == 0:
            return stdout.strip().lower() == "false"
        return "no such container" in stderr.lower()

    async def stop(self) -> None:
        """Terminate and remove the sandbox container."""
        self._log.info("sandbox.stopping", container=self.container_name)
        try:
            exit_code, _, stderr = await self._run_docker(
                ["rm", "-f", self.container_name], check=False
            )
        except (SandboxError, asyncio.CancelledError):
            self._status = SandboxStatus.FAILED
            raise
        if self._empty_git_file is not None and self._config.report_dir is None:
            with suppress(OSError):
                self._empty_git_file.unlink(missing_ok=True)
        if exit_code != 0 and "no such container" not in stderr.lower():
            self._status = SandboxStatus.FAILED
            raise SandboxError(
                f"Failed to remove sandbox container '{self.container_name}': {stderr.strip()}",
                task_id=self._config.task_id,
            )
        self._status = SandboxStatus.STOPPED

    async def seal_workspace(self) -> None:
        """Recreate the sandbox with a read-only workspace and networking disabled."""
        if self._config.read_only_workspace:
            return
        await self.stop()
        self._config = self._config.model_copy(update={"read_only_workspace": True})
        await self.start()

    async def isolate_network(self) -> None:
        """Disconnect external networks and verify the container has no attachments."""
        if self._status != SandboxStatus.RUNNING:
            if self._python_setup_active:
                raise SandboxError("Cannot verify network isolation for a stopped container")
            return

        inspect_args = [
            "inspect",
            "-f",
            "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}",
            self.container_name,
        ]
        exit_code, stdout, stderr = await self._run_docker(inspect_args, check=False)
        if exit_code != 0:
            raise SandboxError(
                f"Failed to inspect container '{self.container_name}' networks for isolation: "
                f"{stderr.strip() or f'exit code {exit_code}'}",
                task_id=self._config.task_id,
            )

        networks = [net.strip() for net in stdout.split() if net.strip() and net.strip() != "none"]
        for net in networks:
            disc_code, _, disc_err = await self._run_docker(
                ["network", "disconnect", net, self.container_name], check=False
            )
            if disc_code != 0:
                raise SandboxError(
                    f"Failed to disconnect network '{net}' from container '{self.container_name}': "
                    f"{disc_err.strip() or f'exit code {disc_code}'}",
                    task_id=self._config.task_id,
                )

        # Re-inspect to guarantee no non-'none' networks remain attached (fail closed)
        verify_code, verify_stdout, verify_stderr = await self._run_docker(
            inspect_args, check=False
        )
        if verify_code != 0:
            raise SandboxError(
                f"Failed to verify network isolation on container '{self.container_name}': "
                f"{verify_stderr.strip() or f'exit code {verify_code}'}",
                task_id=self._config.task_id,
            )

        remaining = [
            net.strip() for net in verify_stdout.split() if net.strip() and net.strip() != "none"
        ]
        if remaining:
            raise SandboxError(
                f"Container '{self.container_name}' retained active network(s) after isolation: "
                f"{', '.join(remaining)}",
                task_id=self._config.task_id,
            )
        self._python_setup_active = False

    async def is_running(self) -> bool:
        """Check if container is active and running."""
        if self._status != SandboxStatus.RUNNING:
            return False

        try:
            exit_code, stdout, _ = await self._run_docker(
                ["inspect", "-f", "{{.State.Running}}", self.container_name],
                check=False,
            )
            return exit_code == 0 and stdout.strip().lower() == "true"
        except (SandboxError, OSError):
            return False

    async def __aenter__(self) -> "DockerSandboxRuntime":
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        await self.stop()


_REQUIRED_CGROUP_CONTROLS: tuple[tuple[str, str], ...] = (
    ("MemoryLimit", "memory limits (--memory)"),
    ("CpuCfsQuota", "CPU quota limits (--cpus)"),
    ("PidsLimit", "PID limits (--pids-limit)"),
)


def _validate_docker_host_info(info: dict[str, Any]) -> None:
    """Validate that the Docker daemon runs Linux containers with enforced resource limits."""
    os_type = info.get("OSType")
    if not isinstance(os_type, str) or not os_type.strip():
        raise SandboxError(
            "Unable to verify Docker host configuration: 'docker info' is missing a valid 'OSType' field."
        )
    normalized_os = os_type.strip()
    if normalized_os.lower() != "linux":
        raise SandboxError(
            f"Unsupported Docker host OS '{normalized_os}': Oswald V1 sandboxes require a Linux "
            "Docker daemon (native Linux or Docker under WSL2)."
        )

    missing_or_invalid: list[str] = []
    disabled_controls: list[str] = []
    for key, label in _REQUIRED_CGROUP_CONTROLS:
        value = info.get(key)
        if value is True:
            continue
        if value is False:
            disabled_controls.append(label)
        else:
            missing_or_invalid.append(f"{key} ({label})")

    if missing_or_invalid:
        detail = (
            "Unable to verify Docker host cgroup limits: 'docker info' must explicitly report "
            "boolean true for " + ", ".join(missing_or_invalid) + "."
        )
        if disabled_controls:
            detail += " Daemon also disables: " + ", ".join(disabled_controls) + "."
        raise SandboxError(detail)

    if disabled_controls:
        raise SandboxError(
            "Unsupported Docker host configuration: daemon lacks cgroup enforcement for "
            + ", ".join(disabled_controls)
            + ". Enable Linux cgroup v2 controller delegation for memory, CPU, and PIDs."
        )


def check_docker_available(docker_bin: str = "docker") -> None:
    """Verify the Docker CLI is installed, reachable, and supports sandbox resource limits."""
    resolved = shutil.which(docker_bin)
    if not resolved:
        raise SandboxError(
            "Docker CLI ('docker') not found on PATH. Install and start Docker before running Oswald."
        )
    try:
        proc = subprocess.run(  # noqa: S603
            [resolved, "info", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxError(f"Failed to check Docker daemon availability: {exc}") from exc
    if proc.returncode != 0:
        raw_stderr = getattr(proc, "stderr", "")
        detail = (raw_stderr.strip() if isinstance(raw_stderr, str) else "") or (
            f"exit code {proc.returncode}"
        )
        raise SandboxError(f"Docker daemon is not reachable: {detail}")

    raw_stdout = getattr(proc, "stdout", None)
    if not isinstance(raw_stdout, str) or not raw_stdout.strip():
        raise SandboxError(
            "Unable to verify Docker host configuration: 'docker info' returned empty or unreadable output."
        )
    try:
        info = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        raise SandboxError(
            f"Unable to verify Docker host configuration: malformed JSON from 'docker info': {exc}"
        ) from exc
    if not isinstance(info, dict):
        raise SandboxError(
            "Unable to verify Docker host configuration: expected a JSON object from 'docker info', "
            f"got {type(info).__name__}."
        )
    _validate_docker_host_info(info)
