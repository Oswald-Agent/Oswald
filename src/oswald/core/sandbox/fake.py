"""Fake sandbox runtime for deterministic unit testing without Docker daemon."""

import asyncio
import json
import os
import signal
import sys
import time
from collections import deque
from contextlib import suppress
from pathlib import Path

from oswald.core.sandbox.exceptions import (
    ContainerNotRunningError,
    SandboxTimeoutError,
)
from oswald.core.sandbox.models import ExecResult, SandboxConfig, SandboxStatus
from oswald.core.sandbox.python_environment import _INVENTORY, _PROBE


class FakeSandboxRuntime:
    """In-memory sandbox test double implementing the SandboxRuntime protocol."""

    def __init__(
        self,
        config: SandboxConfig,
        execute_locally: bool = False,
        image_digest: str | None = None,
    ) -> None:
        self._config = config
        self._execute_locally = execute_locally
        self._image_digest = image_digest if image_digest is not None else f"fake:{config.image}"
        self._status: SandboxStatus = SandboxStatus.PENDING
        self.network_isolated: bool = False
        self.executed_commands: list[list[str]] = []
        self.executed_envs: list[dict[str, str]] = []
        self._mock_responses: deque[ExecResult] = deque()
        self._active_procs: set[asyncio.subprocess.Process] = set()

    @staticmethod
    async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
        if sys.platform == "win32":
            if proc.returncode is None and proc.pid is not None:
                with suppress(OSError, ValueError):
                    killer = await asyncio.create_subprocess_exec(
                        "taskkill",
                        "/F",
                        "/T",
                        "/PID",
                        str(proc.pid),
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await killer.wait()
        elif hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        if proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                proc.kill()
        with suppress(Exception):
            await proc.wait()

    @property
    def config(self) -> SandboxConfig:
        return self._config

    @property
    def status(self) -> SandboxStatus:
        return self._status

    @property
    def image_digest(self) -> str:
        return self._image_digest

    def queue_response(
        self,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        duration_seconds: float = 0.01,
    ) -> None:
        """Queue a pre-defined command execution response for tests."""
        self._mock_responses.append(
            ExecResult(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration_seconds,
            )
        )

    async def start(self) -> None:
        self._status = SandboxStatus.RUNNING

    async def seal_workspace(self) -> None:
        self._config = self._config.model_copy(update={"read_only_workspace": True})

    async def isolate_network(self) -> None:
        """Simulate locking the container to offline air-gapped networking."""
        self.network_isolated = True
        self.executed_commands.append(["network", "isolate"])

    async def exec_command(
        self,
        cmd: list[str],
        timeout_seconds: float = 120.0,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        if self._status != SandboxStatus.RUNNING:
            raise ContainerNotRunningError(
                f"Container for task '{self._config.task_id}' is not running",
                task_id=self._config.task_id,
            )

        self.executed_commands.append(list(cmd))
        self.executed_envs.append(dict(env or {}))

        # Return queued mock if present
        if self._mock_responses:
            return self._mock_responses.popleft()

        # If configured to run locally (e.g. running real python/pytest in tmpdir)
        if self._execute_locally:
            start = time.perf_counter()
            workspace = Path(self._config.workspace_path)
            merged_env = {**os.environ, **env} if env is not None else None
            if cmd[0] == "python" or (self._config.python_setup and cmd[0] == "python3"):
                cmd = [sys.executable, *cmd[1:]]
            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(workspace),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=merged_env,
                    start_new_session=True,
                )
                self._active_procs.add(proc)
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=timeout_seconds,
                )
            except (TimeoutError, asyncio.CancelledError) as exc:
                if proc is not None:
                    await self._terminate_process_group(proc)
                if isinstance(exc, TimeoutError):
                    raise SandboxTimeoutError(
                        f"Command timed out after {timeout_seconds}s: {' '.join(cmd)}",
                        task_id=self._config.task_id,
                    ) from exc
                raise
            finally:
                if proc is not None:
                    self._active_procs.discard(proc)

            stdout = stdout_b.decode("utf-8", errors="replace")
            if self._config.python_setup and cmd[-2:] == ["-c", _PROBE] and proc.returncode == 0:
                # The fake image models Linux, but runs the host interpreter for local tests.
                probe = json.loads(stdout)
                probe.update(sys_platform="linux", os_name="posix", platform_system="Linux")
                stdout = json.dumps(probe)
            return ExecResult(
                exit_code=proc.returncode if proc.returncode is not None else 0,
                stdout=stdout,
                stderr=stderr_b.decode("utf-8", errors="replace"),
                duration_seconds=time.perf_counter() - start,
            )

        # Default fast stub responses for Python provisioning probes.
        output = "Fake stdout"
        if self._config.python_setup and cmd[-2:] == ["-c", _PROBE]:
            output = json.dumps(
                {
                    "executable": "/usr/local/bin/python3",
                    "implementation_name": "cpython",
                    "implementation_version": "3.12.0",
                    "platform_machine": "x86_64",
                    "python_full_version": "3.12.0",
                    "python_version": "3.12",
                    "sys_platform": "linux",
                }
            )
        if self._config.python_setup and cmd[-2:] == ["-c", _INVENTORY]:
            output = "[]"
        return ExecResult(
            exit_code=0,
            stdout=output,
            stderr="",
            duration_seconds=0.01,
        )

    async def stop(self) -> None:
        self._status = SandboxStatus.STOPPED
        for proc in list(self._active_procs):
            await self._terminate_process_group(proc)
        self._active_procs.clear()

    async def is_running(self) -> bool:
        return self._status == SandboxStatus.RUNNING

    async def __aenter__(self) -> "FakeSandboxRuntime":
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        await self.stop()
