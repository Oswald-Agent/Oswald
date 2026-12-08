"""Docker acceptance checks for the V1 Python environment contract."""

import asyncio
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest

from oswald.core.agents.coder import CoderInput
from oswald.core.agents.reviewer import ReviewerInput
from oswald.core.agents.tester import TesterInput
from oswald.core.artifacts.models import CodeChanges, PlanSpec, ReviewVerdict, TestResults
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.orchestrator import Agents, Orchestrator, PlannerInput, RunResult
from oswald.core.sandbox import DockerSandboxRuntime
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.vcs.workspace import WorkspaceDiff

_LOCK = Path(__file__).parent / "fixtures" / "issue90" / "requirements.lock"
pytestmark = pytest.mark.integration


@pytest.fixture
def docker_bin() -> str:
    docker = shutil.which("docker")
    if not docker:
        pytest.skip("Docker is unavailable")
    result = subprocess.run([docker, "info"], capture_output=True, timeout=5, check=False)  # noqa: S603
    if result.returncode:
        pytest.skip("Docker daemon is unavailable")
    return docker


@dataclass
class Pilot:
    repo: Path
    output: Path
    image: str | None = None
    wheelhouse: Path | None = None
    offline: bool = False
    test_path: str = ""
    endpoint: tuple[str, int] | None = None

    async def run(self) -> tuple[RunResult, list[str], list[int]]:
        calls = []
        counts: list[int] = []

        async def connected(runtime: SandboxRuntime) -> bool:
            host, port = self.endpoint or ("127.0.0.1", 0)
            # The parent test owns this local listener.
            result = await runtime.exec_command(
                [
                    "python3",
                    "-I",
                    "-c",
                    "import socket, sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 1).close()",
                    host,
                    str(port),
                ],
                timeout_seconds=5,
            )
            return result.exit_code == 0

        class PilotRuntime(DockerSandboxRuntime):
            async def start(runtime) -> None:
                await super().start()
                if self.endpoint and not self.offline:
                    assert await connected(runtime)

        def factory(root: Path, sandbox: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
            class Planner:
                async def run(self, data: PlannerInput) -> PlanSpec:
                    return PlanSpec(
                        task_id=data.task_id,
                        summary="Run the existing suite",
                        target_files=["environment-pilot.txt"],
                        content="Verify the project",
                    )

            class Coder:
                async def run(self, data: CoderInput) -> CodeChanges:
                    calls.append("coder")
                    if pilot.endpoint:
                        assert not await connected(sandbox)
                    write = await sandbox.exec_command(["touch", "/workspace/unapproved-write"])
                    assert write.exit_code != 0 and "Read-only file system" in write.stderr
                    path = "environment-pilot.txt"
                    await asyncio.to_thread((root / path).write_text, "Environment pilot\n")
                    return CodeChanges(
                        task_id=data.task_id,
                        summary="Record the pilot",
                        content="Record the pilot",
                        modified_files=[path],
                        diff=await diff.diff_since_base(data.task_id),
                    )

            class Tester:
                async def run(self, data: TesterInput) -> TestResults:
                    calls.append("tester")
                    if pilot.endpoint:
                        assert not await connected(sandbox)
                    assert data.environment and data.environment.python_runner == "pytest"
                    cmd = [
                        data.environment.interpreter,
                        "-B",
                        "-m",
                        "pytest",
                        "-o",
                        "addopts=",
                        "-p",
                        "no:cacheprovider",
                        "-q",
                    ]
                    if pilot.test_path:
                        cmd.append(pilot.test_path)
                    result = await sandbox.exec_command(cmd)
                    assert result.exit_code == 0, result.stdout + result.stderr
                    count = re.search(r"(\d+) passed", result.stdout)
                    assert count, result.stdout
                    counts.append(int(count[1]))
                    return TestResults(
                        task_id=data.task_id,
                        passed=True,
                        exit_code=0,
                        tests_run=counts[-1],
                        content="Executed the pytest suite",
                        output=result.stdout,
                    )

            class Reviewer:
                async def run(self, data: ReviewerInput) -> ReviewVerdict:
                    calls.append("reviewer")
                    return ReviewVerdict(
                        task_id=data.task_id, verdict="APPROVED", summary="Passed", content="Passed"
                    )

            return Agents(Planner(), Coder(), Tester(), Reviewer())

        pilot = self
        pipeline = Orchestrator(
            self.repo,
            self.output,
            FileSystemArtifactStore(self.output),
            factory,
            PilotRuntime,
            image=self.image,
            wheelhouse=self.wheelhouse,
            network_disabled=self.offline,
            python_runner="pytest",
        )
        return await pipeline.run("Run the existing suite"), calls, counts


@pytest.fixture
def src_project(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "checks").mkdir()
    (repo / "src" / "calculator.py").write_text("def double(number):\n    return number * 2\n")
    (repo / "checks" / "test_calculator.py").write_text(
        "import pytest\nfrom calculator import double\n\n"
        "@pytest.mark.parametrize('value,expected', [(0, 0), (-1, -2), (3, 6)])\n"
        "def test_double(value, expected):\n    assert double(value) == expected\n"
    )
    (repo / ".python-version").write_text("3.12\n")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "calculator"\nversion = "1.0"\nrequires-python = ">=3.12,<3.13"\n'
        '[dependency-groups]\ntest = ["pytest>=9"]\n'
        '[tool.pytest.ini_options]\ntestpaths = ["checks"]\n'
    )
    shutil.copyfile(_LOCK, repo / "requirements.lock")
    return repo


async def test_offline_python_setup_fails_without_image_or_wheels(
    docker_bin: str, src_project: Path, tmp_path: Path
) -> None:
    missing, calls, _ = await Pilot(
        src_project,
        tmp_path / "missing-image",
        image="example.invalid/oswald-issue90:absent",
        offline=True,
    ).run()
    assert (missing.status, missing.stage, calls) == ("FAILED", "setup", [])
    assert "example.invalid/oswald-issue90:absent" in missing.reason
    empty = tmp_path / "empty-wheelhouse"
    empty.mkdir()
    wheels, calls, _ = await Pilot(
        src_project,
        tmp_path / "missing-wheels",
        wheelhouse=empty,
        offline=True,
    ).run()
    assert (wheels.status, wheels.stage, calls) == ("FAILED", "setup", [])
    assert "locked wheel installation" in wheels.reason


async def test_locked_python_setup_online_and_offline(
    docker_bin: str, src_project: Path, tmp_path: Path
) -> None:
    if os.environ.get("OSWALD_TEST_PYPI") != "1":
        pytest.skip("Set OSWALD_TEST_PYPI=1 to exercise the public index")
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    download = await asyncio.create_subprocess_exec(
        docker_bin,
        "run",
        "--rm",
        "--pull=never",
        "-v",
        f"{wheelhouse}:/wheels",
        "-v",
        f"{_LOCK}:/requirements.lock:ro",
        "python:3.12-slim",
        "python",
        "-m",
        "pip",
        "download",
        "--only-binary=:all:",
        "--require-hashes",
        "-r",
        "/requirements.lock",
        "-d",
        "/wheels",
    )
    assert await download.wait() == 0
    name = f"oswald-issue90-listener-{uuid4().hex}"
    listener = await asyncio.create_subprocess_exec(
        docker_bin,
        "run",
        "--rm",
        "-d",
        "--pull=never",
        "--name",
        name,
        "python:3.12-slim",
        "python",
        "-m",
        "http.server",
        "8109",
    )
    assert await listener.wait() == 0
    try:
        inspect = await asyncio.create_subprocess_exec(
            docker_bin,
            "inspect",
            "--format",
            "{{.NetworkSettings.Networks.bridge.IPAddress}}",
            name,
            stdout=asyncio.subprocess.PIPE,
        )
        address, _ = await inspect.communicate()
        assert inspect.returncode == 0 and address.strip()
        endpoint = (address.decode().strip(), 8109)
        online, online_calls, online_counts = await Pilot(
            src_project,
            tmp_path / "online",
            endpoint=endpoint,
        ).run()
        offline, offline_calls, offline_counts = await Pilot(
            src_project,
            tmp_path / "offline",
            wheelhouse=wheelhouse,
            offline=True,
            endpoint=endpoint,
        ).run()
    finally:
        stop = await asyncio.create_subprocess_exec(docker_bin, "stop", name)
        await stop.wait()
    for result, calls, counts in (
        (online, online_calls, online_counts),
        (offline, offline_calls, offline_counts),
    ):
        assert result.status == "SUCCEEDED", result.reason
        assert calls == ["coder", "tester", "reviewer"] and counts == [3]
        assert result.environment and result.environment.network_disabled
        assert len(result.environment.wheel_hashes) == 5
    assert online.environment and offline.environment
    assert online.environment.setup_hash == offline.environment.setup_hash

    lock = src_project / "requirements.lock"
    contents = lock.read_text()
    lock.write_text(re.sub(r"sha256:[a-f0-9]{64}", "sha256:" + "0" * 64, contents, count=1))
    mismatch, calls, _ = await Pilot(
        src_project,
        tmp_path / "bad-hash",
        wheelhouse=wheelhouse,
        offline=True,
    ).run()
    assert (mismatch.status, mismatch.stage, calls) == ("FAILED", "setup", [])
    assert "hashes" in mismatch.reason.lower()


async def test_prepared_upstream_python_suite(docker_bin: str, tmp_path: Path) -> None:
    path = os.environ.get("OSWALD_TEST_UPSTREAM_TREE")
    image = os.environ.get("OSWALD_TEST_UPSTREAM_IMAGE")
    if not path or not image:
        pytest.skip(
            "Set OSWALD_TEST_UPSTREAM_TREE and OSWALD_TEST_UPSTREAM_IMAGE for the prepared pilot"
        )
    result, calls, counts = await Pilot(
        Path(path),
        tmp_path / "prepared",
        image=image,
        offline=True,
        test_path="tests/unit/test_manifest_registry.py",
    ).run()
    assert result.status == "SUCCEEDED", result.reason
    assert calls == ["coder", "tester", "reviewer"] and counts[0] > 0
    assert result.environment and result.environment.packages["pytest"]
    assert result.environment.wheel_hashes == {}
