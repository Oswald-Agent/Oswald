"""Bounded async pipeline; agents decide content, this module owns lifecycle and routing."""

import asyncio
import contextlib
import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

import structlog
from filelock import FileLock
from filelock import Timeout as LockTimeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from oswald.core.agents.budget import BudgetPersister, TaskBudgetUsage
from oswald.core.agents.coder import CoderInput
from oswald.core.agents.reviewer import ReviewerInput
from oswald.core.agents.scope import collect_candidate_paths
from oswald.core.agents.telemetry import RunProgress, RunStats, agent_scope
from oswald.core.agents.tester import TesterInput
from oswald.core.artifacts.models import (
    ArtifactRef,
    BaseArtifact,
    CodeChanges,
    DependencySpec,
    Finding,
    PlanSpec,
    Provenance,
    ResolvedEnvironment,
    ReviewProvenance,
    ReviewVerdict,
    TestProvenance,
    TestResults,
)
from oswald.core.artifacts.storage import (
    ArtifactCorruptionError,
    ArtifactNotFoundError,
    ArtifactStore,
    atomic_write_text,
    compute_artifact_sha256,
)
from oswald.core.sandbox import (
    SandboxError,
    default_manifest_registry,
    resolve_execution_image,
)
from oswald.core.sandbox.composite import ensure_composite_image
from oswald.core.sandbox.manifest import EcosystemConfig, compute_composite_tag
from oswald.core.sandbox.models import ExecResult, SandboxConfig, SandboxStatus
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.sandbox.python_environment import (
    PYTHON_VENV,
    PythonProject,
    PythonRunner,
    ensure_python_inputs,
    provision_python,
    python_input_digests,
    read_python_project,
    verify_python,
)
from oswald.core.tools.test_paths import is_test_related_path
from oswald.core.tools.tester import hash_workspace_state
from oswald.core.tools.tester.runtime import validate_custom_test_root
from oswald.core.vcs.folder import (
    create_folder_baseline,
    folder_baseline,
    private_git_env,
    verify_folder_baseline,
)
from oswald.core.vcs.snapshot import Snapshot, resolve_snapshot
from oswald.core.vcs.workspace import WorkspaceDiff, WorktreeWorkspaceDiff
from oswald.core.vcs.worktree import WorktreeManager


class PlannerInput(BaseModel):
    """Planner adapters inspect workspace_root, never the source checkout."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str
    request: str = Field(min_length=1)
    workspace_root: Path
    base_commit: str

    @property
    def prompt(self) -> str:
        """Alias request to prompt for planner agent compatibility."""
        return self.request


class Agent[Input, Output](Protocol):
    async def run(self, data: Input) -> Output: ...


@dataclass(frozen=True)
class Agents:
    planner: Agent[PlannerInput, PlanSpec]
    coder: Agent[CoderInput, CodeChanges]
    tester: Agent[TesterInput, TestResults]
    reviewer: Agent[ReviewerInput, ReviewVerdict]


class CheckpointRecoveryError(ValueError):
    """Raised when a saved task checkpoint cannot be safely recovered."""


_CHECKPOINT_ARTIFACT_MODELS: dict[str, type[BaseArtifact]] = {
    "spec": PlanSpec,
    "code_changes": CodeChanges,
    "review_changes": CodeChanges,
    "test_results": TestResults,
    "review": ReviewVerdict,
}


class RunResult(BaseArtifact):
    status: Literal["SUCCEEDED", "STOPPED", "FAILED", "CANCELLED"]
    stage: str
    reason: str
    attempts: int
    base_commit: str = ""
    workspace_root: str = ""
    patch_path: str = ""
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    cleanup_errors: list[str] = Field(default_factory=list)
    metrics: RunStats = Field(default_factory=RunStats)
    tests_run: int = 0
    test_executions: int = 0
    unique_tests: int | None = None
    repo_path: str = ""
    workspace_kind: Literal["git", "folder"] = "git"
    image: str = ""
    image_override: str | None = None
    network_disabled: bool = False
    wheelhouse: str | None = None
    python_runner: PythonRunner | None = None
    environment: ResolvedEnvironment | None = None
    resume_stage: str = ""
    findings: list[Finding] = Field(default_factory=list)
    budget_usage: TaskBudgetUsage = Field(default_factory=TaskBudgetUsage)
    correction_attempts: int = 0
    elapsed_seconds: float = 0.0
    stop_kind: Literal["plan_approval", "clarification", "plan_cancelled"] | None = None


@dataclass(frozen=True)
class PendingPlan:
    ref: ArtifactRef
    spec: PlanSpec

    @property
    def approval_token(self) -> str:
        return f"{self.ref.version}:{self.ref.sha256}"


def editable_plan_fields(spec: PlanSpec) -> dict[str, Any]:
    return spec.model_dump(
        mode="json",
        include={
            "summary",
            "tasks",
            "target_files",
            "dependencies",
            "acceptance_criteria",
            "test_roots",
            "runner_manifest_paths",
            "test_amendments",
        },
    )


async def pending_plan(result: RunResult, store: ArtifactStore) -> PendingPlan | None:
    if result.status != "STOPPED" or result.stage != "planner" or result.cleanup_errors:
        return None
    ref = next((ref for ref in reversed(result.artifacts) if ref.name == "spec"), None)
    if (
        ref is None
        or ref.task_id != result.task_id
        or not re.fullmatch(r"[0-9a-f]{64}", ref.sha256)
    ):
        raise CheckpointRecoveryError("Saved Planner specification is missing or invalid.")
    try:
        spec = await store.load(ref, PlanSpec)
    except (OSError, ValueError) as exc:
        raise CheckpointRecoveryError(
            "Cannot read the saved Planner specification. Restore its artifact before resuming."
        ) from exc
    if spec.task_id != result.task_id:
        raise CheckpointRecoveryError("Saved Planner specification belongs to another task.")
    if spec.has_open_questions or spec.open_questions:
        if (
            result.stop_kind == "plan_approval"
            or not spec.open_questions
            or any(not question.strip() for question in spec.open_questions)
        ):
            raise CheckpointRecoveryError("Saved Planner specification has invalid open questions.")
        return PendingPlan(ref, spec)
    if result.stop_kind == "clarification":
        raise CheckpointRecoveryError("Saved Planner specification is missing its open questions.")
    return PendingPlan(ref, spec) if result.stop_kind == "plan_approval" else None


AgentFactory = Callable[[Path, SandboxRuntime, WorkspaceDiff], Agents]

_ECOSYSTEM_ALIASES: dict[str, str] = {
    "javascript": "node",
    "typescript": "node",
    "npm": "node",
    "pip": "python",
    "pypi": "python",
}


def _dependency_ecosystem(dependency: DependencySpec) -> str:
    name = dependency.ecosystem.lower().strip()
    return _ECOSYSTEM_ALIASES.get(name, name)


class _DeferredSandboxRuntime:
    """Proxy forwarding SandboxRuntime calls once the post-plan runtime is provisioned."""

    def __init__(self) -> None:
        self._runtime: SandboxRuntime | None = None
        self.python: str = ""
        self.python_path: str = ""

    def bind(self, runtime: SandboxRuntime) -> None:
        self._runtime = runtime

    def _require(self) -> SandboxRuntime:
        if self._runtime is None:
            raise RuntimeError("Sandbox runtime has not been started yet")
        return self._runtime

    @property
    def config(self) -> SandboxConfig:
        return self._require().config

    @property
    def status(self) -> SandboxStatus:
        if self._runtime is None:
            return SandboxStatus.PENDING
        return self._runtime.status

    @property
    def image_digest(self) -> str:
        if self._runtime is None:
            return ""
        return str(getattr(self._runtime, "image_digest", "") or "")

    async def start(self) -> None:
        await self._require().start()

    async def exec_command(
        self,
        cmd: list[str],
        timeout_seconds: float = 120.0,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        if self.python and cmd:
            executable = Path(cmd[0]).name
            if re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)?)?", executable):
                cmd = [self.python, *cmd[1:]]
            elif Path(self.python).parent == PYTHON_VENV / "bin" and executable in {"ruff", "mypy"}:
                cmd = [str(PYTHON_VENV / "bin" / executable), *cmd[1:]]
            env = {**(env or {}), "PYTHONPATH": self.python_path}
        return await self._require().exec_command(cmd, timeout_seconds=timeout_seconds, env=env)

    async def stop(self) -> None:
        if self._runtime is not None:
            await self._runtime.stop()

    async def seal_workspace(self) -> None:
        await self._require().seal_workspace()

    async def isolate_network(self) -> None:
        await self._require().isolate_network()

    async def is_running(self) -> bool:
        if self._runtime is None:
            return False
        return await self._runtime.is_running()

    async def __aenter__(self) -> SandboxRuntime:
        return await self._require().__aenter__()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object | None
    ) -> None:
        await self._require().__aexit__(exc_type, exc, tb)


async def _resolve_execution_image_with_plan(
    root: Path,
    spec: PlanSpec,
    *,
    explicit_override: str | None = None,
    offline: bool = False,
) -> str:
    """Resolve execution image after PlanSpec so greenfield repos use planned ecosystems."""
    if explicit_override is not None and explicit_override.strip():
        return explicit_override.strip()

    ecosystems = default_manifest_registry.get_ecosystems()
    by_name: dict[str, EcosystemConfig] = {eco.name: eco for eco in ecosystems}
    matched_by_name: dict[str, EcosystemConfig] = {
        eco.name: eco for eco in default_manifest_registry.detect_ecosystems(root)
    }

    for dep in spec.dependencies:
        eco_key = _dependency_ecosystem(dep)
        if eco_key in by_name and eco_key != "python":
            matched_by_name[eco_key] = by_name[eco_key]

    planned_paths = [
        *spec.target_files,
        *(task.target_file for task in spec.tasks if task.target_file is not None),
    ]
    for raw_path in planned_paths:
        filename = Path(raw_path).name
        for eco in ecosystems:
            if eco.name != "python" and filename in eco.manifest_files:
                matched_by_name[eco.name] = eco

    if not matched_by_name:
        return await resolve_execution_image(root, explicit_override=explicit_override)
    if len(matched_by_name) == 1:
        return next(iter(matched_by_name.values())).base_image

    matched = list(matched_by_name.values())
    if offline:
        return compute_composite_tag(matched)
    return await ensure_composite_image(matched, tag=compute_composite_tag(matched))


class RunInUseError(ValueError):
    """Another local invocation owns the task."""


@contextlib.contextmanager
def _own_task(report_dir: Path) -> Iterator[None]:
    lock = FileLock(report_dir / ".continue.lock")
    try:
        lock.acquire(timeout=0)
    except LockTimeout as exc:
        raise RunInUseError(f"Task {report_dir.name} is busy in another invocation") from exc
    try:
        yield
    finally:
        lock.release()


async def _finish_cleanup[T](operation: Coroutine[Any, Any, T]) -> T:
    """Wait for a single cleanup operation to settle even if the caller is cancelled."""
    task = asyncio.create_task(operation)
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


class SavedRunChangedError(ValueError):
    """A saved report was replaced after a client inspected it."""


@dataclass(frozen=True)
class _SetupAttempt:
    """One command invocation within a dependency provisioning step."""

    command: list[str]
    env: dict[str, str] | None = None
    timeout_seconds: float = 120.0


async def _run_setup_attempts(
    runtime: SandboxRuntime,
    *,
    ecosystem: str,
    step: str,
    attempts: Sequence[_SetupAttempt],
    target: str | None = None,
) -> None:
    """Execute provisioning command attempts in order, raising SandboxError if all fail."""
    logger = structlog.get_logger()
    last_result: ExecResult | None = None
    for index, attempt in enumerate(attempts):
        result = await runtime.exec_command(
            attempt.command,
            timeout_seconds=attempt.timeout_seconds,
            env=attempt.env,
        )
        if result.exit_code == 0:
            return
        last_result = result
        detail = result.stderr.strip() or result.stdout.strip() or "no output captured"
        if index < len(attempts) - 1:
            logger.info(
                "pipeline.dependency_setup.fallback",
                ecosystem=ecosystem,
                step=step,
                attempt=index + 1,
                exit_code=result.exit_code,
                target=target,
                error=detail[:200],
            )

    if last_result is None:
        raise ValueError(f"No setup attempts provided for {ecosystem} {step}")

    detail = last_result.stderr.strip() or last_result.stdout.strip() or "no output captured"
    target_ctx = f" for '{target}'" if target else ""
    attempts_ctx = f" after {len(attempts)} attempts" if len(attempts) > 1 else ""
    logger.warning(
        "pipeline.dependency_setup.failed",
        ecosystem=ecosystem,
        step=step,
        exit_code=last_result.exit_code,
        target=target,
        error=detail[:200],
    )
    raise SandboxError(
        f"Dependency setup failed during {step}{target_ctx} "
        f"({ecosystem}){attempts_ctx} (exit {last_result.exit_code}): {detail[:500]}",
        details=detail,
    )


async def _inspect_node_versions(runtime: SandboxRuntime) -> list[tuple[str, str]] | None:
    """Return sorted (name, version) pairs from sandbox npm, or None if unavailable."""
    try:
        res = await runtime.exec_command(["npm", "ls", "--depth=0", "--json"], timeout_seconds=15.0)
    except Exception:
        return None
    if res.exit_code != 0 or not res.stdout.strip():
        return None
    try:
        raw = json.loads(res.stdout)
    except json.JSONDecodeError:
        return None
    deps = raw.get("dependencies") if isinstance(raw, dict) else None
    if not isinstance(deps, dict):
        return None
    return sorted(
        (str(name).lower(), str(meta.get("version", "")) if isinstance(meta, dict) else "")
        for name, meta in deps.items()
    )


async def _resolve_setup_hash(
    runtime: SandboxRuntime,
    root: Path,
    spec: PlanSpec,
    host_cache_mounts: dict[str, str],
) -> str:
    """Return a deterministic SHA-256 digest of setup inputs and resolved package versions.

    Fails closed (returns "") when dependencies are declared/installed and resolved
    package versions cannot be verified from the sandbox.
    """
    ecosystems = {_dependency_ecosystem(dep) for dep in spec.dependencies}
    resolved_packages: dict[str, object] = {}
    if "node" in ecosystems:
        node_versions = await _inspect_node_versions(runtime)
        if node_versions is None:
            return ""
        resolved_packages["node"] = node_versions
    if "go" in ecosystems:
        try:
            res = await runtime.exec_command(["go", "list", "-m", "all"], timeout_seconds=15.0)
        except Exception:
            return ""
        if res.exit_code != 0 or not res.stdout.strip():
            return ""
        resolved_packages["go"] = sorted(
            line.strip() for line in res.stdout.splitlines() if line.strip()
        )
    if "rust" in ecosystems:
        try:
            res = await runtime.exec_command(
                ["cargo", "metadata", "--format-version", "1", "--no-deps"],
                timeout_seconds=15.0,
            )
        except Exception:
            return ""
        if res.exit_code != 0 or not res.stdout.strip():
            return ""
        resolved_packages["rust"] = hashlib.sha256(res.stdout.encode("utf-8")).hexdigest()

    payload = {
        "dependencies": [d.model_dump() for d in spec.dependencies],
        "host_cache_mounts": sorted(host_cache_mounts.items()),
        "resolved_packages": resolved_packages,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


async def _build_resolved_environment(
    runtime: SandboxRuntime,
    root: Path,
    spec: PlanSpec,
    host_cache_mounts: dict[str, str],
) -> ResolvedEnvironment:
    """Capture the resolved sandbox execution environment."""
    return ResolvedEnvironment(
        image=runtime.config.image,
        image_digest=str(getattr(runtime, "image_digest", "") or ""),
        network_disabled=True,
        setup_hash=await _resolve_setup_hash(runtime, root, spec, host_cache_mounts),
    )


async def _setup_python_environment(
    runtime: SandboxRuntime,
    root: Path,
    project: PythonProject,
    *,
    prepared: bool,
    wheelhouse: bool,
) -> ResolvedEnvironment:
    interpreter, marker_env, hashes, runner = await provision_python(
        runtime, project, prepared=prepared, wheelhouse=wheelhouse
    )
    await runtime.isolate_network()
    versions = await verify_python(runtime, project, interpreter, marker_env, runner)
    await asyncio.to_thread(ensure_python_inputs, root, project)
    image_digest = str(getattr(runtime, "image_digest", "") or "")
    if not image_digest:
        raise SandboxError("Could not verify the Python sandbox image identity")
    environment = ResolvedEnvironment(
        image=runtime.config.image,
        interpreter=interpreter,
        policy_version=1,
        image_digest=image_digest,
        python_version=marker_env["python_full_version"],
        platform=f"linux/{marker_env['platform_machine']}",
        dependency_inputs=project.inputs,
        packages=versions,
        wheel_hashes=hashes,
        python_runner=runner,
        discovery=list(project.discovery) if runner == "unittest" else [],
        source_layout=project.source_layout,
        network_disabled=True,
    )
    identity = environment.model_dump(exclude={"image", "interpreter", "setup_hash"})
    return environment.model_copy(
        update={
            "setup_hash": hashlib.sha256(
                json.dumps(identity, sort_keys=True).encode("utf-8")
            ).hexdigest()
        }
    )


def _is_test_evidence_compatible(
    tests: TestResults,
    *,
    base_commit: str,
    candidate_hash: str,
    environment: ResolvedEnvironment,
    require_verified_env: bool = False,
) -> bool:
    """Return True only if saved test evidence is proven compatible with candidate & environment."""
    prov = tests.provenance
    if prov is None:
        return False
    if prov.base_commit != base_commit:
        return False
    if prov.candidate_hash != candidate_hash:
        return False
    env = prov.environment
    if env.image != environment.image:
        return False
    if require_verified_env and (not env.image_digest or not environment.image_digest):
        return False
    if env.image_digest != environment.image_digest:
        return False
    if env.network_disabled != environment.network_disabled:
        return False
    if require_verified_env and (not env.setup_hash or not environment.setup_hash):
        return False
    if env.policy_version != environment.policy_version:
        return False
    if env.setup_hash != environment.setup_hash:
        return False
    if tests.passed and prov.evidence:
        current_evidence = [
            e for e in prov.evidence if not e.stale and e.candidate_hash == candidate_hash
        ]
        if not current_evidence:
            return False
        if any(e.exit_code != 0 or e.tests_failed > 0 for e in current_evidence):
            return False
        if not any(e.tests_run > 0 for e in current_evidence):
            return False
    return True


class Orchestrator:
    """Run one task with at most one correction, persisting before deleting resources.

    A private worktree parent avoids collisions with other WorktreeManager users.
    Source workspaces are left untouched. Reports live outside the worktree.
    """

    def __init__(
        self,
        repo_path: Path,
        output_dir: Path,
        store: ArtifactStore,
        agents: AgentFactory,
        sandbox: Callable[[SandboxConfig], SandboxRuntime],
        *,
        image: str | None = None,
        network_disabled: bool = False,
        wheelhouse: Path | None = None,
        python_runner: PythonRunner | None = None,
        folder: bool = False,
        stage_timeout: float = 1800,
        progress_interval: float = 10,
        preflight: Callable[[], None] | None = None,
    ) -> None:
        if stage_timeout <= 0:
            raise ValueError("stage_timeout must be positive")
        self.repo_path = repo_path.resolve()
        self.output_dir = output_dir.resolve()
        self.store = store
        self.agents = agents
        self.sandbox = sandbox
        self.image = image
        self.network_disabled = network_disabled
        self.wheelhouse = wheelhouse.expanduser().resolve() if wheelhouse is not None else None
        self.python_runner = python_runner
        self.folder = folder
        self.stage_timeout = stage_timeout
        # Validate before allocating a workspace or starting a run.
        RunProgress("", interval=progress_interval)
        self.progress_interval = progress_interval
        self._preflight = preflight

    @staticmethod
    async def read_run(report_dir: Path) -> RunResult:
        previous, _ = await Orchestrator._read_run(report_dir)
        return previous

    @staticmethod
    async def _read_run(report_dir: Path) -> tuple[RunResult, str]:
        run_path = report_dir / "run.json"
        try:
            run_raw = await asyncio.to_thread(run_path.read_text, encoding="utf-8")
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise CheckpointRecoveryError(
                f"Failed to read run report at {run_path}: {exc}"
            ) from exc
        try:
            previous = RunResult.model_validate_json(run_raw)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise CheckpointRecoveryError(f"Corrupted run report at {run_path}: {exc}") from exc
        if previous.task_id != report_dir.name:
            raise ValueError("Saved run belongs to another task")
        return previous, run_raw

    @staticmethod
    async def read_request(report_dir: Path, previous: RunResult) -> PlannerInput:
        request_path = report_dir / "request.json"
        try:
            request_raw = await asyncio.to_thread(request_path.read_text, encoding="utf-8")
        except FileNotFoundError as exc:
            raise CheckpointRecoveryError(f"Missing saved request at {request_path}") from exc
        except OSError as exc:
            raise CheckpointRecoveryError(
                f"Failed to read saved request at {request_path}: {exc}"
            ) from exc
        try:
            data = PlannerInput.model_validate_json(request_raw)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise CheckpointRecoveryError(
                f"Corrupted saved request at {request_path}: {exc}"
            ) from exc
        if data.task_id != previous.task_id or data.base_commit != previous.base_commit:
            raise ValueError("Saved request does not match the run")
        return data

    @staticmethod
    def saved_report_dir(output_dir: Path, task_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", task_id):
            raise ValueError("Expected the task ID printed by the orchestrator")
        report_dir = output_dir / task_id
        if report_dir.is_symlink() or not (report_dir / "run.json").is_file():
            raise FileNotFoundError(f"Saved run report missing: {report_dir / 'run.json'}")
        if any((report_dir / name).is_symlink() for name in ("run.json", "request.json", "spec")):
            raise CheckpointRecoveryError("Saved run contains linked artifacts.")
        return report_dir

    @staticmethod
    async def _read_owned_checkpoint(
        report_dir: Path, expected_report: RunResult | None
    ) -> tuple[RunResult, str]:
        previous, run_raw = await Orchestrator._read_run(report_dir)
        if expected_report is not None and previous != expected_report:
            raise SavedRunChangedError("The saved run has changed. Reopen it before continuing.")
        candidate = await asyncio.to_thread(
            lambda: next(report_dir.glob("run-candidate-*.json"), None)
        )
        external_candidate = report_dir.parent / f"{report_dir.name}.run-candidate.json"
        if candidate is not None or external_candidate.is_file():
            raise CheckpointRecoveryError(
                f"Task {report_dir.name} has an unresolved recovery candidate "
                f"({candidate or external_candidate}). Resolve it before continuing."
            )
        if previous.cleanup_errors:
            raise CheckpointRecoveryError(
                "Recover the retained workspace/cleanup errors before continuing"
            )
        return previous, run_raw

    @staticmethod
    async def _archive_report(report_dir: Path, run_raw: str) -> None:
        await asyncio.to_thread(atomic_write_text, report_dir / f"run-{uuid4().hex}.json", run_raw)

    @staticmethod
    async def cancel_pending_plan(
        output_dir: Path,
        task_id: str,
        store: ArtifactStore,
        *,
        expected_report: RunResult | None = None,
        approval_token: str | None = None,
    ) -> RunResult:
        report_dir = Orchestrator.saved_report_dir(output_dir, task_id)
        with _own_task(report_dir):
            previous, run_raw = await Orchestrator._read_owned_checkpoint(
                report_dir, expected_report
            )
            if previous.stop_kind == "plan_cancelled" and previous.status == "CANCELLED":
                return previous
            if (
                previous.stop_kind != "plan_approval"
                or (plan := await pending_plan(previous, store)) is None
            ):
                raise SavedRunChangedError(
                    "Only a run awaiting plan approval can be cancelled here."
                )
            if approval_token is not None and plan.approval_token != approval_token:
                raise SavedRunChangedError(
                    "The saved plan has changed. Reopen it before cancelling."
                )
            cancelled = previous.model_copy(
                update={
                    "status": "CANCELLED",
                    "stop_kind": "plan_cancelled",
                    "reason": "Cancelled before running the plan.",
                }
            )
            await Orchestrator._archive_report(report_dir, run_raw)
            await _finish_cleanup(
                asyncio.to_thread(
                    atomic_write_text, report_dir / "run.json", cancelled.model_dump_json(indent=2)
                )
            )
            return cancelled

    @staticmethod
    async def save_pending_plan(
        output_dir: Path,
        task_id: str,
        store: ArtifactStore,
        *,
        approval_token: str,
        specification: str,
        fields_json: str,
    ) -> RunResult:
        report_dir = Orchestrator.saved_report_dir(output_dir, task_id)
        with _own_task(report_dir):
            previous, run_raw = await Orchestrator._read_owned_checkpoint(report_dir, None)
            plan = await pending_plan(previous, store)
            if (
                previous.stop_kind != "plan_approval"
                or plan is None
                or plan.approval_token != approval_token
            ):
                raise SavedRunChangedError("The saved plan has changed. Reopen it with /resume.")

            if not specification.strip():
                raise ValueError("The specification cannot be empty.")
            current = plan.spec.model_dump()
            try:
                fields = json.loads(fields_json)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Plan fields need valid JSON (line {exc.lineno}, column {exc.colno})."
                ) from exc
            if (
                not isinstance(fields, dict)
                or fields.keys() != editable_plan_fields(plan.spec).keys()
            ):
                raise ValueError("Keep all plan fields and edit their values.")
            revised = PlanSpec.model_validate(current | fields | {"content": specification})
            if not revised.summary.strip():
                raise ValueError("The summary cannot be empty.")
            if revised == plan.spec:
                return previous

            async def publish() -> RunResult:
                ref = await store.save(
                    task_id,
                    "spec",
                    revised,
                    produced_by=Provenance(agent="user"),
                    inputs=(plan.ref,),
                )
                report = previous.model_copy(
                    update={
                        "artifacts": [*previous.artifacts, ref],
                        "reason": "Edited plan saved. Approval is required before execution.",
                    }
                )
                await Orchestrator._archive_report(report_dir, run_raw)
                await asyncio.to_thread(
                    atomic_write_text, report_dir / "run.json", report.model_dump_json(indent=2)
                )
                return report

            return await _finish_cleanup(publish())

    async def continue_task(
        self,
        task_id: str,
        *,
        image: str | None = None,
        clarification: str | None = None,
        expected_report: RunResult | None = None,
        require_plan_approval: bool = False,
        approval_token: str | None = None,
        auto_approve_plan: bool = False,
        network_disabled: bool | None = None,
    ) -> RunResult:
        """Restore a finished invocation and retry its unfinished stage."""
        if approval_token is not None and clarification is not None:
            raise ValueError(
                "Approve the saved plan or provide clarification in separate invocations."
            )
        report_dir = self.saved_report_dir(self.output_dir, task_id)
        with _own_task(report_dir):
            return await self._continue(
                report_dir,
                image=image,
                clarification=clarification,
                expected_report=expected_report,
                require_plan_approval=require_plan_approval,
                approval_token=approval_token,
                auto_approve_plan=auto_approve_plan,
                network_disabled=network_disabled,
            )

    async def _continue(
        self,
        report_dir: Path,
        *,
        image: str | None,
        clarification: str | None,
        expected_report: RunResult | None,
        require_plan_approval: bool,
        approval_token: str | None,
        auto_approve_plan: bool,
        network_disabled: bool | None,
    ) -> RunResult:
        task_id = report_dir.name
        previous, run_raw = await self._read_owned_checkpoint(report_dir, expected_report)
        if previous.stop_kind == "plan_cancelled" and previous.status == "CANCELLED":
            if approval_token is not None or clarification is not None:
                raise SavedRunChangedError(
                    "This plan was cancelled. Submit a new task to start again."
                )
            return previous
        awaiting_approval = previous.stop_kind == "plan_approval" and previous.status == "STOPPED"
        plan = (
            await pending_plan(previous, self.store)
            if awaiting_approval or require_plan_approval
            else None
        )
        if approval_token is not None and (
            not awaiting_approval or plan is None or plan.approval_token != approval_token
        ):
            raise SavedRunChangedError(
                "The saved plan is no longer awaiting this approval. Reopen the run."
            )
        if previous.status == "SUCCEEDED":
            return previous
        data = await self.read_request(report_dir, previous)
        if previous.workspace_kind == "folder":
            await verify_folder_baseline(report_dir, data.base_commit)
        if awaiting_approval:
            if clarification is not None:
                raise ValueError("This run is awaiting plan approval.")
            if approval_token is None:
                return previous
        if require_plan_approval and not awaiting_approval:
            if plan is not None and not clarification:
                return previous
            if plan is None and clarification is not None:
                raise ValueError("This run has no pending planning questions.")
        latest_refs_by_name: dict[str, ArtifactRef] = {}
        for ref in previous.artifacts:
            latest_refs_by_name[ref.name] = ref
        for name, ref in latest_refs_by_name.items():
            model_cls = _CHECKPOINT_ARTIFACT_MODELS.get(name)
            if model_cls is None:
                continue
            try:
                await self.store.load(ref, model_cls)
            except (ArtifactCorruptionError, ArtifactNotFoundError, ValueError) as exc:
                raise CheckpointRecoveryError(
                    f"Cannot recover saved '{name}' checkpoint (v{ref.version}) for task {task_id}: {exc}"
                ) from exc
        # Keep the preceding outcome reviewable even after run.json is updated.
        await self._archive_report(report_dir, run_raw)
        # Explicit CLI or orchestrator image takes absolute precedence; otherwise use continue parameter
        effective_image = self.image if self.image is not None else image
        if effective_image is not None:
            previous = previous.model_copy(update={"image_override": effective_image})

        request = data.request
        if clarification and clarification.strip():
            request = f"{data.request}\n\nClarification: {clarification.strip()}"
            previous = previous.model_copy(update={"resume_stage": "planner"})

        if awaiting_approval:
            previous = previous.model_copy(update={"resume_stage": "setup", "patch_path": ""})
        if network_disabled is None:
            network_disabled = previous.network_disabled
        if self._preflight is not None:
            await asyncio.to_thread(self._preflight)
        return await self._run(
            request,
            report_dir,
            base_ref=data.base_commit,
            previous=previous,
            require_plan_approval=require_plan_approval and not auto_approve_plan,
            approved_spec=plan.spec if awaiting_approval and plan is not None else None,
            network_disabled=network_disabled,
        )

    async def run(
        self,
        request: str,
        *,
        base_ref: str | None = None,
        snapshot: Snapshot | None = None,
        require_plan_approval: bool = False,
    ) -> RunResult:
        if not request.strip():
            raise ValueError("Task request must not be blank")
        report_dir = self.output_dir / uuid4().hex
        await asyncio.to_thread(report_dir.mkdir, parents=True)
        with _own_task(report_dir):
            if self._preflight is not None:
                await asyncio.to_thread(self._preflight)
            return await self._run(
                request,
                report_dir,
                base_ref=base_ref,
                snapshot=snapshot,
                require_plan_approval=require_plan_approval,
            )

    @staticmethod
    async def _setup_workspace_dependencies(
        runtime: SandboxRuntime,
        dependencies: Sequence[DependencySpec],
        workspace_root: Path | None = None,
    ) -> None:
        """Execute dedicated setup turn installing dependencies strictly into workspace root."""
        by_eco: dict[str, list[DependencySpec]] = {}
        for dep in dependencies:
            by_eco.setdefault(_dependency_ecosystem(dep), []).append(dep)

        for eco_name, deps in by_eco.items():
            if eco_name == "node":
                if not deps:
                    continue
                pkg_args = [
                    f"{d.package}@{d.version.strip()}"
                    if d.version and d.version.strip() not in {"*", "latest"}
                    else d.package
                    for d in deps
                ]
                await _run_setup_attempts(
                    runtime,
                    ecosystem="node",
                    step="package installation",
                    target=", ".join(pkg_args),
                    attempts=(
                        _SetupAttempt(
                            [
                                "npm",
                                "install",
                                "--ignore-scripts",
                                "--no-audit",
                                "--no-fund",
                                "--cache",
                                "/tmp/npm-cache",  # noqa: S108
                                "--prefer-offline",
                                *pkg_args,
                            ]
                        ),
                        _SetupAttempt(
                            [
                                "npm",
                                "install",
                                "--ignore-scripts",
                                "--no-audit",
                                "--no-fund",
                                "--cache",
                                "/host-cache/node",
                                "--offline",
                                *pkg_args,
                            ]
                        ),
                    ),
                )

            elif eco_name == "go":
                go_env = {
                    "GOPATH": "/oswald-cache/go",
                    "GOCACHE": "/tmp/go-cache",  # noqa: S108
                }
                if workspace_root is not None and not (workspace_root / "go.mod").is_file():
                    await _run_setup_attempts(
                        runtime,
                        ecosystem="go",
                        step="manifest initialization",
                        target="go.mod",
                        attempts=(_SetupAttempt(["go", "mod", "init", "app"], env=go_env),),
                    )
                offline_env = {
                    **go_env,
                    "GOPROXY": "file:///host-cache/go,direct",
                    "GONOSUMDB": "*",
                }
                for d in deps:
                    target = f"{d.package}@{d.version}" if d.version else d.package
                    await _run_setup_attempts(
                        runtime,
                        ecosystem="go",
                        step="package installation",
                        target=target,
                        attempts=(
                            _SetupAttempt(["go", "get", target], env=go_env),
                            _SetupAttempt(["go", "get", target], env=offline_env),
                        ),
                    )

            elif eco_name == "rust":
                cargo_env = {
                    "CARGO_HOME": "/oswald-cache/cargo",
                    "CARGO_TARGET_DIR": "/tmp/oswald-target",  # noqa: S108
                }
                if workspace_root is not None and not (workspace_root / "Cargo.toml").is_file():
                    await _run_setup_attempts(
                        runtime,
                        ecosystem="rust",
                        step="manifest initialization",
                        target="Cargo.toml",
                        attempts=(
                            _SetupAttempt(["cargo", "init", "--name", "app"], env=cargo_env),
                        ),
                    )
                for d in deps:
                    cmd = ["cargo", "add", d.package]
                    if d.version:
                        cmd.extend(["--version", d.version])
                    await _run_setup_attempts(
                        runtime,
                        ecosystem="rust",
                        step="package installation",
                        target=d.package,
                        attempts=(
                            _SetupAttempt(cmd, env=cargo_env),
                            _SetupAttempt([*cmd, "--offline"], env=cargo_env),
                        ),
                    )

            elif eco_name == "zig":
                zig_env = {
                    "ZIG_GLOBAL_CACHE_DIR": "/oswald-cache/zig",
                    "ZIG_LOCAL_CACHE_DIR": "/tmp/oswald-zig-local",  # noqa: S108
                }
                fallback_env = {
                    **zig_env,
                    "ZIG_GLOBAL_CACHE_DIR": "/host-cache/zig",
                }
                for d in deps:
                    target = f"{d.package}@{d.version}" if d.version else d.package
                    cmd = ["zig", "fetch", "--save", target]
                    await _run_setup_attempts(
                        runtime,
                        ecosystem="zig",
                        step="package installation",
                        target=target,
                        attempts=(
                            _SetupAttempt(cmd, env=zig_env),
                            _SetupAttempt(cmd, env=fallback_env),
                        ),
                    )

    async def _run(
        self,
        request: str,
        report_dir: Path,
        *,
        base_ref: str | None,
        snapshot: Snapshot | None = None,
        previous: RunResult | None = None,
        require_plan_approval: bool = False,
        approved_spec: PlanSpec | None = None,
        network_disabled: bool | None = None,
    ) -> RunResult:
        if not request.strip():
            raise ValueError("Task request must not be blank")
        task_id = report_dir.name
        if network_disabled is None:
            network_disabled = self.network_disabled
        progress = RunProgress(task_id, interval=self.progress_interval)
        logger = structlog.get_logger()
        manager: WorktreeManager | None = None
        runtime: SandboxRuntime | None = None
        root: Path | None = None
        base_commit = previous.base_commit if previous else ""
        stage = "workspace"
        attempt = previous.attempts if previous else 0
        refs: list[ArtifactRef] = list(previous.artifacts) if previous else []
        resume_stage = (previous.resume_stage or previous.stage) if previous else "planner"
        findings = list(previous.findings) if previous else []
        workspace_restored = previous is None or not previous.patch_path
        start_attempt = max(previous.attempts, 1) if previous else 1
        repo_path = Path(previous.repo_path) if previous and previous.repo_path else self.repo_path
        workspace_kind = previous.workspace_kind if previous else "git"
        image_override = self.image or (previous.image_override if previous else None)
        if previous and "image_override" not in previous.model_fields_set:
            # Older reports stored only the selected image.
            image_override = image_override or previous.image or None
        image = image_override or ""
        wheelhouse = self.wheelhouse or (
            Path(previous.wheelhouse) if previous and previous.wheelhouse else None
        )
        python_runner = self.python_runner or (previous.python_runner if previous else None)
        resolved_env: ResolvedEnvironment | None = None
        baseline_python_inputs: dict[str, str] | None = None
        status: Literal["SUCCEEDED", "STOPPED", "FAILED", "CANCELLED"] = "STOPPED"
        reason = ""
        stop_kind: Literal["plan_approval", "clarification"] | None = None
        patch_path = previous.patch_path if previous else ""
        patch_exported = False
        cleanup_errors: list[str] = []
        budget_persister: BudgetPersister | None = None
        latest_tests: TestResults | None = None
        latest_review: ReviewVerdict | None = None
        approved_diff: str | None = None
        approved_workspace_hash: str = ""
        approved_base_commit: str = ""

        async def save[T: BaseArtifact](name: str, artifact: T, model: type[T]) -> T:
            # Revalidate even model_construct()/model_copy() outputs at every handoff.
            validated = model.model_validate_json(artifact.model_dump_json())
            if validated.task_id != task_id:
                raise ValueError(f"{name} belongs to another task")
            ref = await self.store.save(
                task_id,
                name,
                validated,
                produced_by=Provenance(agent=stage, attempt=max(attempt, 1)),
                inputs=tuple(refs[-1:]),
            )
            refs.append(ref)
            attempt_dir = report_dir / f"attempt-{attempt}"
            await asyncio.to_thread(
                atomic_write_text,
                attempt_dir / f"{name}.json",
                validated.model_dump_json(indent=2),
            )
            return validated

        async def saved[T: BaseArtifact](name: str, model: type[T]) -> T | None:
            ref = next((ref for ref in reversed(refs) if ref.name == name), None)
            if ref is None:
                return None
            artifact = await self.store.load(ref, model)
            if artifact.task_id != task_id:
                raise ValueError(f"{name} belongs to another task")
            return artifact

        def corrections(
            tests: TestResults | None,
            review: ReviewVerdict | None = None,
        ) -> list[Finding]:
            findings = []
            if tests is not None:
                clean_tests = (
                    tests.passed
                    and not tests.execution_error
                    and tests.exit_code == 0
                    and tests.tests_failed == 0
                )
                if not clean_tests:
                    findings.append(
                        Finding(
                            source="tester",
                            severity="major",
                            problem=tests.content,
                            evidence=tests.output[-500:],
                            expected_correction="Correct the implementation so the tests pass.",
                        )
                    )
            if review is not None and (review.verdict != "APPROVED" or review.blocking_issues):
                findings.extend(
                    Finding(
                        source="reviewer",
                        severity="major",
                        problem=issue,
                        expected_correction=review.content,
                    )
                    for issue in (review.blocking_issues or [review.summary])
                )
            return findings

        async def call[T](operation: Awaitable[T]) -> T:
            deadline = asyncio.timeout(self.stage_timeout)
            try:
                async with deadline:
                    return await operation
            except TimeoutError as exc:
                if not deadline.expired():
                    raise
                raise TimeoutError(
                    f"{stage} exceeded stage timeout ({self.stage_timeout:g} seconds)"
                ) from exc

        async def invoke[T](operation: Awaitable[T]) -> T:
            async with agent_scope(stage, task_id, max(attempt, 1), run=progress) as agent_progress:
                value = await call(operation)
                agent_progress.result(value)
                return value

        logger.info("run.started", task_id=task_id, image=image)
        try:
            if previous and previous.status == "STOPPED" and resume_stage in {"tester", "reviewer"}:
                test_results_art = await saved("test_results", TestResults)
                review_art = await saved("review", ReviewVerdict)
                if test_results_art and review_art:
                    findings = corrections(test_results_art, review_art)
                    start_attempt += 1
                    resume_stage = "coder"
                elif test_results_art is None:
                    resume_stage = "tester"
                else:
                    resume_stage = "reviewer"
            if previous and resume_stage == "coder" and start_attempt > 1 and not findings:
                test_results_art = await saved("test_results", TestResults)
                review_art = await saved("review", ReviewVerdict)
                if test_results_art or review_art:
                    findings = corrections(test_results_art, review_art)
            attempt = start_attempt if previous else 0
            if previous is None:
                if self.folder:
                    if base_ref is not None:
                        raise ValueError("Folder mode cannot use a Git reference")
                    snapshot = Snapshot(repo_path, None, "Folder")
                selected = (
                    snapshot
                    if snapshot is not None
                    else await call(resolve_snapshot(repo_path, base_ref))
                )
                repo_path = selected.root
                base_ref = selected.commit
                worktree_repo = repo_path
                if base_ref is None:
                    workspace_kind = "folder"
                    worktree_repo, folder_commit = await call(
                        create_folder_baseline(repo_path, self.output_dir, report_dir)
                    )
                    base_ref = base_commit = folder_commit
            else:
                worktree_repo = (
                    folder_baseline(report_dir) if workspace_kind == "folder" else repo_path
                )
            manager = WorktreeManager(
                worktree_repo,
                report_dir / "workspace",
                git_env=private_git_env() if workspace_kind == "folder" else None,
            )
            if not base_ref:
                raise ValueError("The run has no saved workspace baseline.")
            context = await call(manager.create_worktree(task_id, base_ref=base_ref))
            root = context.worktree_path
            base_commit = context.base_ref
            await asyncio.to_thread(
                atomic_write_text,
                report_dir / "request.json",
                PlannerInput(
                    task_id=task_id, request=request, workspace_root=root, base_commit=base_commit
                ).model_dump_json(indent=2),
            )
            if previous and previous.patch_path and resume_stage != "planner":
                target = report_dir / "final.patch"
                if await asyncio.to_thread(target.read_bytes):
                    baseline_python_inputs = await asyncio.to_thread(python_input_digests, root)
                    await call(manager.apply_patch(task_id, target))
            workspace_restored = True
            diff = WorktreeWorkspaceDiff(manager)
            deferred_runtime = _DeferredSandboxRuntime()
            stage = "planner"
            agents = self.agents(root, deferred_runtime, diff)
            for candidate in (
                agents.coder,
                agents.tester,
                agents.reviewer,
                agents.planner,
                getattr(agents.planner, "agent", None),
            ):
                guard = getattr(candidate, "budget_guard", None)
                if isinstance(guard, BudgetPersister):
                    budget_persister = guard
                    break
            if previous is not None and budget_persister is not None:
                budget_persister.restore_usage(task_id, previous.budget_usage)
            spec = approved_spec
            if (
                spec is None
                and previous
                and resume_stage not in {"workspace", "sandbox", "planner"}
            ):
                spec = await saved("spec", PlanSpec)
            restored_spec = spec is not None
            if spec is None:
                spec = await save(
                    "spec",
                    await invoke(
                        agents.planner.run(
                            PlannerInput(
                                task_id=task_id,
                                request=request,
                                workspace_root=root,
                                base_commit=base_commit,
                            )
                        )
                    ),
                    PlanSpec,
                )
            if spec.has_open_questions or spec.open_questions:
                stop_kind = "clarification"
                reason = "Unresolved planning questions: " + "; ".join(spec.open_questions)
            elif require_plan_approval and not restored_spec:
                stop_kind = "plan_approval"
                reason = "Plan saved. Approval is required before execution."
            else:
                stage = "sandbox"
                for test_root in spec.test_roots:
                    _, error = validate_custom_test_root(
                        root,
                        test_root,
                        {path for path in spec.target_files if not is_test_related_path(path)},
                    )
                    if error:
                        raise ValueError(error)
                stage = "setup"
                detected = {eco.name for eco in default_manifest_registry.detect_ecosystems(root)}
                if "python" in detected and detected - {"python"}:
                    raise SandboxError(
                        "Mixed Python and non-Python toolchains are unsupported in V1"
                    )
                if python_runner and detected - {"python"}:
                    raise SandboxError("--python-runner requires a Python workspace")
                paths = [*spec.target_files, *(task.target_file or "" for task in spec.tasks)]
                planned_ecosystems = {_dependency_ecosystem(dep) for dep in spec.dependencies}
                planned_other = any(
                    eco.name != "python"
                    and (
                        eco.name in planned_ecosystems
                        or any(Path(path).name in eco.manifest_files for path in paths)
                    )
                    for eco in default_manifest_registry.get_ecosystems()
                )
                greenfield_other = (
                    not detected
                    and not python_runner
                    and planned_other
                    and not any(Path(path).suffix == ".py" for path in paths)
                )
                project = (
                    await asyncio.to_thread(read_python_project, root, python_runner)
                    if (not detected and not greenfield_other) or detected == {"python"}
                    else None
                )
                if project:
                    if (
                        baseline_python_inputs is not None
                        and project.inputs != baseline_python_inputs
                    ):
                        raise SandboxError(
                            "Saved candidate changes Python environment inputs. Start a new run with those inputs in the base workspace."
                        )
                    image = image_override or default_manifest_registry.DEFAULT_IMAGE
                elif not image:
                    image = await _resolve_execution_image_with_plan(
                        root, spec, offline=network_disabled
                    )

                def _resolve_host_cache_mounts() -> dict[str, str]:
                    if project:
                        if not network_disabled or wheelhouse is None:
                            return {}
                        if not wheelhouse.is_dir():
                            raise SandboxError(f"Wheelhouse is not a directory: {wheelhouse}")
                        return {str(wheelhouse): "/host-cache/wheelhouse"}
                    mounts: dict[str, str] = {}
                    for eco in default_manifest_registry.get_ecosystems():
                        if eco.name == "python":
                            continue
                        cache_dir = Path(eco.host_cache_path).expanduser().resolve()
                        if cache_dir.is_dir():
                            mounts[str(cache_dir)] = f"/host-cache/{eco.name}"
                    return mounts

                host_cache_mounts = await asyncio.to_thread(_resolve_host_cache_mounts)

                dependencies = (
                    [dep for dep in spec.dependencies if _dependency_ecosystem(dep) != "python"]
                    if project is None
                    else []
                )
                runtime = self.sandbox(
                    SandboxConfig(
                        task_id=task_id,
                        workspace_path=root,
                        image=image,
                        network_disabled=network_disabled,
                        python_setup=project is not None,
                        read_only_workspace=project is not None or not dependencies,
                        host_cache_mounts=host_cache_mounts,
                        report_dir=report_dir,
                        dependency_cache=(
                            report_dir / "dependency-cache"
                            if any(
                                _dependency_ecosystem(dep) in {"go", "rust", "zig"}
                                for dep in dependencies
                            )
                            else None
                        ),
                    )
                )
                if not network_disabled:
                    stage = "sandbox"
                await call(runtime.start())
                stage = "setup"
                if project:
                    resolved_env = await invoke(
                        _setup_python_environment(
                            runtime,
                            root,
                            project,
                            prepared=bool(image_override),
                            wheelhouse=wheelhouse is not None,
                        )
                    )
                    deferred_runtime.python = resolved_env.interpreter
                    deferred_runtime.python_path = (
                        "/workspace/src:/workspace" if project.source_layout else "/workspace"
                    )
                else:
                    if dependencies:
                        await invoke(
                            self._setup_workspace_dependencies(
                                runtime, dependencies, workspace_root=root
                            )
                        )
                        await call(runtime.seal_workspace())
                    await runtime.isolate_network()
                    resolved_env = await _build_resolved_environment(
                        runtime, root, spec, host_cache_mounts
                    )
                deferred_runtime.bind(runtime)
                reuse_changes: CodeChanges | None = None
                for attempt in range(start_attempt, start_attempt + 2):
                    stage = "coder"
                    changes: CodeChanges | None = reuse_changes
                    if reuse_changes is not None:
                        logger.info("coder.reused", task_id=task_id, attempt=attempt)
                        changes = await save("code_changes", reuse_changes, CodeChanges)
                        reuse_changes = None
                    restored_changes = False
                    if (
                        previous
                        and restored_spec
                        and attempt == start_attempt
                        and resume_stage in {"tester", "reviewer"}
                    ):
                        changes = await saved("code_changes", CodeChanges)
                        restored_changes = changes is not None
                    # Only Tester may write tests. A production diff is impossible here.
                    if (
                        changes is None
                        and spec.target_files
                        and all(
                            is_test_related_path(path, spec.test_roots)
                            for path in spec.target_files
                        )
                    ):
                        changes = await save(
                            "code_changes",
                            CodeChanges(
                                task_id=task_id,
                                status="TEST_ONLY",
                                summary=spec.summary,
                                content="Test-only plan. Tester owns all requested edits.",
                                test_attention=spec.acceptance_criteria,
                            ),
                            CodeChanges,
                        )
                    if changes is None:
                        changes = await save(
                            "code_changes",
                            await invoke(
                                agents.coder.run(
                                    CoderInput(
                                        task_id=task_id,
                                        attempt=attempt,
                                        spec=spec,
                                        findings=findings,
                                        baseline_context=request,
                                    )
                                )
                            ),
                            CodeChanges,
                        )
                    if changes.status == "ESCALATED":
                        reason = changes.escalation or changes.summary
                        break
                    if runtime.status != SandboxStatus.RUNNING or not await call(
                        runtime.is_running()
                    ):
                        resource = getattr(runtime, "container_name", task_id)
                        status, reason = (
                            "FAILED",
                            f"Sandbox '{resource}' is not running (status={runtime.status.value}); "
                            f"cannot resume verification on workspace '{root}'",
                        )
                        break
                    stage = "tester"
                    if project:
                        await asyncio.to_thread(ensure_python_inputs, root, project)
                    tests: TestResults | None = None
                    if (
                        previous
                        and restored_changes
                        and attempt == start_attempt
                        and resume_stage == "reviewer"
                    ):
                        saved_tests = await saved("test_results", TestResults)
                        if saved_tests is not None:
                            current_candidate_hash = await asyncio.to_thread(
                                hash_workspace_state, root
                            )
                            if _is_test_evidence_compatible(
                                saved_tests,
                                base_commit=base_commit,
                                candidate_hash=current_candidate_hash,
                                environment=resolved_env,
                                require_verified_env=True,
                            ):
                                tests = saved_tests
                    if tests is None:
                        prior_tests = latest_tests
                        if prior_tests is None and previous and spec.test_amendments:
                            prior_tests = await saved("test_results", TestResults)
                        raw_tests = await invoke(
                            agents.tester.run(
                                TesterInput(
                                    task_id=task_id,
                                    attempt=attempt,
                                    spec=spec,
                                    changes=changes,
                                    corrections=[f.problem for f in findings],
                                    baseline_context=request,
                                    base_commit=base_commit,
                                    environment=resolved_env,
                                    previous_amendments=(
                                        prior_tests.test_amendments
                                        if prior_tests is not None
                                        else []
                                    ),
                                )
                            )
                        )
                        if raw_tests.provenance is None:
                            post_tester_hash = await asyncio.to_thread(hash_workspace_state, root)
                            raw_tests = raw_tests.model_copy(
                                update={
                                    "provenance": TestProvenance(
                                        base_commit=base_commit,
                                        candidate_hash=post_tester_hash,
                                        environment=resolved_env,
                                    )
                                }
                            )
                        tests = await save(
                            "test_results",
                            raw_tests,
                            TestResults,
                        )
                    latest_tests = tests
                    if project:
                        await asyncio.to_thread(ensure_python_inputs, root, project)
                    if tests.execution_error:
                        status, reason = "FAILED", tests.execution_error
                        break
                    # Tester can author tests: Reviewer must see the current cumulative patch
                    # and the full set of paths present in that candidate.
                    current_diff = await call(manager.get_diff(task_id))
                    reviewed_workspace_hash = await asyncio.to_thread(hash_workspace_state, root)
                    test_evidence_matches_candidate = _is_test_evidence_compatible(
                        tests,
                        base_commit=base_commit,
                        candidate_hash=reviewed_workspace_hash,
                        environment=resolved_env,
                    )
                    reviewed_files = collect_candidate_paths(
                        current_diff.diff, current_diff.files_changed
                    )
                    reviewed_changes = changes.model_copy(
                        update={
                            "status": "COMPLETED",
                            "diff": current_diff.diff,
                            "modified_files": reviewed_files,
                        }
                    )
                    reviewed_changes = await save("review_changes", reviewed_changes, CodeChanges)
                    stage = "reviewer"
                    raw_review = await invoke(
                        agents.reviewer.run(
                            ReviewerInput(
                                task_id=task_id,
                                attempt=attempt,
                                spec=spec,
                                changes=reviewed_changes,
                                test_results=tests,
                                baseline_context=request,
                            )
                        )
                    )
                    if raw_review.provenance is None:
                        raw_review = raw_review.model_copy(
                            update={
                                "provenance": ReviewProvenance(
                                    base_commit=base_commit,
                                    candidate_hash=reviewed_workspace_hash,
                                    diff_sha256=hashlib.sha256(
                                        reviewed_changes.diff.encode("utf-8")
                                    ).hexdigest(),
                                    test_results_sha256=compute_artifact_sha256(tests),
                                )
                            }
                        )
                    review = await save("review", raw_review, ReviewVerdict)
                    latest_review = review
                    clean_tests = (
                        tests.passed
                        and tests.tests_run > 0
                        and not tests.execution_error
                        and tests.exit_code == 0
                        and tests.tests_failed == 0
                        and test_evidence_matches_candidate
                    )
                    if not clean_tests and review.verdict == "APPROVED":
                        blocking_msg = (
                            "Test evidence is stale or incompatible with the reviewed candidate"
                            if not test_evidence_matches_candidate
                            else "Changes cannot be approved while tests fail"
                        )
                        review = review.model_copy(
                            update={
                                "verdict": "CHANGES_REQUESTED",
                                "blocking_issues": review.blocking_issues or [blocking_msg],
                            }
                        )
                        review = await save("review", review, ReviewVerdict)
                        latest_review = review
                    if clean_tests and review.verdict == "APPROVED" and not review.blocking_issues:
                        post_review_diff = await call(manager.get_diff(task_id))
                        post_review_hash = await asyncio.to_thread(hash_workspace_state, root)
                        if (
                            post_review_diff.diff != reviewed_changes.diff
                            or post_review_hash != reviewed_workspace_hash
                        ):
                            status, reason = (
                                "FAILED",
                                "Candidate changed after review; exported patch would not match "
                                "reviewed candidate.",
                            )
                            break
                        approved_diff = reviewed_changes.diff
                        approved_workspace_hash = reviewed_workspace_hash
                        approved_base_commit = base_commit
                        status, reason = "SUCCEEDED", "Tests passed and Reviewer approved"
                        break
                    if review.verdict == "REJECTED":
                        reason = review.summary + ": " + "; ".join(review.blocking_issues)
                        if attempt == start_attempt + 1:
                            break
                    elif not clean_tests:
                        stage = "tester"
                        reason = "Tests failed: " + tests.content
                    else:
                        reason = review.summary + ": " + "; ".join(review.blocking_issues)
                    if attempt == start_attempt + 1:
                        reason = "Correction limit reached (2 attempts per invocation). " + reason
                        break
                    findings = corrections(tests, review)
                    if (
                        clean_tests
                        and review.tests_only
                        and review.verdict == "CHANGES_REQUESTED"
                        and review.blocking_issues
                        and not spec.test_amendments
                        and await asyncio.to_thread(hash_workspace_state, root)
                        == reviewed_workspace_hash
                    ):
                        reuse_changes = changes
        except asyncio.CancelledError:
            status, reason = "CANCELLED", f"Cancelled during {stage}"
            raise
        except TimeoutError as exc:
            detail = str(exc) or f"Operation timed out during {stage}"
            status, reason = "FAILED", f"TimeoutError: {detail}"
        except Exception as exc:
            status, reason = "FAILED", f"{type(exc).__name__}: {exc}"
        finally:
            # Stop even after partial startup; preserve changes if snapshot or teardown fails.
            async def _teardown() -> None:
                nonlocal root, patch_path, patch_exported, cleanup_errors, status, reason
                if runtime is not None:
                    try:
                        await call(runtime.stop())
                    except BaseException as exc:
                        cleanup_errors.append(f"sandbox: {exc}")
                if root is None and manager is not None:
                    try:
                        candidate = manager.get_worktree_path(task_id)
                        if await asyncio.to_thread(candidate.is_dir):
                            root = candidate
                    except BaseException as exc:
                        cleanup_errors.append(f"candidate_worktree: {exc}")
                if root is not None and not workspace_restored:
                    cleanup_errors.append(
                        f"restore failed; saved patch preserved, worktree retained at {root}"
                    )
                if root is not None and manager is not None and workspace_restored:
                    try:
                        final_diff = await call(manager.get_diff(task_id))
                        final_hash = await asyncio.to_thread(hash_workspace_state, root)
                        if status == "SUCCEEDED" and (
                            approved_diff is None
                            or final_diff.diff != approved_diff
                            or final_hash != approved_workspace_hash
                            or base_commit != approved_base_commit
                        ):
                            status = "FAILED"
                            reason = (
                                "Candidate changed after review; exported patch would not match "
                                "reviewed candidate."
                            )
                        target = report_dir / "final.patch"
                        exported_diff = await call(
                            manager.export_patch(
                                task_id,
                                target,
                                base_ref=base_commit or None,
                            )
                        )
                        patch_exported = True
                        if status == "FAILED" and not exported_diff.patch_bytes:
                            await asyncio.to_thread(target.unlink, missing_ok=True)
                        else:
                            patch_path = str(target)
                    except BaseException as exc:
                        cleanup_errors.append(f"patch: {exc}; worktree retained at {root}")

            try:
                await _finish_cleanup(_teardown())
            except BaseException as exc:
                cleanup_errors.append(f"teardown: {exc}")

            if cleanup_errors and status != "CANCELLED":
                status = "FAILED"
                reason += "; Cleanup failed: " + "; ".join(cleanup_errors)
            result = RunResult(
                task_id=task_id,
                status=status,
                stage=stage,
                reason=reason,
                attempts=attempt,
                base_commit=base_commit,
                workspace_root=str(root or ""),
                patch_path=patch_path,
                artifacts=refs,
                cleanup_errors=cleanup_errors,
                metrics=progress.snapshot(),
                tests_run=latest_tests.tests_run if latest_tests else 0,
                test_executions=latest_tests.test_executions if latest_tests else 0,
                unique_tests=latest_tests.unique_tests if latest_tests else None,
                repo_path=str(repo_path),
                workspace_kind=workspace_kind,
                image=image,
                image_override=image_override,
                network_disabled=network_disabled,
                wheelhouse=str(wheelhouse) if wheelhouse is not None else None,
                python_runner=python_runner,
                environment=resolved_env,
                resume_stage=(
                    resume_stage
                    if stage in {"workspace", "sandbox"}
                    or (stage == "setup" and resume_stage in {"tester", "reviewer"})
                    else stage
                ),
                findings=findings,
                budget_usage=(
                    budget_persister.get_usage(task_id)
                    if budget_persister is not None
                    else (previous.budget_usage if previous is not None else TaskBudgetUsage())
                ),
                stop_kind=stop_kind if status == "STOPPED" else None,
            )

            async def _persist_report(res: RunResult) -> None:
                await _finish_cleanup(
                    asyncio.to_thread(
                        atomic_write_text,
                        report_dir / "run.json",
                        res.model_dump_json(indent=2),
                    )
                )

            def _write_recovery_candidate(res: RunResult) -> Path | None:
                payload = res.model_dump_json(indent=2)
                candidates = [
                    report_dir / f"run-candidate-{uuid4().hex}.json",
                    self.output_dir / f"{task_id}.run-candidate.json",
                ]
                for candidate in candidates:
                    try:
                        atomic_write_text(candidate, payload)
                    except BaseException as cand_exc:
                        logger.warning(
                            "run.recovery_candidate_write_failed",
                            path=str(candidate),
                            error=str(cand_exc),
                        )
                        continue
                    return candidate
                return None

            async def _handle_report_write_failure(exc: BaseException) -> None:
                nonlocal status, reason, result
                logger.error("run.report_write_failed", error=str(exc))
                cleanup_errors.append(f"report: {exc}")
                if root is not None:
                    retained_msg = f"worktree retained at {root}"
                    if retained_msg not in cleanup_errors:
                        cleanup_errors.append(retained_msg)
                if status != "CANCELLED":
                    status = "FAILED"
                    reason = (
                        f"{reason}; Report write failed: {exc}"
                        if reason
                        else f"Report write failed: {exc}"
                    )
                result = result.model_copy(
                    update={
                        "status": status,
                        "reason": reason,
                        "cleanup_errors": list(cleanup_errors),
                    }
                )
                candidate_path = await _finish_cleanup(
                    asyncio.to_thread(_write_recovery_candidate, result)
                )
                if candidate_path is not None:
                    cleanup_errors.append(f"recoverable candidate: {candidate_path}")
                    result = result.model_copy(update={"cleanup_errors": list(cleanup_errors)})

            report_persisted = False
            try:
                await _persist_report(result)
                report_persisted = True
            except BaseException as exc:
                await _handle_report_write_failure(exc)

            if (
                report_persisted
                and root is not None
                and manager is not None
                and workspace_restored
                and patch_exported
                and not cleanup_errors
            ):
                try:
                    await _finish_cleanup(call(manager.remove_worktree(task_id)))
                    if await asyncio.to_thread(root.exists):
                        logger.warning(
                            "run.worktree_residual",
                            task_id=task_id,
                            path=str(root),
                        )
                except BaseException as exc:
                    cleanup_errors.append(f"worktree: {exc}")
                    if status != "CANCELLED":
                        status = "FAILED"
                        reason = (
                            f"{reason}; Cleanup failed: worktree: {exc}"
                            if reason
                            else f"Cleanup failed: worktree: {exc}"
                        )
                    result = result.model_copy(
                        update={
                            "status": status,
                            "reason": reason,
                            "cleanup_errors": list(cleanup_errors),
                        }
                    )
                    try:
                        await _persist_report(result)
                    except BaseException as report_exc:
                        await _handle_report_write_failure(report_exc)
            totals = result.metrics.model_dump(
                exclude={"agents", "tools", "first_token_seconds", "response_seconds"}
            )
            verification: dict[str, str | int] = {}
            if latest_tests is not None:
                verification.update(
                    tests_run=latest_tests.tests_run, tests_failed=latest_tests.tests_failed
                )
            if latest_review is not None:
                verification["verdict"] = latest_review.verdict
            if status != "SUCCEEDED":
                verification["reason"] = reason[:200]
            logger.log(
                20 if status == "SUCCEEDED" else 40 if status == "FAILED" else 30,
                "run.completed",
                task_id=task_id,
                status=status,
                stage=stage,
                attempts=attempt,
                patch_path=patch_path,
                report_path=str(report_dir / "run.json"),
                cleanup_errors=len(cleanup_errors),
                **totals,
                **verification,
            )
        return result
