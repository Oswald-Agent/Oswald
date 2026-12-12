"""Local interactive adapter for the existing pipeline and its saved reports."""

import asyncio
import hashlib
import json
import os
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlparse
from uuid import UUID, uuid4

from pydantic import ValidationError
from structlog.typing import EventDict

from oswald.config import (
    AGENT_ROLES,
    ModelEndpointConfig,
    Settings,
    UserModelConfig,
    load_user_model_config,
    mask_secret,
    save_user_model_config,
    user_models_config_path,
)
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.llm.adapters import redact_secrets
from oswald.core.llm.adapters.providers import list_provider_profiles, resolve_provider_profile
from oswald.core.orchestrator.pipeline import (
    CheckpointRecoveryError,
    Orchestrator,
    PendingPlan,
    RunInUseError,
    RunResult,
    SavedRunChangedError,
    editable_plan_fields,
    pending_plan,
)
from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.services.interactive import (
    AgentModelState,
    AgentName,
    AgentTarget,
    Answer,
    Clarification,
    ConfiguredModel,
    ExecutionError,
    ModelConfigView,
    ModelEntryInput,
    Outcome,
    PatchReview,
    PlanReview,
    PlanStep,
    ProgressSink,
    Project,
    ProviderInfo,
    ReviewFile,
    RunState,
    SavedRun,
    Workspace,
)
from oswald.core.services.progress import publish_progress
from oswald.core.services.runtime import RuntimeOptions, build_orchestrator, resolve_agent_configs
from oswald.core.vcs.exceptions import GitUnavailableError, WorktreeError
from oswald.core.vcs.folder import folder_baseline, folder_paths
from oswald.core.vcs.patch import FilePatch, PatchError, apply_selected, parse_patch, validate_patch
from oswald.core.vcs.snapshot import Snapshot, resolve_snapshot, snapshot_paths
from oswald.observability.logging import configure_logging

_STATES: dict[str, RunState] = {
    "SUCCEEDED": "Succeeded",
    "FAILED": "Failed",
    "STOPPED": "Stopped",
    "CANCELLED": "Cancelled",
}


def _run_id(value: str) -> bool:
    try:
        return UUID(value).hex == value
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class _PreparedReview:
    review: PatchReview
    base_commit: str
    workspace_kind: Literal["git", "folder"]
    files: tuple[FilePatch, ...]
    digest: bytes


def _validate_model_id(raw: str) -> str:
    model = raw.strip()
    if not model:
        raise ExecutionError("Model identifier must not be empty.")
    if any(ch.isspace() or ord(ch) < 32 for ch in model):
        raise ExecutionError("Model identifier must not contain spaces or control characters.")
    return model


def _validate_base_url(raw: str | None) -> str | None:
    if raw is None:
        return None
    url = raw.strip()
    if not url:
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ExecutionError("Provider URL must not contain spaces or control characters.")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ExecutionError("Provider URL must be a valid http:// or https:// URL.")
    return url


def _validate_api_key(raw: str | None) -> str | None:
    if raw is None:
        return None
    key = raw.strip()
    if not key:
        return None
    if any(ord(ch) < 32 or ch in "\r\n" for ch in key):
        raise ExecutionError("API key contains invalid control characters.")
    return key


class LocalExecution:
    def __init__(
        self,
        options: RuntimeOptions,
        *,
        verbose: bool = False,
        settings: Settings | None = None,
        models_path: Path | None = None,
    ) -> None:
        self.options = replace(options, output=options.output.resolve())
        self.verbose = verbose
        self.store = FileSystemArtifactStore(self.options.output)
        self._settings = settings or options.settings or Settings()
        self._models_path = models_path or user_models_config_path()
        self._model_load_error = ""
        if options.user_models is not None:
            self._user_models = options.user_models.model_copy(deep=True)
        else:
            try:
                self._user_models = load_user_model_config(self._models_path)
            except (OSError, ValueError) as exc:
                self._user_models = UserModelConfig()
                self._model_load_error = f"Could not load saved models ({type(exc).__name__})."
        self._has_unsaved_changes = False
        self._snapshot: Snapshot | None = None
        self._workspace: Workspace | None = None
        self._running = False
        self._reviews: dict[str, _PreparedReview] = {}
        self._completed_reviews: set[str] = set()
        self._applying_review = False

    def _safe_error(self, message: str) -> ExecutionError:
        return ExecutionError(
            redact_secrets(message, self._settings.known_secrets(self._user_models))
        )

    def _build_model_view(self) -> ModelConfigView:
        env_keys = self._settings.provider_api_keys()
        providers = tuple(
            ProviderInfo(
                name=profile.name,
                prefixes=profile.prefixes,
                api_key_env=profile.api_key_env,
                env_configured=bool(
                    profile.api_key_env
                    and (env_keys.get(profile.api_key_env) or os.getenv(profile.api_key_env))
                ),
            )
            for profile in list_provider_profiles()
        )
        entries = tuple(
            ConfiguredModel(
                id=entry.id,
                label=entry.label or entry.model,
                model=entry.model,
                provider=resolve_provider_profile(entry.model).name,
                base_url=entry.base_url,
                masked_key=mask_secret(entry.api_key),
                has_key=bool(entry.api_key),
            )
            for entry in self._user_models.entries
        )
        resolved = resolve_agent_configs(self._settings, self._user_models)
        agents = tuple(
            AgentModelState(
                role=cast(AgentName, role),
                entry_id=resolved[role].entry_id,
                model=(
                    resolved[role].model
                    if (
                        resolved[role].configured
                        or resolved[role].entry_id is not None
                        or role in self._user_models.agent_models
                        or f"{role}_model" in self._settings.model_fields_set
                        or "default_model" in self._settings.model_fields_set
                    )
                    else ""
                ),
                configured=resolved[role].configured,
            )
            for role in AGENT_ROLES
        )
        return ModelConfigView(
            entries=entries,
            providers=providers,
            agents=agents,
            providers_ready=all(agent.configured for agent in agents),
            config_path=str(self._models_path),
            has_unsaved_changes=self._has_unsaved_changes,
            warning=self._model_load_error,
        )

    def _new_entry_id(self, model: str) -> str:
        existing = {entry.id for entry in self._user_models.entries}
        slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")[:28] or "model"
        candidate = slug
        while candidate in existing:
            candidate = f"{slug}-{uuid4().hex[:6]}"
        return candidate

    async def model_state(self) -> ModelConfigView:
        return self._build_model_view()

    async def save_model_entry(self, entry: ModelEntryInput) -> ModelConfigView:
        model = _validate_model_id(entry.model)
        label = entry.label.strip() or model
        base_url = _validate_base_url(entry.base_url)

        entries = list(self._user_models.entries)
        existing_index = (
            next((i for i, item in enumerate(entries) if item.id == entry.id), None)
            if entry.id is not None
            else None
        )
        if entry.id is not None and existing_index is None:
            raise ExecutionError("The selected model entry no longer exists.")

        if entry.api_key is None:
            api_key = entries[existing_index].api_key if existing_index is not None else None
        else:
            api_key = _validate_api_key(entry.api_key)

        entry_id = entry.id if entry.id is not None else self._new_entry_id(model)
        updated = ModelEndpointConfig(
            id=entry_id,
            label=label,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        if existing_index is not None:
            entries[existing_index] = updated
        else:
            entries.append(updated)

        agent_entries = dict(self._user_models.agent_entries)
        agent_models = dict(self._user_models.agent_models)
        target_roles: set[str] = set()
        for target in entry.targets:
            if target == "all":
                target_roles.update(AGENT_ROLES)
            else:
                target_roles.add(target)
        for role in target_roles:
            agent_entries[role] = entry_id
            agent_models.pop(role, None)

        self._user_models = UserModelConfig(
            entries=entries,
            agent_entries=agent_entries,
            agent_models=agent_models,
        )
        self._has_unsaved_changes = True
        return self._build_model_view()

    async def delete_model_entry(self, entry_id: str) -> ModelConfigView:
        entries = [entry for entry in self._user_models.entries if entry.id != entry_id]
        if len(entries) == len(self._user_models.entries):
            raise ExecutionError("The selected model entry no longer exists.")
        agent_entries = {
            role: eid for role, eid in self._user_models.agent_entries.items() if eid != entry_id
        }
        self._user_models = UserModelConfig(
            entries=entries,
            agent_entries=agent_entries,
            agent_models=dict(self._user_models.agent_models),
        )
        self._has_unsaved_changes = True
        return self._build_model_view()

    async def select_agent_model(
        self,
        target: AgentTarget,
        *,
        entry_id: str | None = None,
        model: str | None = None,
    ) -> ModelConfigView:
        roles = AGENT_ROLES if target == "all" else (target,)
        agent_entries = dict(self._user_models.agent_entries)
        agent_models = dict(self._user_models.agent_models)

        if entry_id is not None:
            if not any(entry.id == entry_id for entry in self._user_models.entries):
                raise ExecutionError("The selected model entry no longer exists.")
            for role in roles:
                agent_entries[role] = entry_id
                agent_models.pop(role, None)
        elif model is not None:
            validated_model = _validate_model_id(model)
            for role in roles:
                agent_models[role] = validated_model
                agent_entries.pop(role, None)
        else:
            raise ExecutionError("Choose a configured entry or enter a model identifier.")

        self._user_models = UserModelConfig(
            entries=list(self._user_models.entries),
            agent_entries=agent_entries,
            agent_models=agent_models,
        )
        self._has_unsaved_changes = True
        return self._build_model_view()

    async def persist_models(self) -> ModelConfigView:
        try:
            await asyncio.to_thread(save_user_model_config, self._user_models, self._models_path)
        except OSError as exc:
            raise self._safe_error(f"Could not save model configuration: {exc}") from exc
        self._has_unsaved_changes = False
        return self._build_model_view()

    async def _project_snapshot(self) -> Snapshot:
        if self._snapshot is None:
            self._snapshot = (
                Snapshot(self.options.repo.resolve(), None, "Folder")
                if self.options.folder
                else await resolve_snapshot(self.options.repo, self.options.base_ref)
            )
        return self._snapshot

    async def workspace(self) -> Workspace:
        if self._workspace is not None:
            return self._workspace
        try:
            snapshot = await self._project_snapshot()
        except GitUnavailableError as exc:
            if self.options.base_ref is not None:
                raise ExecutionError(str(exc)) from exc
            return Workspace(Project(self.options.repo.resolve().name, "Folder"), ())
        except WorktreeError as exc:
            raise ExecutionError(str(exc)) from exc
        project = Project(snapshot.root.name, snapshot.reference)
        try:
            if snapshot.commit is None:
                return Workspace(project, await folder_paths(snapshot.root, self.options.output))
            paths = await snapshot_paths(snapshot, self.options.output)
        except (OSError, WorktreeError) as exc:
            raise ExecutionError(f"Cannot list workspace files: {exc}") from exc
        self._workspace = Workspace(project, paths)
        return self._workspace

    def _report_dir(self, run_id: str) -> Path:
        if not _run_id(run_id):
            raise ExecutionError("Invalid saved run identifier.")
        directory = self.options.output / run_id
        if directory.is_symlink() or not directory.is_dir():
            raise ExecutionError("Saved run directory is missing or invalid.")
        if any(
            (directory / name).is_symlink()
            for name in ("run.json", "request.json", "final.patch", "spec")
        ):
            raise ExecutionError(
                "Saved run contains linked artifacts. Inspect the report directory."
            )
        return directory

    async def _pending(self, result: RunResult) -> PendingPlan | None:
        try:
            return await pending_plan(result, self.store)
        except CheckpointRecoveryError as exc:
            raise ExecutionError(str(exc)) from exc

    def _plan_review(self, result: RunResult, plan: PendingPlan) -> PlanReview:
        spec = plan.spec
        return PlanReview(
            run_id=result.task_id,
            approval_token=plan.approval_token,
            path=str(self.store.path_for(plan.ref)),
            repository=result.repo_path,
            baseline=result.base_commit,
            summary=spec.summary,
            steps=tuple(
                PlanStep(task.step, task.action, task.description, task.target_file, task.details)
                for task in spec.tasks
            ),
            files=tuple(spec.target_files),
            dependencies=tuple(
                f"{item.ecosystem} · {item.package}{f' {item.version}' if item.version else ''}"
                for item in spec.dependencies
            ),
            acceptance_criteria=tuple(spec.acceptance_criteria),
            specification=spec.content,
            fields_json=json.dumps(editable_plan_fields(spec), ensure_ascii=False, indent=2),
        )

    async def _summary(self, directory: Path, project: Path | None) -> SavedRun:
        run_id = directory.name
        title, repository, stage = "Untitled run", "", "—"
        current = False
        state: RunState = "Recovery required"
        unavailable = ""
        activity = datetime.fromtimestamp((await asyncio.to_thread(directory.stat)).st_mtime, UTC)
        try:
            report = await asyncio.to_thread(self._report_dir, run_id)
            manifest = report / "run.json"
            activity = datetime.fromtimestamp(
                (await asyncio.to_thread(manifest.stat)).st_mtime, UTC
            )
            result = await Orchestrator.read_run(report)
            stage = result.stage
            repository = Path(result.repo_path).name
            current = bool(result.repo_path and project and Path(result.repo_path) == project)
            state = _STATES[result.status]
            if result.status != "SUCCEEDED" or (report / "request.json").is_file():
                request = await Orchestrator.read_request(report, result)
                title = " ".join(request.request.splitlines()[0].split())[:120] or title
            if result.status == "SUCCEEDED":
                if (
                    not result.patch_path
                    or not (report / "final.patch").is_file()
                    or result.cleanup_errors
                    or run_id in self._completed_reviews
                ):
                    unavailable = "This run already completed."
            elif result.stop_kind == "plan_cancelled":
                unavailable = "This plan was cancelled."
            else:
                self._validate_continuation(report, result)
                plan = await self._pending(result)
                if plan is not None:
                    state = (
                        "Awaiting clarification"
                        if plan.spec.open_questions
                        else "Awaiting plan approval"
                    )
        except ExecutionError as exc:
            state, unavailable = "Recovery required", str(exc)
        except (OSError, ValueError):
            state = "Recovery required"
            unavailable = (
                "Saved run or request is missing or malformed. Inspect its report directory."
            )
        return SavedRun(run_id, title, activity, state, stage, repository, current, unavailable)

    async def runs(self) -> tuple[SavedRun, ...]:
        try:
            project = (await self._project_snapshot()).root
        except WorktreeError:
            project = None
        try:
            directories = await asyncio.to_thread(
                lambda: (
                    tuple(
                        path
                        for path in self.options.output.iterdir()
                        if _run_id(path.name) and path.is_dir() and not path.is_symlink()
                    )
                    if self.options.output.is_dir()
                    else ()
                )
            )
        except OSError as exc:
            raise ExecutionError(
                "Cannot list the run directory. Check --output and its permissions."
            ) from exc
        summaries = []
        for directory in directories:
            try:
                summaries.append(await self._summary(directory, project))
            except FileNotFoundError:
                # A run can be removed between listing and reading.
                continue
        return tuple(sorted(summaries, key=lambda run: (run.activity, run.id), reverse=True))

    @staticmethod
    def _validate_continuation(report: Path, result: RunResult) -> None:
        if result.cleanup_errors:
            raise ExecutionError(
                "Recover the retained workspace and resolve cleanup errors before resuming."
            )
        if (
            not result.repo_path
            or not result.base_commit
            or not Path(result.repo_path).is_absolute()
        ):
            raise ExecutionError(
                "Saved repository or base commit is missing. Confirm them before continuing from the CLI."
            )
        if result.patch_path and not (report / "final.patch").is_file():
            raise ExecutionError("The saved patch is missing. Restore final.patch before resuming.")
        if result.workspace_kind == "folder":
            try:
                folder_baseline(report)
            except WorktreeError as exc:
                raise ExecutionError(str(exc)) from exc

    async def submit(self, request: str, progress: ProgressSink) -> Outcome:
        try:
            snapshot = await self._project_snapshot()
        except WorktreeError as exc:
            raise ExecutionError(str(exc)) from exc
        options = replace(
            self.options,
            repo=snapshot.root,
            settings=self._settings,
            user_models=self._user_models.model_copy(deep=True),
        )
        progress(Project(snapshot.root.name, snapshot.reference))
        return await self._execute(
            options,
            progress,
            lambda pipeline: pipeline.run(request, snapshot=snapshot, require_plan_approval=True),
        )

    async def resume(
        self,
        run_id: str,
        progress: ProgressSink,
        *,
        answers: tuple[Answer, ...] = (),
        approval_token: str | None = None,
    ) -> Outcome:
        report = await asyncio.to_thread(self._report_dir, run_id)
        try:
            previous = await Orchestrator.read_run(report)
            if previous.status == "SUCCEEDED" or previous.stop_kind == "plan_cancelled":
                if approval_token is not None:
                    raise SavedRunChangedError(
                        "The plan is no longer pending. Reopen it with /resume."
                    )
                return await self._outcome(previous)
            await Orchestrator.read_request(report, previous)
        except SavedRunChangedError as exc:
            raise ExecutionError(str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise ExecutionError(
                "Cannot read this run or its saved request. Inspect the run report."
            ) from exc
        self._validate_continuation(report, previous)
        repo = Path(previous.repo_path)
        if previous.workspace_kind == "git":
            try:
                snapshot = await resolve_snapshot(repo, previous.base_commit)
            except WorktreeError as exc:
                raise ExecutionError(
                    "The saved repository or commit is unavailable. Restore it before resuming."
                ) from exc
            if snapshot.root != repo or snapshot.commit != previous.base_commit:
                raise ExecutionError(
                    "The saved repository or commit no longer matches. Restore it before resuming."
                )
        progress(
            Project(
                repo.name,
                "Folder" if previous.workspace_kind == "folder" else previous.base_commit[:12],
            )
        )
        plan = await self._pending(previous)
        if approval_token is not None and (
            plan is None or plan.spec.open_questions or plan.approval_token != approval_token
        ):
            raise ExecutionError("The saved plan has changed. Reopen it with /resume.")
        if plan is not None and not plan.spec.open_questions and approval_token is None:
            return await self._outcome(previous, pending=plan)
        if plan is not None and plan.spec.open_questions:
            if not any(answer.text and answer.text.strip() for answer in answers):
                return await self._outcome(previous, pending=plan)
            if tuple(answer.question for answer in answers) != tuple(plan.spec.open_questions):
                raise ExecutionError(
                    "The saved questions have changed. Reopen the run before answering."
                )
        elif answers:
            raise ExecutionError("This run has no pending questions. Reopen it before continuing.")
        answers = tuple(
            Answer(answer.question, (answer.text or "").strip() or None) for answer in answers
        )
        clarification = (
            json.dumps(
                [
                    {
                        "question": answer.question,
                        "answer": answer.text or None,
                        "status": "answered" if answer.text else "unanswered",
                    }
                    for answer in answers
                ],
                ensure_ascii=False,
                indent=2,
            )
            if answers
            else None
        )
        options = replace(
            self.options,
            repo=repo,
            image=None,  # The pipeline restores the saved execution image.
            network_disabled=previous.network_disabled,
            settings=self._settings,
            user_models=self._user_models.model_copy(deep=True),
        )
        return await self._execute(
            options,
            progress,
            lambda pipeline: pipeline.continue_task(
                run_id,
                clarification=clarification,
                expected_report=previous,
                require_plan_approval=True,
                approval_token=approval_token,
            ),
        )

    async def save_plan(
        self, plan: PlanReview, *, specification: str, fields_json: str
    ) -> PlanReview:
        try:
            result = await Orchestrator.save_pending_plan(
                self.options.output,
                plan.run_id,
                self.store,
                approval_token=plan.approval_token,
                specification=specification,
                fields_json=fields_json,
            )
        except ValidationError as exc:
            problem = exc.errors(include_input=False, include_context=False)[0]
            location = ".".join(map(str, problem["loc"])) or "Plan"
            raise ExecutionError(f"{location}: {problem['msg']}") from exc
        except (OSError, ValueError) as exc:
            raise ExecutionError(str(exc)) from exc
        pending = await self._pending(result)
        if pending is None:
            raise ExecutionError(
                "The saved plan is no longer awaiting approval. Reopen it with /resume."
            )
        return self._plan_review(result, pending)

    async def cancel_plan(self, run_id: str, approval_token: str) -> Outcome:
        if self._running or self._applying_review:
            raise ExecutionError("Wait for the active operation to finish.")
        try:
            result = await Orchestrator.cancel_pending_plan(
                self.options.output,
                run_id,
                self.store,
                approval_token=approval_token,
            )
        except (RunInUseError, SavedRunChangedError, CheckpointRecoveryError) as exc:
            raise ExecutionError(str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise ExecutionError("Cannot save the cancellation. Inspect the run report.") from exc
        return await self._outcome(result)

    async def _execute(
        self,
        options: RuntimeOptions,
        progress: ProgressSink,
        execute: Callable[[Orchestrator], Awaitable[RunResult]],
    ) -> Outcome:
        if self._running or self._applying_review:
            raise ExecutionError("Wait for the active operation to finish.")
        self._running = True
        completed_id: str | None = None
        loop = asyncio.get_running_loop()
        owner = threading.get_ident()

        def receive(event: EventDict) -> None:
            nonlocal completed_id
            if threading.get_ident() != owner:
                loop.call_soon_threadsafe(receive, dict(event))
                return
            task_id = event.get("task_id")
            if (
                event.get("event") == "run.completed"
                and isinstance(task_id, str)
                and _run_id(task_id)
            ):
                completed_id = task_id
            publish_progress(event, progress)

        try:
            pipeline = await asyncio.to_thread(build_orchestrator, options)
            with configure_logging(options.output, verbose=self.verbose, on_event=receive):
                result = await execute(pipeline)
        except asyncio.CancelledError:
            if completed_id is None:
                raise
            try:
                result = await Orchestrator.read_run(options.output / completed_id)
            except (OSError, ValueError) as exc:
                raise ExecutionError("Cancelled. The final report could not be read.") from exc
        except (
            RunInUseError,
            SavedRunChangedError,
            CheckpointRecoveryError,
            WorktreeError,
            SandboxError,
        ) as exc:
            raise self._safe_error(str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise ExecutionError(
                f"Execution could not start ({type(exc).__name__}). Check the runtime settings and saved logs."
            ) from exc
        finally:
            self._running = False
        return await self._outcome(result)

    def _review_patch(self, result: RunResult) -> bytes:
        directory = self._report_dir(result.task_id)
        patch = directory / "final.patch"
        if Path(result.patch_path) != patch or not patch.is_file():
            raise ExecutionError("The saved final.patch is missing or invalid. Inspect the report.")
        return patch.read_bytes()

    async def _prepare_review(self, result: RunResult) -> PatchReview | None:
        if result.task_id in self._completed_reviews:
            return None
        if result.task_id in self._reviews:
            return self._reviews[result.task_id].review

        def prepare(data: bytes) -> _PreparedReview | None:
            files = parse_patch(data)
            if not files:
                return None
            if not Path(result.repo_path).is_absolute() or not re.fullmatch(
                r"(?:[0-9a-f]{40}|[0-9a-f]{64})", result.base_commit
            ):
                raise ExecutionError("The saved repository or base commit is missing or invalid.")
            review = PatchReview(
                result.task_id,
                result.repo_path,
                tuple(
                    ReviewFile(
                        file.source,
                        file.destination,
                        file.kind,
                        file.data.decode(errors="backslashreplace"),
                    )
                    for file in files
                ),
            )
            return _PreparedReview(
                review,
                result.base_commit,
                result.workspace_kind,
                files,
                hashlib.sha256(data).digest(),
            )

        data = await asyncio.to_thread(self._review_patch, result)
        prepared = await asyncio.to_thread(prepare, data)
        if prepared is None:
            return None
        await validate_patch(self.options.output, prepared.files, data)
        if result.task_id in self._completed_reviews:
            return None
        return self._reviews.setdefault(result.task_id, prepared).review

    async def complete_review(self, run_id: str, decisions: tuple[bool, ...]) -> None:
        if self._running or self._applying_review:
            raise ExecutionError("Wait for the active operation to finish.")
        if run_id in self._completed_reviews:
            raise ExecutionError("This patch review is already complete.")
        prepared = self._reviews.get(run_id)
        if prepared is None:
            raise ExecutionError("This patch is unavailable for review.")
        if len(decisions) != len(prepared.files) or any(
            type(item) is not bool for item in decisions
        ):
            raise ExecutionError("Decide every file before completing review.")
        if not any(decisions):
            self._completed_reviews.add(run_id)
            del self._reviews[run_id]
            return

        self._applying_review = True
        task = asyncio.create_task(self._apply_review(prepared, decisions))
        try:
            # Own the Git operation through completion, even if a caller stops waiting.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            task.result()
            self._completed_reviews.add(run_id)
            del self._reviews[run_id]
        finally:
            self._applying_review = False

    async def _apply_review(self, prepared: _PreparedReview, decisions: tuple[bool, ...]) -> None:
        run_id = prepared.review.run_id
        try:
            report = await asyncio.to_thread(self._report_dir, run_id)
            result = await Orchestrator.read_run(report)
            if (
                result.status != "SUCCEEDED"
                or result.workspace_kind != prepared.workspace_kind
                or result.cleanup_errors
                or result.repo_path != prepared.review.repository
                or result.base_commit != prepared.base_commit
            ):
                raise ExecutionError(
                    "The saved run changed. Restore the original run report and retry."
                )

            def patch_unchanged() -> bool:
                return hashlib.sha256(self._review_patch(result)).digest() == prepared.digest

            if not await asyncio.to_thread(patch_unchanged):
                raise ExecutionError(
                    "final.patch changed during review. Restore the original patch and retry."
                )
        except (OSError, ValueError) as exc:
            raise ExecutionError(
                "Cannot read the saved run or patch. Restore the artifacts and retry."
            ) from exc

        repository = Path(prepared.review.repository)
        # Protect all run artifacts when the output directory is inside the worktree.
        output = self.options.output
        protected = output if output != repository and output.is_relative_to(repository) else report
        try:
            baseline = folder_baseline(report) if prepared.workspace_kind == "folder" else None
            await apply_selected(
                repository,
                prepared.base_commit,
                prepared.files,
                decisions,
                baseline=baseline,
                protected=protected.relative_to(repository).as_posix()
                if protected.is_relative_to(repository)
                else None,
            )
        except (PatchError, WorktreeError) as exc:
            raise ExecutionError(str(exc)) from exc

    async def _outcome(self, result: RunResult, *, pending: PendingPlan | None = None) -> Outcome:
        report = self.options.output / result.task_id / "run.json"
        state = _STATES[result.status]
        detail = ""
        questions = None
        plan = None
        if result.cleanup_errors:
            state = "Recovery required"
            detail = "Inspect cleanup errors in the saved run report."
        else:
            try:
                pending = pending or await self._pending(result)
            except ExecutionError as exc:
                state, detail = "Recovery required", str(exc)
            if pending is not None:
                if pending.spec.open_questions:
                    state = "Awaiting clarification"
                    questions = Clarification(result.task_id, tuple(pending.spec.open_questions))
                else:
                    state = "Awaiting plan approval"
                    plan = self._plan_review(result, pending)
            elif result.stop_kind == "plan_cancelled":
                detail = result.reason
        if state == "Failed":
            detail = f"Execution failed during {result.stage}. See the saved report for details."
        review = None
        review_error = ""
        if state == "Succeeded" and result.patch_path:
            try:
                review = await self._prepare_review(result)
            except (ExecutionError, PatchError) as exc:
                review_error = str(exc)
            except OSError:
                review_error = "Cannot read final.patch. Check the saved patch and its permissions."
        return Outcome(
            state,
            str(report),
            result.patch_path if plan is None else "",
            questions,
            detail,
            review,
            review_error,
            plan,
        )
