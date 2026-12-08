"""Shared composition of the local execution engine."""

import asyncio
import importlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from oswald.config import Settings
from oswald.core.agents.budget import TokenAndCostBudgetGuard
from oswald.core.agents.coder import CoderAgent
from oswald.core.agents.planner import PlannerAgent
from oswald.core.agents.reviewer import ReviewerAgent
from oswald.core.agents.tester import TesterAgent
from oswald.core.artifacts.models import PlanSpec
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.orchestrator.pipeline import Agent, Agents, Orchestrator, PlannerInput
from oswald.core.orchestrator.planner import PlannerAdapter
from oswald.core.sandbox import DockerSandboxRuntime
from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.services.interactive import ExecutionError
from oswald.core.vcs.workspace import WorkspaceDiff


class SavedPlanPlanner:
    """Optional adapter for a manually prepared plan bound to an exact commit.

    The default CLI uses PlannerAgent. A saved plan supports replay and diagnostics.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    async def run(self, data: PlannerInput) -> PlanSpec:
        raw = json.loads(await asyncio.to_thread(self.path.read_text, encoding="utf-8"))
        if raw["base_commit"] != data.base_commit:
            raise ValueError("Saved plan base_commit differs from the isolated repository snapshot")
        spec = PlanSpec.model_validate(raw["spec"])
        return PlanSpec.model_validate({**spec.model_dump(), "task_id": data.task_id})


@dataclass(frozen=True, slots=True)
class RuntimeOptions:
    repo: Path
    output: Path
    base_ref: str | None = None
    image: str | None = None
    network_disabled: bool = False
    stage_timeout: float = 1800
    progress_interval: float = 10
    plan: str | None = None
    planner: str | None = None


def preflight_check(
    settings: Settings,
    options: RuntimeOptions,
    *,
    check_llm: bool = True,
    check_docker: bool = True,
) -> None:
    """Validate LLM credentials and Docker daemon availability before running any agent."""
    models = (
        settings.planner_model,
        settings.coder_model,
        settings.tester_model,
        settings.reviewer_model,
    )
    uses_local_model = bool(settings.llm_base_url) or all(m.startswith("ollama") for m in models)
    if check_llm and not (options.plan or options.planner or uses_local_model):
        has_provider_key = any(bool(v and v.strip()) for v in settings.provider_api_keys().values())
        default_key = settings.llm_provider_key.strip()
        if not has_provider_key and default_key in {"", "your-llm-provider-key-here"}:
            raise ExecutionError(
                "No LLM API key configured (LLM_PROVIDER_KEY is still the default placeholder). "
                "Set LLM_PROVIDER_KEY or a provider-specific key (e.g. GEMINI_API_KEY, "
                "OPENAI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY, DEEPSEEK_API_KEY, NVIDIA_API_KEY)."
            )

    if not check_docker:
        return

    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise SandboxError(
            "Docker CLI ('docker') not found on PATH. Install and start Docker before running Oswald."
        )
    try:
        proc = subprocess.run(  # noqa: S603
            [docker_bin, "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxError(f"Failed to check Docker daemon availability: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise SandboxError(f"Docker daemon is not reachable: {detail}")


def build_orchestrator(options: RuntimeOptions) -> Orchestrator:
    from oswald.core.llm.adapters.litellm_adapter import LiteLLMAdapter, RetryConfig

    settings = Settings()
    preflight_check(
        settings,
        options,
        check_llm=isinstance(LiteLLMAdapter, type),
        check_docker=isinstance(DockerSandboxRuntime, type),
    )
    budget_guard = TokenAndCostBudgetGuard.from_settings(settings)
    client = LiteLLMAdapter(
        api_key=settings.llm_provider_key,
        api_base=settings.llm_base_url,
        timeout_seconds=settings.effective_timeout_seconds(),
        min_request_interval_seconds=settings.effective_min_request_interval_seconds(),
        use_profile_timeout="llm_timeout_seconds" not in settings.model_fields_set,
        use_profile_interval="llm_min_request_interval_seconds" not in settings.model_fields_set,
        default_stream=settings.effective_stream(),
        enable_thinking=settings.llm_enable_thinking,
        default_max_tokens=settings.llm_max_tokens,
        provider_api_keys=settings.provider_api_keys(),
        retry_config=RetryConfig(max_retries=settings.llm_max_retries),
    )

    def agents(root: Path, sandbox: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        if options.plan:
            planner: Agent[PlannerInput, PlanSpec] = SavedPlanPlanner(Path(options.plan).resolve())
        elif options.planner:
            module, separator, name = options.planner.partition(":")
            if not separator or not module or not name:
                raise ValueError("--planner must be module:factory")
            planner = cast(
                Agent[PlannerInput, PlanSpec], getattr(importlib.import_module(module), name)(root)
            )
        else:
            planner = PlannerAdapter(
                PlannerAgent(
                    client,
                    root,
                    model=settings.planner_model,
                    max_turns=settings.planner_max_turns,
                    context_window=settings.effective_context_window(settings.planner_model),
                    max_output_tokens=settings.effective_max_tokens(settings.planner_model),
                    budget_guard=budget_guard,
                )
            )
        return Agents(
            planner=planner,
            coder=CoderAgent(
                client,
                sandbox,
                diff,
                root,
                model=settings.coder_model,
                max_turns=settings.coder_max_turns,
                context_window=settings.effective_context_window(settings.coder_model),
                max_output_tokens=settings.effective_max_tokens(settings.coder_model),
                budget_guard=budget_guard,
            ),
            tester=TesterAgent(
                client,
                sandbox,
                root,
                model=settings.tester_model,
                max_turns=settings.tester_max_turns,
                context_window=settings.effective_context_window(settings.tester_model),
                max_output_tokens=settings.effective_max_tokens(settings.tester_model),
                budget_guard=budget_guard,
            ),
            reviewer=ReviewerAgent(
                client,
                model=settings.reviewer_model,
                workspace_root=root,
                max_turns=settings.reviewer_max_turns,
                context_window=settings.effective_context_window(settings.reviewer_model),
                max_output_tokens=settings.effective_max_tokens(settings.reviewer_model),
                budget_guard=budget_guard,
            ),
        )

    return Orchestrator(
        options.repo,
        options.output,
        FileSystemArtifactStore(options.output),
        agents,
        DockerSandboxRuntime,
        image=options.image,
        network_disabled=options.network_disabled,
        stage_timeout=options.stage_timeout,
        progress_interval=options.progress_interval,
    )
