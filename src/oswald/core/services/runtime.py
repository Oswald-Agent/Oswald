"""Shared composition of the local execution engine."""

import asyncio
import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from oswald.config import (
    AGENT_ROLES,
    DEFAULT_PLACEHOLDER_KEY,
    ModelEndpointConfig,
    Settings,
    UserModelConfig,
)
from oswald.core.agents.budget import TokenAndCostBudgetGuard
from oswald.core.agents.coder import CoderAgent
from oswald.core.agents.planner import PlannerAgent
from oswald.core.agents.reviewer import ReviewerAgent
from oswald.core.agents.tester import TesterAgent
from oswald.core.artifacts.models import PlanSpec
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.llm.adapters.providers import resolve_provider_profile
from oswald.core.llm.protocol import LLMClient
from oswald.core.orchestrator.pipeline import Agent, Agents, Orchestrator, PlannerInput
from oswald.core.orchestrator.planner import PlannerAdapter
from oswald.core.sandbox import DockerSandboxRuntime
from oswald.core.sandbox.docker_runtime import check_docker_available
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.sandbox.python_environment import PythonRunner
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
    wheelhouse: Path | None = None
    python_runner: PythonRunner | None = None
    settings: Settings | None = None
    user_models: UserModelConfig | None = None
    folder: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedAgentConfig:
    """Resolved model and endpoint credentials for a single pipeline agent."""

    role: str
    entry_id: str | None
    model: str
    api_key: str | None
    api_base: str | None
    configured: bool


def _first_entry_for_model(
    user_models: UserModelConfig | None, model: str
) -> ModelEndpointConfig | None:
    if user_models is None:
        return None
    for entry in user_models.entries:
        if entry.model == model:
            return entry
    return None


def resolve_agent_configs(
    settings: Settings,
    user_models: UserModelConfig | None = None,
) -> dict[str, ResolvedAgentConfig]:
    """Resolve effective model, endpoint overrides, and credential readiness per agent."""
    entries_by_id = {entry.id: entry for entry in user_models.entries} if user_models else {}
    env_keys = settings.provider_api_keys()
    default_key_set = settings.llm_provider_key.strip() not in {"", DEFAULT_PLACEHOLDER_KEY}
    resolved: dict[str, ResolvedAgentConfig] = {}

    for role in AGENT_ROLES:
        entry: ModelEndpointConfig | None = None
        entry_id = user_models.agent_entries.get(role) if user_models else None
        if entry_id is not None:
            entry = entries_by_id.get(entry_id)
        if entry is not None:
            model = entry.model
        else:
            model = getattr(settings, f"{role}_model")
            if user_models:
                model = user_models.agent_models.get(role, model)
            entry_id = None

        profile = resolve_provider_profile(model)
        # A gateway ID can exist on several hosts. Only an explicit role binding
        # can select a saved endpoint for that ID.
        if entry is None and not profile.gateway_url_env:
            entry = _first_entry_for_model(user_models, model)
        api_key = entry.api_key.strip() if entry and entry.api_key else None
        api_base = entry.base_url.strip() if entry and entry.base_url else None
        provider_key = (
            (env_keys.get(profile.api_key_env) or os.getenv(profile.api_key_env))
            if profile.api_key_env
            else None
        )
        configured = bool(
            api_key
            or api_base
            or settings.llm_base_url
            or profile.name == "ollama"
            or (provider_key and provider_key.strip())
            or default_key_set
        )
        if profile.gateway_url_env:
            key = (
                provider_key
                if profile.api_key_env
                else (settings.llm_provider_key if default_key_set else None)
            )
            gateway_url, gateway_key = profile.gateway_endpoint(
                settings.gateway_urls(), key, api_base, api_key
            )
            configured = bool(gateway_key and gateway_url and model.partition("/")[2].strip())
        resolved[role] = ResolvedAgentConfig(
            role=role,
            entry_id=entry.id if entry and entry_id == entry.id else None,
            model=model,
            api_key=api_key,
            api_base=api_base,
            configured=configured,
        )
    return resolved


def preflight_check(
    settings: Settings,
    options: RuntimeOptions,
    *,
    check_llm: bool = True,
    check_docker: bool = True,
) -> None:
    """Validate LLM credentials and Docker daemon availability before running any agent."""
    resolved = resolve_agent_configs(settings, options.user_models)
    if check_llm:
        for cfg in resolved.values():
            if cfg.role == "planner" and (options.plan or options.planner):
                continue
            profile = resolve_provider_profile(cfg.model)
            if profile.gateway_url_env and not cfg.configured:
                raise ExecutionError(
                    f"Configure a model ID, URL and key for {cfg.role} via /model or "
                    f"{profile.gateway_url_env} and {profile.api_key_env or 'LLM_PROVIDER_KEY'}."
                )
    models = tuple(cfg.model for cfg in resolved.values())
    has_entry_endpoint = any(bool(cfg.api_key or cfg.api_base) for cfg in resolved.values())
    uses_local_model = (
        bool(settings.llm_base_url)
        or has_entry_endpoint
        or all(m.startswith("ollama") for m in models)
    )
    if check_llm and not (options.plan or options.planner or uses_local_model):
        has_provider_key = any(bool(v and v.strip()) for v in settings.provider_api_keys().values())
        default_key = settings.llm_provider_key.strip()
        if not has_provider_key and default_key in {"", DEFAULT_PLACEHOLDER_KEY}:
            raise ExecutionError(
                "No LLM API key configured (LLM_PROVIDER_KEY is still the default placeholder). "
                "Configure models and API keys via /model or set LLM_PROVIDER_KEY / a provider-specific key."
            )

    if not check_docker:
        return

    check_docker_available()


def build_orchestrator(options: RuntimeOptions) -> Orchestrator:
    from oswald.core.llm.adapters.litellm_adapter import (
        LiteLLMAdapter,
        ModelEndpoint,
        RetryConfig,
    )

    settings = options.settings or Settings()
    user_models = options.user_models
    resolved = resolve_agent_configs(settings, user_models)

    check_llm = isinstance(LiteLLMAdapter, type)
    check_docker = isinstance(DockerSandboxRuntime, type)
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
        gateway_urls=settings.gateway_urls(),
        gateway_provider=settings.llm_gateway_provider,
        retry_config=RetryConfig(max_retries=settings.llm_max_retries),
    )

    def _client_for(role: str) -> LLMClient:
        cfg = resolved[role]
        if cfg.api_key or cfg.api_base:
            return client.for_endpoint(ModelEndpoint(api_key=cfg.api_key, api_base=cfg.api_base))
        return client

    def agents(root: Path, sandbox: SandboxRuntime, diff: WorkspaceDiff) -> Agents:
        planner_cfg = resolved["planner"]
        coder_cfg = resolved["coder"]
        tester_cfg = resolved["tester"]
        reviewer_cfg = resolved["reviewer"]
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
                    _client_for("planner"),
                    root,
                    model=planner_cfg.model,
                    max_turns=settings.planner_max_turns,
                    context_window=settings.effective_context_window(planner_cfg.model),
                    max_output_tokens=settings.effective_max_tokens(planner_cfg.model),
                    budget_guard=budget_guard,
                )
            )
        return Agents(
            planner=planner,
            coder=CoderAgent(
                _client_for("coder"),
                sandbox,
                diff,
                root,
                model=coder_cfg.model,
                max_turns=settings.coder_max_turns,
                context_window=settings.effective_context_window(coder_cfg.model),
                max_output_tokens=settings.effective_max_tokens(coder_cfg.model),
                budget_guard=budget_guard,
            ),
            tester=TesterAgent(
                _client_for("tester"),
                sandbox,
                root,
                model=tester_cfg.model,
                max_turns=settings.tester_max_turns,
                context_window=settings.effective_context_window(tester_cfg.model),
                max_output_tokens=settings.effective_max_tokens(tester_cfg.model),
                budget_guard=budget_guard,
            ),
            reviewer=ReviewerAgent(
                _client_for("reviewer"),
                model=reviewer_cfg.model,
                workspace_root=root,
                max_turns=settings.reviewer_max_turns,
                context_window=settings.effective_context_window(reviewer_cfg.model),
                max_output_tokens=settings.effective_max_tokens(reviewer_cfg.model),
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
        wheelhouse=options.wheelhouse,
        python_runner=options.python_runner,
        folder=options.folder,
        stage_timeout=options.stage_timeout,
        progress_interval=options.progress_interval,
        preflight=lambda: preflight_check(
            settings,
            options,
            check_llm=check_llm,
            check_docker=check_docker,
        ),
    )
