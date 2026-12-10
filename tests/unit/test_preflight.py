"""Unit tests for preflight validation of LLM API keys and Docker availability."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from oswald.config import ModelEndpointConfig, Settings, UserModelConfig
from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.services.interactive import ExecutionError
from oswald.core.services.runtime import RuntimeOptions, preflight_check, resolve_agent_configs


def test_preflight_rejects_placeholder_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preflight_check raises ExecutionError when only placeholder key is configured."""
    for env in (
        "LLM_PROVIDER_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "NVIDIA_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "LLM_BASE_URL",
    ):
        monkeypatch.delenv(env, raising=False)

    settings = Settings()
    options = RuntimeOptions(repo=tmp_path, output=tmp_path / "out")

    with pytest.raises(ExecutionError, match="default placeholder"):
        preflight_check(settings, options)


def test_preflight_rejects_missing_docker_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preflight_check raises SandboxError when docker binary is absent."""
    monkeypatch.setenv("LLM_PROVIDER_KEY", "sk-real-key")
    monkeypatch.setattr("oswald.core.sandbox.docker_runtime.shutil.which", lambda _: None)

    settings = Settings()
    options = RuntimeOptions(repo=tmp_path, output=tmp_path / "out")

    with pytest.raises(SandboxError, match="not found on PATH"):
        preflight_check(settings, options)


def test_preflight_rejects_unreachable_docker_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preflight_check raises SandboxError when docker info exits non-zero."""
    monkeypatch.setenv("LLM_PROVIDER_KEY", "sk-real-key")
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.shutil.which", lambda _: "/usr/bin/docker"
    )
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.subprocess.run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1, stderr="Cannot connect to the Docker daemon"
        ),
    )

    settings = Settings()
    options = RuntimeOptions(repo=tmp_path, output=tmp_path / "out")

    with pytest.raises(SandboxError, match="not reachable"):
        preflight_check(settings, options)


def test_preflight_passes_with_key_and_healthy_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preflight_check succeeds when an API key is configured and docker info returns 0."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key")
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.shutil.which", lambda _: "/usr/bin/docker"
    )
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stderr=""),
    )

    settings = Settings()
    options = RuntimeOptions(repo=tmp_path, output=tmp_path / "out")
    preflight_check(settings, options)


def test_preflight_passes_with_user_model_entry_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preflight_check accepts per-model API key or base URL configured via UserModelConfig."""
    for env in (
        "LLM_PROVIDER_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "NVIDIA_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SUBQ_API_KEY",
        "EXPLABS_API_KEY",
        "LLM_BASE_URL",
    ):
        monkeypatch.delenv(env, raising=False)

    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.shutil.which", lambda _: "/usr/bin/docker"
    )
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stderr=""),
    )

    user_models = UserModelConfig(
        entries=[
            ModelEndpointConfig(
                id="custom-entry",
                model="openai/gpt-4o",
                api_key="sk-entry-key",
                base_url="https://proxy.example.com/v1",
            )
        ],
        agent_entries={
            "planner": "custom-entry",
            "coder": "custom-entry",
            "tester": "custom-entry",
            "reviewer": "custom-entry",
        },
    )
    options = RuntimeOptions(repo=tmp_path, output=tmp_path / "out", user_models=user_models)
    preflight_check(Settings(), options)


def test_gateway_credentials_follow_role_binding(tmp_path: Path) -> None:
    model = "gateway/Org/Shared"
    settings = Settings(
        default_model=model, llm_base_url="https://default.invalid", llm_provider_key="default-key"
    )
    catalog = UserModelConfig(
        entries=[
            ModelEndpointConfig(
                id=name, model=model, base_url=f"https://{name}.invalid", api_key=f"{name}-key"
            )
            for name in ("first", "second")
        ],
        agent_entries={"coder": "second", "tester": "first"},
    )
    roles = resolve_agent_configs(settings, catalog)
    assert roles["coder"].api_key == "second-key"
    assert roles["tester"].api_key == "first-key"
    assert roles["planner"].api_key is None and roles["planner"].configured
    catalog.entries[1].api_key = None
    with pytest.raises(ExecutionError, match="coder"):
        preflight_check(
            settings,
            RuntimeOptions(repo=tmp_path, output=tmp_path, user_models=catalog),
            check_docker=False,
        )


def test_preflight_passes_with_supported_linux_cgroup_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preflight_check succeeds when docker info confirms Linux OS and all cgroup limits."""
    import json

    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key")
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.shutil.which", lambda _: "/usr/bin/docker"
    )
    info = {
        "OSType": "linux",
        "CgroupVersion": "2",
        "MemoryLimit": True,
        "CpuCfsQuota": True,
        "PidsLimit": True,
    }
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(info), stderr=""),
    )

    preflight_check(Settings(), RuntimeOptions(repo=tmp_path, output=tmp_path / "out"))


@pytest.mark.parametrize(
    ("info", "expected_match"),
    [
        (
            {"OSType": "windows", "MemoryLimit": True, "CpuCfsQuota": True, "PidsLimit": True},
            "Unsupported Docker host OS 'windows'",
        ),
        (
            {"OSType": "linux", "MemoryLimit": False, "CpuCfsQuota": True, "PidsLimit": True},
            r"memory limits \(--memory\)",
        ),
        (
            {"OSType": "linux", "MemoryLimit": True, "CpuCfsQuota": False, "PidsLimit": False},
            r"CPU quota limits \(--cpus\), PID limits \(--pids-limit\)",
        ),
    ],
)
def test_preflight_rejects_unsupported_docker_host_configurations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    info: dict[str, object],
    expected_match: str,
) -> None:
    """Unsupported Docker OS or disabled cgroup controls yield a clear startup SandboxError."""
    import json

    monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key")
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.shutil.which", lambda _: "/usr/bin/docker"
    )
    monkeypatch.setattr(
        "oswald.core.sandbox.docker_runtime.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(info), stderr=""),
    )

    with pytest.raises(SandboxError, match=expected_match):
        preflight_check(Settings(), RuntimeOptions(repo=tmp_path, output=tmp_path / "out"))
