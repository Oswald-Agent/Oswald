"""Root pytest configuration and shared fixtures."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from oswald.core.sandbox.composite import compute_composite_tag
from oswald.core.sandbox.manifest import EcosystemConfig


@pytest.fixture
def sample_fixture() -> str:
    """Sample fixture available across test suites."""
    return "oswald"


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep repository checks independent of a developer's live API configuration."""
    from oswald.config import Settings

    monkeypatch.setattr(Settings, "model_config", {**Settings.model_config, "env_file": None})
    for field in Settings.model_fields.values():
        if isinstance(field.validation_alias, str):
            monkeypatch.delenv(field.validation_alias, raising=False)
    monkeypatch.setenv("OSWALD_MODELS_CONFIG", str(tmp_path / "oswald-models.json"))


@pytest.fixture(autouse=True)
def _stub_composite_image_for_unit_tests(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent non-composite unit tests from invoking real Docker via ensure_composite_image."""
    if request.path.parent.name != "unit" or request.path.name == "test_composite_runner.py":
        return

    async def _fake_ensure_composite_image(
        ecosystems: Sequence[EcosystemConfig],
        tag: str | None = None,
        docker_bin: str = "docker",
        *,
        build_timeout_seconds: float | None = None,
        base_image: str | None = None,
    ) -> str:
        return tag or compute_composite_tag(ecosystems)

    monkeypatch.setattr(
        "oswald.core.orchestrator.pipeline.ensure_composite_image",
        _fake_ensure_composite_image,
    )
    monkeypatch.setattr(
        "oswald.core.sandbox.composite.ensure_composite_image",
        _fake_ensure_composite_image,
    )
