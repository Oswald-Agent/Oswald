"""Shared unit-test fixtures keeping the unit suite hermetic without Docker."""

from collections.abc import Sequence

import pytest

from oswald.core.sandbox.composite import compute_composite_tag
from oswald.core.sandbox.manifest import EcosystemConfig


@pytest.fixture(autouse=True)
def _stub_composite_image_for_unit_tests(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent non-composite unit tests from invoking real Docker via ensure_composite_image."""
    if request.path.name == "test_composite_runner.py":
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
