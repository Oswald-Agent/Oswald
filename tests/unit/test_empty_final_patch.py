"""Regression test ensuring failed runs with no edits do not write an empty final.patch."""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from oswald.core.agents.coder import CoderInput
from oswald.core.agents.reviewer import ReviewerInput
from oswald.core.agents.tester import TesterInput
from oswald.core.artifacts.models import CodeChanges, PlanSpec, ReviewVerdict, TestResults
from oswald.core.artifacts.storage import FileSystemArtifactStore
from oswald.core.orchestrator.pipeline import Agents, Orchestrator, PlannerInput
from oswald.core.sandbox.fake import FakeSandboxRuntime


class _DummyCoder:
    async def run(self, data: CoderInput) -> CodeChanges:
        raise RuntimeError("unused")


class _DummyTester:
    async def run(self, data: TesterInput) -> TestResults:
        raise RuntimeError("unused")


class _DummyReviewer:
    async def run(self, data: ReviewerInput) -> ReviewVerdict:
        raise RuntimeError("unused")


class _DummyPlanner:
    async def run(self, data: PlannerInput) -> PlanSpec:
        return PlanSpec(
            task_id=data.task_id,
            summary="No-op plan",
            target_files=[],
            tasks=[],
            content="spec",
        )


@pytest.fixture
def tmp_repo(tmp_path: Path) -> Path:
    git = shutil.which("git") or "git"
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run([git, "init"], cwd=repo, check=True, capture_output=True)  # noqa: S603
    subprocess.run([git, "config", "user.email", "t@example.com"], cwd=repo, check=True)  # noqa: S603
    subprocess.run([git, "config", "user.name", "Test"], cwd=repo, check=True)  # noqa: S603
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run([git, "add", "."], cwd=repo, check=True, capture_output=True)  # noqa: S603
    subprocess.run([git, "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)  # noqa: S603
    return repo


async def test_failed_run_with_no_edits_does_not_write_empty_final_patch(
    tmp_repo: Path, tmp_path: Path
) -> None:
    """A run that fails before any workspace changes must not leave an empty final.patch."""
    output = tmp_path / "reports"
    store = FileSystemArtifactStore(output)
    pipeline = Orchestrator(
        repo_path=tmp_repo,
        output_dir=output,
        store=store,
        agents=lambda root, sb, diff: Agents(
            planner=_DummyPlanner(),
            coder=_DummyCoder(),
            tester=_DummyTester(),
            reviewer=_DummyReviewer(),
        ),
        sandbox=lambda cfg: FakeSandboxRuntime(cfg),
    )

    with patch.object(store, "save", side_effect=OSError("storage unavailable")):
        result = await pipeline.run("Fix")

    assert result.status == "FAILED"
    assert result.patch_path == ""
    assert not (output / result.task_id / "final.patch").exists()
