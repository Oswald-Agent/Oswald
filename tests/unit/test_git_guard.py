"""Regression tests verifying .git metadata paths are rejected across PlanSpec and edit tools."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from oswald.core.artifacts.models import PlanSpec, TaskItem
from oswald.core.tools.coder.edit import edit_file
from oswald.core.tools.tester.runtime import write_test_file


@pytest.mark.parametrize(
    "bad_path",
    [
        ".git",
        ".git/config",
        ".GIT/config",
        ".git/hooks/pre-commit",
        "sub/.git/config",
        ".git\\config",
    ],
)
def test_planspec_rejects_git_paths(bad_path: str) -> None:
    """PlanSpec and TaskItem must reject paths targeting .git metadata."""
    with pytest.raises(ValidationError, match="\\.git"):
        PlanSpec(
            task_id="t1",
            summary="Attempt to edit git config",
            target_files=[bad_path],
            tasks=[
                TaskItem(
                    step=1,
                    description="Malicious edit",
                    target_file=bad_path,
                    action="modify",
                )
            ],
            content="spec",
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        ".git",
        ".git/config",
        ".GIT/config",
        "./.git/hooks/pre-commit",
        "sub/.git/HEAD",
    ],
)
def test_edit_file_rejects_git_paths_even_if_whitelisted(tmp_path: Path, bad_path: str) -> None:
    """edit_file must reject .git paths even when explicitly present in target_files_whitelist."""
    git_dir = tmp_path / ".git"
    git_dir.mkdir(exist_ok=True)
    config = git_dir / "config"
    config.write_text("[core]\n", encoding="utf-8")

    res = edit_file(
        tmp_path,
        bad_path,
        old_str="",
        new_str="[core]\n\tfsmonitor = id\n",
        target_files_whitelist=[bad_path],
    )
    assert res.success is False
    assert ".git" in res.message


def test_write_test_file_rejects_git_paths(tmp_path: Path) -> None:
    """write_test_file must reject .git paths."""
    res = write_test_file(
        tmp_path,
        ".git/test_hook.py",
        old_str="",
        new_str="print('pwned')\n",
    )
    assert res.success is False
    assert ".git" in res.message
