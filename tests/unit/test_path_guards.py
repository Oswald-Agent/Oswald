"""Regression tests for case-insensitive path guards and null-byte path handling."""

from pathlib import Path

import pytest

from oswald.core.tools.coder.edit import edit_file, is_protected_path, is_test_path
from oswald.core.tools.tester.runtime import write_test_file


@pytest.mark.parametrize(
    "path",
    [
        "Tests/a.py",
        "TEST/a.py",
        "Test_a.py",
        "FOO_TEST.PY",
        "CONFTEST.PY",
        "Tests\\a.py",
    ],
)
def test_is_test_path_case_insensitive(path: str) -> None:
    """is_test_path must match regardless of case."""
    assert is_test_path(path) is True


@pytest.mark.parametrize(
    "path",
    [
        "dockerfile",
        "DOCKERFILE.prod",
        "PYPROJECT.TOML",
        "UV.LOCK",
        ".GITHUB/workflows/ci.yml",
        ".ENV.local",
        "Requirements-dev.txt",
    ],
)
def test_is_protected_path_case_insensitive(path: str) -> None:
    """is_protected_path must match regardless of case."""
    assert is_protected_path(path) is True


def test_edit_file_handles_null_byte_gracefully(tmp_path: Path) -> None:
    """edit_file must return a structured failure on embedded null bytes instead of ValueError."""
    res = edit_file(
        tmp_path,
        "src/app\0.py",
        old_str="",
        new_str="x = 1\n",
        target_files_whitelist=["src/app\0.py"],
    )
    assert res.success is False
    assert "SecurityError" in res.message


def test_write_test_file_handles_null_byte_gracefully(tmp_path: Path) -> None:
    """write_test_file must return a structured failure on embedded null bytes."""
    res = write_test_file(
        tmp_path,
        "tests/test_app\0.py",
        old_str="",
        new_str="def test_x(): pass\n",
    )
    assert res.success is False
    assert "SecurityError" in res.message
