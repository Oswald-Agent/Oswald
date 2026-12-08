"""Regression test ensuring CLI import does not eagerly import litellm."""

import subprocess
import sys


def test_cli_import_does_not_load_litellm() -> None:
    """Importing oswald.cli.__main__ must keep litellm lazy-loaded."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, oswald.cli.__main__; assert 'litellm' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
