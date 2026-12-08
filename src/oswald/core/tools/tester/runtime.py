"""Safe test authoring and command-execution tools for the Tester agent."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import structlog

from oswald.core.llm.types import ToolDefinition
from oswald.core.sandbox.exceptions import SandboxError, SandboxTimeoutError
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.tools.coder.edit import is_protected_path
from oswald.core.tools.coder.read import (
    MAX_TOOL_OUTPUT_BYTES,
    SHARED_READ_TOOL_DEFINITIONS,
    normalize_workspace_rel_path,
    parse_strict_bool,
    truncate_output,
    validate_workspace_path,
)
from oswald.core.tools.packages import LIST_INSTALLED_PACKAGES_TOOL_DEFINITION
from oswald.core.vcs.worktree import checkout_file_from_ref

logger = structlog.get_logger(component="tools.tester")

_EXCLUDED_DIRS = {
    ".git",
    ".oswald",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "htmlcov",
    ".coverage",
    ".tox",
    ".nox",
    ".hypothesis",
    "target",
    ".turbo",
    ".next",
    ".cache",
}

_EXCLUDED_FILE_PATTERNS = {
    ".coverage*",
    "*.coverage",
    "coverage.xml",
    "junit.xml",
    "test-results.xml",
    "report.xml",
    "report.html",
    ".hypothesis*",
}

_TEST_DIR_NAMES = {
    "test",
    "tests",
    "__tests__",
    "spec",
    "specs",
    "qa",
    "testing",
    "e2e",
    "cypress",
    "testcases",
    "integration",
    "t",
    "autotests",
    "verification",
    "acceptance",
    "benchmarks",
}

_KNOWN_SOURCE_ROOTS = {
    "src",
    "lib",
    "app",
    "pkg",
    "bin",
    "cmd",
    "internal",
    "source",
    "components",
}

_NON_TEST_SUBDIRS = {
    "fixtures",
    "fixture",
    "helpers",
    "helper",
    "utils",
    "util",
    "support",
    "common",
    "mocks",
    "mock",
    "data",
    "seeds",
    "seed",
}

_TEST_CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".mjs",
    ".cjs",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".scala",
    ".cs",
    ".rb",
    ".php",
    ".c",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
    ".swift",
    ".dart",
    ".zig",
    ".ex",
    ".exs",
    ".jl",
    ".sh",
}

_SHELL_OPERATOR_TOKENS = {"|", "&&", "||", ";", ">", ">>", "<", "2>&1", "1>&2", "&>"}

_MAX_SNAPSHOT_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per file limit for in-memory byte caching


def is_test_related_path(path: str) -> bool:
    """Recognize test paths across all language ecosystems and naming conventions."""
    clean = path.replace("\\", "/").strip().strip("/")
    candidate = Path(clean)
    name = candidate.name.lower()
    raw_name = candidate.name

    # 1. Known test configuration, runner, or setup manifests across stacks
    if (
        name
        in {
            "conftest.py",
            "tests.py",
            "pytest.ini",
            "runtests.jl",
            "setup_tests.py",
            "setup_test.py",
        }
        or fnmatch.fnmatch(name, "jest.config.*")
        or fnmatch.fnmatch(name, "vitest.config.*")
        or fnmatch.fnmatch(name, "jest.setup.*")
        or fnmatch.fnmatch(name, "vitest.setup.*")
        or fnmatch.fnmatch(name, "setupTests.*")
        or fnmatch.fnmatch(name, "setup_tests.*")
    ):
        return True

    # 2. Universal language-agnostic file naming patterns:
    #    Exact: test.*, tests.* (e.g. test.py, test.sh, tests.js)
    #    Prefix: test_*.*, test-*.*, Test*.* (e.g. test_parser.c, test-main.cpp, TestMath.cs)
    #    Suffix: *_test.*, *-test.*, *_spec.*, *-spec.* (e.g. server_test.go, client_spec.rb)
    #    Class/Type naming: *Test.*, *Tests.*, *TestCase.*, *TestSuite.*, *Spec.*, *Suite.*
    #    Infix/Double-extension: *.test.*, *.spec.* (e.g. App.test.tsx, route.spec.js)
    if (
        fnmatch.fnmatch(name, "test.*")
        or fnmatch.fnmatch(name, "tests.*")
        or fnmatch.fnmatch(name, "test_*.*")
        or fnmatch.fnmatch(name, "test-*.*")
        or fnmatch.fnmatch(name, "*_test.*")
        or fnmatch.fnmatch(name, "*-test.*")
        or fnmatch.fnmatch(name, "*_spec.*")
        or fnmatch.fnmatch(name, "*-spec.*")
        or fnmatch.fnmatch(name, "*.test.*")
        or fnmatch.fnmatch(name, "*.spec.*")
        or fnmatch.fnmatchcase(raw_name, "*Test.*")
        or fnmatch.fnmatchcase(raw_name, "*Tests.*")
        or fnmatch.fnmatchcase(raw_name, "*TestCase.*")
        or fnmatch.fnmatchcase(raw_name, "*TestSuite.*")
        or fnmatch.fnmatchcase(raw_name, "*Spec.*")
        or fnmatch.fnmatchcase(raw_name, "*Suite.*")
        or fnmatch.fnmatchcase(raw_name, "Test*.*")
    ):
        return True

    # 3. Code files inside recognized test directories (excluding fixture/helper subdirs)
    parent_parts = [p.lower() for p in candidate.parts[:-1]]
    return (
        any(part in _TEST_DIR_NAMES for part in parent_parts)
        and not any(part in _NON_TEST_SUBDIRS for part in parent_parts)
        and candidate.suffix.lower() in _TEST_CODE_EXTENSIONS
    )


def is_excluded_test_artifact(filename: str) -> bool:
    """Check if filename is a temporary test artifact (e.g. coverage, junit xml)."""
    name = filename.replace("\\", "/").split("/")[-1]
    return any(fnmatch.fnmatch(name, pat) for pat in _EXCLUDED_FILE_PATTERNS)


@dataclass(frozen=True)
class TestEditResult:
    """Outcome of a test file authoring or modification operation."""

    success: bool
    file_path: str
    message: str


def validate_custom_test_root(
    workspace_root: Path,
    test_root: str,
    forbidden_paths: set[str] | None = None,
) -> tuple[str, str | None]:
    """Validate that a custom test root is safe and does not target source directories.

    Returns:
        (clean_root, error_message): error_message is None if valid.
    """
    clean_root = test_root.replace("\\", "/").strip().strip("/")
    while clean_root.startswith("./"):
        clean_root = clean_root.removeprefix("./").strip("/")

    if not clean_root or clean_root == ".":
        return "", "Invalid test_root: cannot declare root directory '.' as test root."

    try:
        norm_root = normalize_workspace_rel_path(workspace_root, clean_root)
    except PermissionError as exc:
        return "", f"SecurityError: {exc}"

    if norm_root in _KNOWN_SOURCE_ROOTS:
        return "", (
            f"PermissionDenied: '{norm_root}' is a recognized application source root. "
            "Tester cannot declare production source trees as custom test directories."
        )

    if is_protected_path(norm_root):
        return "", f"PermissionDenied: '{norm_root}' is a protected project directory."

    if forbidden_paths:
        for forbidden in forbidden_paths:
            f_clean = forbidden.replace("\\", "/").strip("/")
            if f_clean == norm_root or f_clean.startswith(f"{norm_root}/"):
                return "", (
                    f"PermissionDenied: Declared test root '{norm_root}' contains application source "
                    f"file '{f_clean}'. Cannot register a directory containing production code."
                )

    return norm_root, None


def write_test_file(
    workspace_root: Path,
    file_path: str,
    old_str: str,
    new_str: str,
    overwrite: bool = False,
    test_root: str = "",
    forbidden_paths: set[str] | list[str] | None = None,
) -> TestEditResult:
    """Create or make one unambiguous surgical replacement in a test file only.

    Guards enforced:
        1. Protected paths guard: Manifests, lockfiles, and CI are strictly off-limits.
        2. Source file isolation: Files targeted or modified during implementation cannot be touched.
        3. Existing file check: Pre-existing files cannot be edited unless they are recognized test files.
        4. Test root validation: Custom test roots must not encompass application source directories.
        5. Path traversal / Symlink guard: Paths must remain strictly within workspace root.
    """
    overwrite = parse_strict_bool(overwrite, field_name="overwrite", default=False)
    try:
        clean = normalize_workspace_rel_path(workspace_root, file_path)
        target = validate_workspace_path(workspace_root, clean)
    except (OSError, PermissionError, ValueError) as exc:
        logger.warning("test_tool.security_error", file_path=file_path, error=str(exc))
        return TestEditResult(False, file_path, f"SecurityError: {exc}")

    # Convert forbidden paths to normalized set
    forbidden_set = {
        normalize_workspace_rel_path(workspace_root, p)
        for p in (forbidden_paths or [])
        if p and p.strip()
    }

    # Guard 1: Manifests / lockfiles / CI files are never editable by Tester
    if is_protected_path(clean):
        logger.warning("test_tool.protected_path_blocked", file_path=clean)
        return TestEditResult(
            False,
            clean,
            f"PermissionDenied: Tester cannot edit protected project file or manifest '{clean}'.",
        )

    # Guard 1b: Reject any .git metadata path
    if any(part.casefold() == ".git" for part in clean.replace("\\", "/").split("/")):
        logger.warning("test_tool.git_path_blocked", file_path=clean)
        return TestEditResult(
            False,
            clean,
            f"SecurityError: Access to '.git' metadata is forbidden ('{clean}').",
        )

    # Guard 2: Source files modified or targeted by implementation are strictly forbidden
    if clean in forbidden_set:
        logger.warning("test_tool.source_file_blocked", file_path=clean)
        return TestEditResult(
            False,
            clean,
            f"PermissionDenied: '{clean}' is an application source file. "
            "Tester is strictly forbidden from modifying application source code.",
        )

    # Validate custom test root if provided
    clean_root = ""
    if test_root.strip():
        clean_root, err = validate_custom_test_root(workspace_root, test_root, forbidden_set)
        if err:
            logger.warning("test_tool.invalid_test_root", test_root=test_root, error=err)
            return TestEditResult(False, clean, err)

    is_under_declared_root = bool(clean_root) and (
        clean == clean_root or clean.startswith(f"{clean_root}/")
    )
    is_test_file = is_test_related_path(clean)

    # Guard 3: If file already exists, it MUST be a test file (cannot edit existing source)
    if target.exists() and not is_test_file and not is_under_declared_root:
        logger.warning("test_tool.existing_non_test_blocked", file_path=clean)
        return TestEditResult(
            False,
            clean,
            f"PermissionDenied: Existing file '{clean}' is not recognized as a test file. "
            "Tester is only permitted to author or edit test-related files.",
        )

    # Guard 4: If creating new file, it must be test-related or reside within a valid test root
    if not is_test_file and not is_under_declared_root:
        logger.warning("test_tool.non_test_creation_blocked", file_path=clean)
        return TestEditResult(
            False,
            clean,
            f"PermissionDenied: '{clean}' is not recognized as a test file. "
            "Tester may only author test files (e.g. tests/, *.test.*, test_*.py) or within a valid test_root.",
        )

    if new_str.lstrip().startswith("[Historical "):
        return TestEditResult(
            False,
            clean,
            "Error: new_str contains a compacted history placeholder ('[Historical ...]'). "
            "Read the actual file with read_file_range and provide real code.",
        )

    # File creation or overwrite path (old_str == "")
    if old_str == "":
        already_exists = target.exists()
        if already_exists and not overwrite:
            return TestEditResult(
                False,
                clean,
                f"Error: File '{clean}' already exists. Pass overwrite=True to replace or specify old_str for surgical edits.",
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_str, encoding="utf-8")
        action = "Overwrote" if already_exists else "Created"
        logger.info("test_tool.file_written", file_path=clean, action=action)
        return TestEditResult(True, clean, f"{action} test file '{clean}'.")

    # Surgical file edit path (old_str != "")
    if not target.is_file():
        return TestEditResult(False, clean, f"Error: File '{clean}' does not exist.")

    overwrite = parse_strict_bool(overwrite, field_name="overwrite", default=False)
    try:
        content = target.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return TestEditResult(False, clean, f"Error reading '{clean}': {exc}")

    # Direct match check
    if old_str in content:
        matches = content.count(old_str)
        if matches != 1:
            return TestEditResult(
                False, clean, f"Error: old_str matches {matches} occurrences in '{clean}'."
            )
        if "\r\n" in content and "\r\n" not in new_str:
            target_new = new_str.replace("\n", "\r\n")
        elif "\r\n" not in content and "\r\n" in new_str:
            target_new = new_str.replace("\r\n", "\n")
        else:
            target_new = new_str
        updated_content = content.replace(old_str, target_new, 1)
    else:
        # Cross-platform newline normalization fallback (handles CRLF vs LF differences)
        norm_content = content.replace("\r\n", "\n")
        norm_old = old_str.replace("\r\n", "\n")
        norm_new = new_str.replace("\r\n", "\n")
        matches = norm_content.count(norm_old)
        if matches != 1:
            return TestEditResult(
                False, clean, f"Error: old_str matches {matches} occurrences in '{clean}'."
            )
        updated_norm = norm_content.replace(norm_old, norm_new, 1)
        # Restore CRLF if file originally used CRLF line endings
        updated_content = updated_norm.replace("\n", "\r\n") if "\r\n" in content else updated_norm

    target.write_bytes(updated_content.encode("utf-8"))
    logger.info("test_tool.file_updated", file_path=clean)
    return TestEditResult(True, clean, f"Updated test file '{clean}'.")


@dataclass(frozen=True)
class CommandResult:
    """Execution telemetry and output for an executed sandbox test command."""

    command: list[str]
    exit_code: int
    output: str
    duration_seconds: float
    execution_error: str | None = None


async def execute_test_command(
    sandbox: SandboxRuntime,
    command: list[str],
    timeout_seconds: float = 120.0,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run an argument-vector command in the isolated sandbox without shell wrapping."""
    clean = [str(part) for part in command if str(part).strip()]
    if not clean:
        logger.warning("test_tool.empty_command")
        return CommandResult(
            [], 1, "PermissionDenied: command must contain at least one argument.", 0.0
        )

    for token in clean:
        if token in _SHELL_OPERATOR_TOKENS or any(op in token for op in ("|", "&&", "2>&1")):
            logger.warning("test_tool.shell_operator_rejected", command=clean, token=token)
            return CommandResult(
                clean,
                1,
                f"PermissionDenied: Shell operator '{token}' is not allowed in argv execution. "
                "Pass a direct command and arguments without pipes, chaining, or redirections.",
                0.0,
            )

    ci_env = {
        "CI": "1",
        "DEBIAN_FRONTEND": "noninteractive",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/oswald-test-pycache",  # noqa: S108
    }
    if env:
        ci_env.update(env)

    try:
        result = await sandbox.exec_command(
            clean,
            timeout_seconds=timeout_seconds,
            env=ci_env,
        )
    except SandboxTimeoutError as exc:
        logger.error("test_tool.command_timeout", command=clean, timeout=timeout_seconds)
        return CommandResult(
            clean, 124, f"Command timed out: {exc}", timeout_seconds, f"Command timed out: {exc}"
        )
    except SandboxError as exc:
        logger.error("test_tool.sandbox_error", command=clean, error=str(exc))
        return CommandResult(
            clean, 1, f"Sandbox execution error: {exc}", 0.0, f"Sandbox execution error: {exc}"
        )

    combined_output = f"{result.stdout}\n{result.stderr}".strip()
    output = combined_output or "Command completed with no output."
    encoded = output.encode("utf-8")
    if len(encoded) > MAX_TOOL_OUTPUT_BYTES:
        marker = "\n[... middle of command output omitted ...]\n"
        budget = MAX_TOOL_OUTPUT_BYTES - len(marker.encode("utf-8"))
        head_bytes = budget // 2
        output = (
            encoded[:head_bytes].decode("utf-8", errors="ignore")
            + marker
            + encoded[-(budget - head_bytes) :].decode("utf-8", errors="ignore")
        )
    logger.info(
        "test_tool.command_executed",
        command=clean,
        exit_code=result.exit_code,
        duration_seconds=result.duration_seconds,
    )
    return CommandResult(clean, result.exit_code, output, result.duration_seconds)


_HTTP_PROBE_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}

_HTTP_PROBE_SCRIPT = """
import json, os, signal, socket, subprocess, sys, time, urllib.error, urllib.request

cfg = json.loads(sys.argv[1])
cmd = cfg["cmd"]
host = cfg["host"]
port = int(cfg["port"])
path = cfg["path"]
method = cfg["method"]
headers = cfg.get("headers") or {}
body = cfg.get("body")
startup_timeout = float(cfg["startup_timeout"])
request_timeout = float(cfg["request_timeout"])

out = {"ok": False, "status_code": None, "response_body": "", "error": "", "server_stdout": "", "server_stderr": ""}
popen_kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
if os.name == "posix":
    popen_kwargs["start_new_session"] = True

proc = subprocess.Popen(cmd, **popen_kwargs)
try:
    deadline = time.monotonic() + startup_timeout
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out["error"] = f"Server process exited prematurely with code {proc.returncode}"
            break
        try:
            with socket.create_connection((host, port), timeout=0.5):
                ready = True
                break
        except OSError:
            time.sleep(0.1)
    if not ready and not out["error"]:
        out["error"] = f"Server did not open {host}:{port} within {startup_timeout:g}s"
    if ready:
        url = f"http://{host}:{port}{path}"
        data = body.encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=request_timeout) as resp:
                out["status_code"] = resp.status
                out["response_body"] = resp.read(4096).decode("utf-8", errors="replace")
                out["ok"] = 200 <= resp.status < 400
        except urllib.error.HTTPError as exc:
            out["status_code"] = exc.code
            out["response_body"] = exc.read(4096).decode("utf-8", errors="replace")
            out["error"] = f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            out["error"] = f"HTTP request failed: {exc}"
finally:
    if proc.poll() is None:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                proc.terminate()
        else:
            proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            proc.wait(timeout=2.0)
    try:
        stdout_b, stderr_b = proc.communicate(timeout=2.0)
    except Exception:
        stdout_b, stderr_b = b"", b""
    out["server_stdout"] = stdout_b.decode("utf-8", errors="replace")[-2048:]
    out["server_stderr"] = stderr_b.decode("utf-8", errors="replace")[-2048:]

print(json.dumps(out))
""".strip()


@dataclass(frozen=True)
class HttpProbeResult:
    """Outcome of a bounded start-wait-request-teardown HTTP server probe."""

    ok: bool
    status_code: int | None
    output: str


async def run_http_probe(
    sandbox: SandboxRuntime,
    server_command: list[str],
    port: int,
    *,
    path: str = "/",
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: str | None = None,
    host: str = "127.0.0.1",
    startup_timeout_seconds: float = 15.0,
    request_timeout_seconds: float = 10.0,
) -> HttpProbeResult:
    """Start a server in the sandbox, wait for port readiness, send one HTTP request, and tear down."""
    clean = [str(part) for part in server_command if str(part).strip()]
    if not clean:
        return HttpProbeResult(False, None, "PermissionDenied: server_command must not be empty.")

    if Path(clean[0]).name in {"sh", "bash", "dash", "zsh", "cmd", "powershell", "pwsh"}:
        return HttpProbeResult(
            False,
            None,
            "PermissionDenied: server_command must be a direct argv list without shell wrappers.",
        )

    for token in clean:
        if token in _SHELL_OPERATOR_TOKENS or any(op in token for op in ("|", "&&", "2>&1")):
            return HttpProbeResult(
                False,
                None,
                f"PermissionDenied: Shell operator '{token}' is not allowed in server_command.",
            )

    if not (1 <= port <= 65535):
        return HttpProbeResult(False, None, f"Error: Invalid port {port}; expected 1..65535.")

    norm_method = (method or "GET").strip().upper()
    if norm_method not in _HTTP_PROBE_METHODS:
        return HttpProbeResult(
            False,
            None,
            f"Error: Unsupported HTTP method '{method}'. Allowed: {sorted(_HTTP_PROBE_METHODS)}.",
        )

    norm_path = path if path.startswith("/") else f"/{path}"
    startup_t = max(1.0, min(60.0, float(startup_timeout_seconds)))
    request_t = max(1.0, min(60.0, float(request_timeout_seconds)))
    total_timeout = startup_t + request_t + 10.0

    cfg = {
        "cmd": clean,
        "host": host or "127.0.0.1",
        "port": port,
        "path": norm_path,
        "method": norm_method,
        "headers": headers or {},
        "body": body,
        "startup_timeout": startup_t,
        "request_timeout": request_t,
    }
    ci_env = {
        "CI": "1",
        "DEBIAN_FRONTEND": "noninteractive",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/oswald-test-pycache",  # noqa: S108
    }

    try:
        res = await sandbox.exec_command(
            ["python3", "-c", _HTTP_PROBE_SCRIPT, json.dumps(cfg)],
            timeout_seconds=total_timeout,
            env=ci_env,
        )
    except SandboxTimeoutError as exc:
        return HttpProbeResult(False, None, f"HTTP probe timed out after {total_timeout:g}s: {exc}")
    except SandboxError as exc:
        return HttpProbeResult(False, None, f"Sandbox execution error during HTTP probe: {exc}")

    raw_out = res.stdout.strip()
    if res.exit_code != 0 and not raw_out:
        err_text = (res.stderr or "Probe driver failed").strip()
        return HttpProbeResult(
            False, None, truncate_output(f"HTTP probe failed (exit {res.exit_code}): {err_text}")
        )

    try:
        data = json.loads(raw_out.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        combined = f"{res.stdout}\n{res.stderr}".strip()
        return HttpProbeResult(
            False, None, truncate_output(f"HTTP probe returned non-JSON output:\n{combined}")
        )

    ok = bool(data.get("ok", False))
    status_code = data.get("status_code")
    lines = [
        f"HTTP Probe: {norm_method} http://{cfg['host']}:{port}{norm_path} -> {'OK' if ok else 'FAILED'}",
    ]
    if status_code is not None:
        lines.append(f"Status: {status_code}")
    if data.get("error"):
        lines.append(f"Error: {data['error']}")
    if data.get("response_body"):
        lines.append(f"Response Body:\n{data['response_body']}")
    if not ok:
        if data.get("server_stderr"):
            lines.append(f"Server Stderr:\n{data['server_stderr']}")
        if data.get("server_stdout"):
            lines.append(f"Server Stdout:\n{data['server_stdout']}")

    return HttpProbeResult(ok, status_code, truncate_output("\n".join(lines)))


@dataclass(frozen=True)
class FileSnapshotInfo:
    """Stored metadata and content for a workspace file."""

    content: bytes | None
    mode: int
    sha256: str
    size: int


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Pre-test workspace contents used to detect and revert unauthorized command mutations."""

    files: dict[str, FileSnapshotInfo]

    @classmethod
    def capture(cls, workspace_root: Path) -> WorkspaceSnapshot:
        """Capture the current state and contents of all files in workspace."""
        root = workspace_root.resolve()
        captured: dict[str, FileSnapshotInfo] = {}

        for current, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name not in _EXCLUDED_DIRS]
            for name in names:
                if is_excluded_test_artifact(name):
                    continue
                path = Path(current) / name
                if path.is_symlink():
                    continue

                try:
                    rel_posix = path.relative_to(root).as_posix()
                    st = path.stat()
                    file_size = st.st_size

                    # Hash file content
                    hasher = hashlib.sha256()
                    if file_size <= _MAX_SNAPSHOT_FILE_BYTES:
                        data = path.read_bytes()
                        hasher.update(data)
                        content_cache: bytes | None = data
                    else:
                        # Stream large files to avoid memory pressure
                        with path.open("rb") as f:
                            while chunk := f.read(65536):
                                hasher.update(chunk)
                        content_cache = None

                    captured[rel_posix] = FileSnapshotInfo(
                        content=content_cache,
                        mode=stat.S_IMODE(st.st_mode),
                        sha256=hasher.hexdigest(),
                        size=file_size,
                    )
                except OSError:
                    continue

        return cls(captured)

    @staticmethod
    def _restore_from_git(root: Path, rel_path: str, base_ref: str = "HEAD") -> bool:
        """Check out original file from Git base ref when in-memory cache was skipped."""
        if checkout_file_from_ref(root, base_ref, rel_path):
            logger.info(
                "test_snapshot.large_file_restored_from_git",
                path=rel_path,
                base_ref=base_ref,
            )
            return True
        logger.error(
            "test_snapshot.git_checkout_failed",
            path=rel_path,
            base_ref=base_ref,
        )
        return False

    def restore_non_test_changes(
        self,
        workspace_root: Path,
        test_roots: set[str] | None = None,
        base_ref: str = "HEAD",
    ) -> list[str]:
        """Restore any non-test file changed or created since capture.

        Returns list of affected relative file paths that required restoration.
        """
        root = workspace_root.resolve()
        current_snapshot = WorkspaceSnapshot.capture(root)
        current = current_snapshot.files
        roots = test_roots or set()

        affected: list[str] = []
        all_paths = sorted(set(self.files) | set(current))

        for path in all_paths:
            # Skip test files and custom test root directories
            if is_test_related_path(path):
                continue
            if any(path == r or path.startswith(f"{r}/") for r in roots):
                continue
            if is_excluded_test_artifact(path):
                continue

            orig_info = self.files.get(path)
            curr_info = current.get(path)

            # Check if file was modified, created, or deleted
            if orig_info is None or curr_info is None or orig_info.sha256 != curr_info.sha256:
                affected.append(path)

        for path in affected:
            target = root / Path(path)
            orig_info = self.files.get(path)

            if orig_info is None:
                # File was newly created by an unauthorized test command -> delete it
                if target.is_file() or target.is_symlink():
                    try:
                        target.unlink()
                        logger.info("test_snapshot.unauthorized_file_removed", path=path)
                    except OSError as exc:
                        logger.error("test_snapshot.unlink_failed", path=path, error=str(exc))
            else:
                # File was modified or deleted -> restore original content and permissions
                if orig_info.content is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(orig_info.content)
                    if hasattr(os, "chmod"):
                        with contextlib.suppress(OSError):
                            target.chmod(orig_info.mode)
                    logger.info("test_snapshot.non_test_file_restored", path=path)
                else:
                    self._restore_from_git(root, path, base_ref=base_ref)

        return affected


TESTER_TOOL_DEFINITIONS: list[ToolDefinition] = [
    *SHARED_READ_TOOL_DEFINITIONS,
    LIST_INSTALLED_PACKAGES_TOOL_DEFINITION,
    ToolDefinition(
        name="run_http_probe",
        description=(
            "Start a temporary local server process in the sandbox, wait for its port to accept connections, "
            "perform one HTTP request, and tear down the process cleanly. Use this instead of running 'npm start' "
            "or background servers via run_test_command."
        ),
        parameters={
            "type": "object",
            "properties": {
                "server_command": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Argv list to start the server (e.g. ['uvicorn', 'app:app', '--port', '8000'])",
                },
                "port": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 65535,
                    "description": "TCP port the server listens on",
                },
                "path": {
                    "type": "string",
                    "description": "HTTP path to request (default '/')",
                    "default": "/",
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
                    "description": "HTTP method (default 'GET')",
                    "default": "GET",
                },
                "headers": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Optional HTTP request headers",
                },
                "body": {
                    "type": "string",
                    "description": "Optional HTTP request body",
                },
                "startup_timeout_seconds": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 60,
                    "default": 15.0,
                    "description": "Seconds to wait for server port readiness",
                },
                "request_timeout_seconds": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 60,
                    "default": 10.0,
                    "description": "Seconds to wait for HTTP response",
                },
            },
            "required": ["server_command", "port"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="write_test_file",
        description=(
            "Create a new test file or surgically edit an existing test file. "
            "Tester may only edit test files, never application source files. "
            "To create a new file, pass old_str=''. To edit, provide unique old_str to replace with new_str."
        ),
        parameters={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative path to the test file (e.g. 'tests/test_feature.py')",
                },
                "old_str": {
                    "type": "string",
                    "description": "Exact text to replace. Pass '' when creating a new file.",
                    "default": "",
                },
                "new_str": {
                    "type": "string",
                    "description": "New content to insert or replace with.",
                },
                "test_root": {
                    "type": "string",
                    "description": "Optional custom test directory (e.g. 'qa', 'e2e') if non-standard.",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Whether to overwrite the entire file if it already exists (when old_str='').",
                    "default": False,
                },
            },
            "required": ["file_path", "old_str", "new_str"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="run_diagnostic_command",
        description="Inspect runtime versions or installed tools. Diagnostic results never count as test results. Git inspection uses the supplied diff, not sandbox commands.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Argv list of command and arguments (e.g. ['python', '--version'])",
                },
                "timeout_seconds": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 600,
                    "default": 30,
                    "description": "Maximum seconds before execution aborts",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="run_test_command",
        description="Execute a test runner command as argument vector argv in the isolated sandbox.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Argv list of command and arguments (e.g. ['pytest', 'tests/test_app.py'])",
                },
                "timeout_seconds": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 600,
                    "default": 120.0,
                    "description": "Maximum seconds before execution aborts",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
]


def hash_workspace_state(
    workspace_root: Path,
    snapshot: WorkspaceSnapshot | None = None,
) -> str:
    """Return a deterministic SHA-256 digest of workspace files, modes, and symlinks."""
    root = workspace_root.resolve()
    snap = snapshot if snapshot is not None else WorkspaceSnapshot.capture(root)
    entries: list[tuple[str, ...]] = [
        ("file", rel_path, info.sha256, f"{info.mode:o}") for rel_path, info in snap.files.items()
    ]
    for current, dirs, names in os.walk(root):
        kept_dirs: list[str] = []
        for d in dirs:
            if d in _EXCLUDED_DIRS:
                continue
            d_path = Path(current) / d
            if d_path.is_symlink():
                with contextlib.suppress(OSError):
                    rel_posix = d_path.relative_to(root).as_posix()
                    entries.append(("symlink", rel_posix, os.readlink(d_path)))
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for name in names:
            if is_excluded_test_artifact(name):
                continue
            path = Path(current) / name
            if path.is_symlink():
                with contextlib.suppress(OSError):
                    rel_posix = path.relative_to(root).as_posix()
                    entries.append(("symlink", rel_posix, os.readlink(path)))

    entries.sort()
    return hashlib.sha256(json.dumps(entries).encode("utf-8")).hexdigest()
