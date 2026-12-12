"""Tester Agent that authors tests and validates changes in an isolated sandbox."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict, Field

from oswald.core.agents.budget import check_dispatch_budget, record_budget_usage
from oswald.core.agents.coder import (
    BudgetGuard,
    EventSink,
    NoOpBudgetGuard,
    NoOpEventSink,
    RunEvent,
)
from oswald.core.agents.compaction import compact_tool_history
from oswald.core.agents.telemetry import agent_scope, complete, tool_call
from oswald.core.agents.tool_runner import (
    SHARED_READ_TOOL_NAMES,
    execute_shared_read_tool,
    run_tool_calls_with_read_concurrency,
)
from oswald.core.artifacts.models import (
    CodeChanges,
    CommandEvidence,
    CriterionCheckEvidence,
    CriterionOutcomeStatus,
    PlanSpec,
    ResolvedEnvironment,
    TestAmendmentApproval,
    TestAmendmentEvidence,
    TestProvenance,
    TestResults,
)
from oswald.core.codeindex.indexer import CodeIndexer
from oswald.core.llm.exceptions import LLMError
from oswald.core.llm.protocol import LLMClient
from oswald.core.llm.types import LLMRequest, Message, Role, StopReason, ToolCall
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.tools.coder.read import normalize_workspace_rel_path, validate_workspace_path
from oswald.core.tools.test_paths import TestPath, classify_test_path
from oswald.core.tools.tester import (
    TESTER_TOOL_DEFINITIONS,
    CommandResult,
    WorkspaceSnapshot,
    execute_test_command,
    hash_workspace_state,
    is_test_related_path,
    list_installed_packages,
    run_http_probe,
    write_test_file,
)
from oswald.core.vcs.worktree import run_git

logger = structlog.get_logger(component="agent.tester")
_PROMPT_PATH = Path(__file__).parent / "prompts" / "tester_system.md"
_JSON_BLOCK_REGEX = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_ANSI_ESCAPE_REGEX = re.compile(
    r"\x1b(?:"
    r"\][^\x07\x1b]*?(?:\x07|\x1b\\)"
    r"|\[[0-?]*[ -/]*[@-~]"
    r"|[P^_][^\x07\x1b]*?(?:\x07|\x1b\\)"
    r"|[0-9A-Za-z#%()<>=]"
    r")"
)


class TesterInput(BaseModel):
    """Immutable upstream artifacts and optional compact workspace context for testing."""

    __test__ = False

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    attempt: int = Field(default=1, ge=1)
    spec: PlanSpec
    changes: CodeChanges
    skeleton: str = ""
    baseline_context: str = ""
    base_commit: str = ""
    environment: ResolvedEnvironment | None = None
    corrections: list[str] = Field(default_factory=list)
    previous_amendments: list[TestAmendmentEvidence] = Field(default_factory=list)


@dataclass(frozen=True)
class ExecutionLedgerEntry:
    """Immutable record of a test command execution within the workspace."""

    command: list[str]
    command_str: str
    result: CommandResult
    workspace_hash: str
    environment: ResolvedEnvironment
    base_commit: str = ""
    tests_run: int = 0
    tests_failed: int = 0


def _command_key(command: object) -> str:
    """Ignore display flags only for recognized Python test commands, never selectors."""
    if isinstance(command, list) and command and all(isinstance(arg, str) for arg in command):
        args = list(command)
        exe = Path(args[0]).name
        if re.fullmatch(r"(python|pypy)(\d+(\.\d+)?)?", exe) and "-m" in args:
            pos = args.index("-m")
            if args[pos + 1 : pos + 2] in (["unittest"], ["pytest"]) and all(
                x == "-B" for x in args[1:pos]
            ):
                exe = args[pos + 1]
        if exe in {"pytest", "unittest"} and "--" not in args:
            command = [arg for arg in args if arg not in {"-v", "--verbose", "-q", "--quiet"}]
    return json.dumps(command)


def _unique_tests(results: list[CommandResult], expected: int) -> int | None:
    """Report a distinct count only if every executed case has an observable identity."""
    names = []
    for result in results:
        text = _ANSI_ESCAPE_REGEX.sub("", result.output)
        names.extend(
            re.findall(
                r"^(\S+ \([^\n]+\)) \.\.\. (?:ok|FAIL|ERROR|skipped|expected failure|unexpected success)",
                text,
                re.M,
            )
        )
        names.extend(
            re.findall(r"^(.+?::.+?) (?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b", text, re.M)
        )
    return len(set(names)) if expected and len(names) == expected else None


_TEST_RUNNER_EXECUTABLES = {
    "python",
    "python3",
    "pypy",
    "pypy3",
    "pytest",
    "pytest.exe",
    "uv",
    "poetry",
    "pipenv",
    "npm",
    "npm.cmd",
    "npx",
    "yarn",
    "pnpm",
    "bun",
    "node",
    "go",
    "cargo",
    "mvn",
    "gradle",
    "dotnet",
}
_TEST_RUNNER_MODULES = {"pytest", "unittest", "nose", "nose2", "doctest"}


_FILTER_VALUE_FLAGS = {
    "-k",
    "-t",
    "-p",
    "--pattern",
    "-g",
    "--grep",
    "--testNamePattern",
    "--test-name-pattern",
    "--testPathPattern",
    "-run",
    "-skip",
    "--skip",
    "--ignore",
    "--ignore-glob",
    "--deselect",
    "--test",
    "--filter",
}
_FILTER_BOOLEAN_FLAGS = {"--exact"}
_FILTER_PREFIXES = (
    "-k",
    "-t=",
    "-p=",
    "--pattern=",
    "--grep=",
    "--testNamePattern=",
    "--test-name-pattern=",
    "--testPathPattern=",
    "-run=",
    "--ignore=",
    "--ignore-glob=",
    "--deselect=",
    "--filter=",
)


def _extract_command_targets(
    command: list[str],
    workspace_files: dict[str, Any],
) -> tuple[set[str], set[str], bool]:
    """Return (targeted_files, targeted_dirs, is_filtered) for a test command."""
    targeted_files: set[str] = set()
    targeted_dirs: set[str] = set()
    is_filtered = False
    if not command:
        return targeted_files, targeted_dirs, is_filtered

    idx = 1
    exe_name = Path(command[0]).name.lower().removesuffix(".exe")
    runner_seen = exe_name not in {"python", "python3", "pypy", "pypy3", "uv", "poetry", "pipenv"}
    if exe_name in {"uv", "poetry", "pipenv"} and idx < len(command) and command[idx] == "run":
        idx += 2  # skip "run <runner>"
        runner_seen = True

    skip_next = False
    while idx < len(command):
        arg = command[idx]
        idx += 1
        if skip_next:
            skip_next = False
            continue
        if arg == "-m" and idx < len(command):
            if not runner_seen:
                mod = command[idx]
                idx += 1
                runner_seen = True
                if mod in _TEST_RUNNER_MODULES:
                    if mod == "unittest" and idx < len(command) and command[idx] == "discover":
                        idx += 1
                    continue
                # e.g. python -m tests.test_a
                mod_path = mod.replace(".", "/") + ".py"
                if mod_path in workspace_files:
                    targeted_files.add(mod_path)
                continue
            # Marker filter after runner, e.g. pytest -m slow
            is_filtered = True
            skip_next = True
            continue
        if arg in {"-s", "--start-directory"} and idx < len(command):
            dir_arg = command[idx].replace("\\", "/").removeprefix("./").strip("/")
            idx += 1
            if dir_arg and dir_arg != ".":
                targeted_dirs.add(dir_arg)
            continue
        if arg in _FILTER_VALUE_FLAGS:
            is_filtered = True
            skip_next = True
            continue
        if arg in _FILTER_BOOLEAN_FLAGS or (
            arg.startswith("-") and arg.startswith(_FILTER_PREFIXES)
        ):
            is_filtered = True
            continue
        if arg in {"-c", "-o", "--rootdir"}:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if exe_name in {"npm", "npm.cmd", "yarn", "pnpm", "bun", "cargo", "go"} and arg in {
            "test",
            "run",
            "discover",
        }:
            continue
        if arg in {".", "./", "./..."}:
            continue

        clean = arg.split("::", 1)[0].replace("\\", "/").removeprefix("./").strip("/")
        if not clean:
            continue
        if "::" in arg:
            # Node-id filter within a file, e.g. tests/test_a.py::test_one
            is_filtered = True
        if clean in workspace_files:
            targeted_files.add(clean)
        elif any(p.startswith(f"{clean}/") for p in workspace_files):
            targeted_dirs.add(clean)
        elif is_test_related_path(clean):
            targeted_files.add(clean)
        elif "." in clean and "/" not in clean:
            mod_path = clean.replace(".", "/") + ".py"
            if mod_path in workspace_files:
                targeted_files.add(mod_path)
        elif exe_name in {"cargo", "go"}:
            # Positional test name filter in cargo test / go test
            is_filtered = True

    return targeted_files, targeted_dirs, is_filtered


def _command_covers_test_file(
    command: list[str],
    test_file: str,
    workspace_files: dict[str, Any],
) -> bool:
    """Return True if the command covers the given workspace-relative test file."""
    norm = test_file.replace("\\", "/").removeprefix("./").strip("/")
    targeted_files, targeted_dirs, is_filtered = _extract_command_targets(command, workspace_files)
    if norm in targeted_files:
        return True
    if is_filtered:
        return False
    if not targeted_files and not targeted_dirs:
        return True
    return any(norm == d or norm.startswith(f"{d}/") for d in targeted_dirs)


class TesterAgent:
    """Coordinates stack discovery, test authoring, execution, and result reporting."""

    __test__ = False

    def __init__(
        self,
        llm: LLMClient,
        sandbox: SandboxRuntime,
        workspace_root: Path,
        budget_guard: BudgetGuard | None = None,
        event_sink: EventSink | None = None,
        indexer: CodeIndexer | None = None,
        model: str = "gemini/gemini-2.0-flash",
        max_turns: int = 35,
        max_schema_retries: int = 2,
        prompt_path: Path | None = None,
        context_window: int | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        from oswald.core.llm.adapters.providers import resolve_provider_profile

        self.llm = llm
        self.sandbox = sandbox
        self.workspace_root = Path(workspace_root).resolve()
        self.budget_guard = budget_guard or NoOpBudgetGuard()
        self.event_sink = event_sink if event_sink is not None else NoOpEventSink()
        self.indexer = indexer
        self.model = model
        self.max_turns = max_turns
        profile = resolve_provider_profile(self.model)
        self.context_window = (
            context_window if context_window is not None else profile.context_window
        )
        self.max_output_tokens = (
            max_output_tokens if max_output_tokens is not None else profile.default_max_tokens
        )
        self.max_schema_retries = max_schema_retries
        self.prompt_path = prompt_path or _PROMPT_PATH

    def _load_system_prompt(self) -> str:
        if self.prompt_path.is_file():
            return self.prompt_path.read_text(encoding="utf-8")
        return (
            "You are the Tester Agent in OSWALD. Inspect workspace conventions, author tests "
            "for acceptance criteria, and execute test commands in the sandbox."
        )

    def _build_initial_messages(self, data: TesterInput) -> list[Message]:
        prompt = self._load_system_prompt()
        parts = [
            f"# Test Request: Task {data.task_id} (Attempt {data.attempt})",
            f"## Specification Summary\n{data.spec.summary}",
        ]

        if not data.spec.acceptance_criteria:
            parts.append(f"## Specification Content (spec.md)\n{data.spec.content}")

        if data.spec.acceptance_criteria:
            parts.append(
                "## Acceptance Criteria\n"
                + "\n".join(f"- {item}" for item in data.spec.acceptance_criteria)
            )

        diff_text = data.changes.diff
        max_diff_chars = 12000
        if len(diff_text) > max_diff_chars:
            diff_text = (
                diff_text[:max_diff_chars]
                + f"\n... [diff truncated at {max_diff_chars} of {len(data.changes.diff)} chars; "
                "use read_file_range/get_file_summary to inspect full files]"
            )

        parts.extend(
            [
                "## Modified Files (Strict Source Isolation)\n"
                + "\n".join(f"- `{item}`" for item in data.changes.modified_files),
                f"## Unified Diff\n```diff\n{diff_text}\n```",
            ]
        )

        if data.corrections:
            parts.append(
                "## Required corrections from prior review\n" + "\n".join(data.corrections)
            )
        if (
            data.changes.test_attention
            and data.changes.test_attention != data.spec.acceptance_criteria
        ):
            parts.append(
                "## Required Test Attention\n"
                + "\n".join(f"- {item}" for item in data.changes.test_attention)
            )
        if data.skeleton.strip():
            parts.append(f"## Workspace Skeleton\n```\n{data.skeleton}\n```")
        if data.baseline_context.strip():
            parts.append(f"## Baseline Context\n{data.baseline_context}")
        if data.environment and data.environment.python_runner:
            runner = " ".join(
                [
                    data.environment.interpreter,
                    "-m",
                    data.environment.python_runner,
                    *data.environment.discovery,
                ]
            )
            parts.append(
                f"Python {data.environment.python_version} verified. Skip version probes. Use the resolved Python test runner: `{runner}`."
            )

        return [
            Message(role=Role.SYSTEM, content=prompt),
            Message(role=Role.USER, content="\n\n".join(parts)),
        ]

    async def _execute_tool(
        self,
        call: ToolCall,
        forbidden_paths: set[str],
        *,
        environment: ResolvedEnvironment | None = None,
        baseline_paths: frozenset[str] | None = None,
        test_roots: frozenset[str] = frozenset(),
        approvals: dict[str, TestAmendmentApproval] | None = None,
        authorized_writes: dict[str, str | None] | None = None,
    ) -> tuple[str, bool, CommandResult | None]:
        args = call.arguments
        name = call.name
        try:
            if name in SHARED_READ_TOOL_NAMES:
                output, ok = execute_shared_read_tool(self.workspace_root, call, self.indexer)
                return output, ok, None

            elif name == "list_installed_packages":
                ecosystem = str(args.get("ecosystem") or "all")
                output = await list_installed_packages(
                    self.workspace_root, sandbox=self.sandbox, ecosystem=ecosystem
                )
                return output, not output.startswith("Error:"), None

            elif name == "run_http_probe":
                raw_cmd = args.get("server_command")
                server_cmd = [str(c) for c in raw_cmd] if isinstance(raw_cmd, list) else []
                port = int(args.get("port") or 0)
                path = str(args.get("path") or "/")
                method = str(args.get("method") or "GET")
                raw_headers = args.get("headers")
                headers = (
                    {str(k): str(v) for k, v in raw_headers.items()}
                    if isinstance(raw_headers, dict)
                    else None
                )
                raw_body = args.get("body")
                body = str(raw_body) if raw_body is not None else None
                startup_t = float(args.get("startup_timeout_seconds") or 15.0)
                request_t = float(args.get("request_timeout_seconds") or 10.0)
                probe = await run_http_probe(
                    self.sandbox,
                    server_cmd,
                    port,
                    path=path,
                    method=method,
                    headers=headers,
                    body=body,
                    startup_timeout_seconds=startup_t,
                    request_timeout_seconds=request_t,
                )
                return probe.output, probe.ok, None

            elif name == "write_test_file":
                test_root = str(args.get("test_root") or "")
                overwrite = bool(args.get("overwrite", False))
                delete = args.get("delete") is True
                path = normalize_workspace_rel_path(
                    self.workspace_root, str(args.get("file_path") or "")
                )
                edit_result = write_test_file(
                    self.workspace_root,
                    str(args.get("file_path") or ""),
                    str(args.get("old_str") or ""),
                    str(args.get("new_str") or ""),
                    overwrite=overwrite,
                    test_root=test_root,
                    forbidden_paths=forbidden_paths,
                    baseline_paths=baseline_paths,
                    test_roots=test_roots,
                    approval=(approvals or {}).get(path),
                    delete=delete,
                )
                if edit_result.success and authorized_writes is not None:
                    authorized_writes[path] = (
                        None
                        if delete
                        else hashlib.sha256((self.workspace_root / path).read_bytes()).hexdigest()
                    )
                if edit_result.success and self.indexer is not None:
                    # Keep code index synchronized with newly authored tests
                    await asyncio.to_thread(self.indexer.index_file, edit_result.file_path)

                msg = edit_result.message
                if edit_result.success and test_root:
                    msg = f"{msg}\nDeclared test root: {test_root}"
                return msg, edit_result.success, None

            elif name in {"run_test_command", "run_diagnostic_command"}:
                raw_command = args.get("command")
                command = [str(c) for c in raw_command] if isinstance(raw_command, list) else []
                if any(re.fullmatch(r"\|\|?|&&?|;|\d*[<>].*", token) for token in command) or (
                    command
                    and Path(command[0]).name
                    in {"sh", "bash", "dash", "zsh", "cmd", "powershell", "pwsh"}
                ):
                    return (
                        "PermissionDenied: commands are argument lists, not shell scripts. "
                        "Remove pipes, redirections such as 2>&1, and shell wrappers. "
                        "stdout and stderr are already captured. Run the test runner directly.",
                        False,
                        None,
                    )
                executable = Path(command[0]).name if command else ""
                python_inline = bool(
                    command and executable.startswith(("python", "pypy")) and "-c" in command
                )
                inline_code = " ".join(command[command.index("-c") + 1 :]) if python_inline else ""
                pip_command = bool(re.fullmatch(r"pip(?:\d+(?:\.\d+)?)?", executable)) or (
                    executable.startswith(("python", "pypy"))
                    and "-m" in command
                    and "pip" in command
                )
                inline_pip_command = python_inline and (
                    (
                        re.search(r"\bpip(?:\d+(?:\.\d+)?)?\b", inline_code)
                        and re.search(r"\b(install|uninstall)\b", inline_code)
                    )
                    or "ensurepip" in inline_code
                )
                if (
                    pip_command and any(action in command for action in {"install", "uninstall"})
                ) or inline_pip_command:
                    return (
                        "PermissionDenied: do not install packages in the offline sandbox. "
                        "Build required dependencies into an image on the host, then resume with "
                        "continue --image <prepared-image>. Report missing dependencies as a blocker.",
                        False,
                        None,
                    )
                if python_inline and re.search(
                    r"\b(subprocess|os\.system|os\.popen)\b", inline_code
                ):
                    return (
                        "PermissionDenied: do not wrap commands in python -c subprocess calls. "
                        "Pass the direct command argument list to run_diagnostic_command or "
                        "run_test_command.",
                        False,
                        None,
                    )
                if (
                    len(command) > 1
                    and Path(command[0]).name in {"npm", "npm.cmd"}
                    and command[1] in {"install", "i", "add", "update", "uninstall", "remove"}
                ):
                    return (
                        "Tester cannot run npm commands that modify package manifests or lockfiles. "
                        "For an authorized cached install, use npm ci --offline --ignore-scripts "
                        "--no-audit --no-fund via run_diagnostic_command.",
                        False,
                        None,
                    )
                if command and Path(command[0]).name == "git":
                    return (
                        "Git inspection belongs to the host VCS layer. Use the supplied unified diff "
                        "and modified_files; Git metadata is not available inside the sandbox.",
                        False,
                        None,
                    )
                if (
                    name == "run_test_command"
                    and environment
                    and environment.python_runner
                    and not python_inline
                ):
                    runner = environment.python_runner
                    if executable in {runner, f"{runner}.exe"}:
                        test_args = command[1:]
                    elif (
                        re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)?)?", executable)
                        and "-m" in command
                        and command[command.index("-m") + 1 : command.index("-m") + 2] == [runner]
                    ):
                        test_args = command[command.index("-m") + 2 :]
                    else:
                        return f"PermissionDenied: use the resolved {runner} runner.", False, None
                    if runner == "unittest":
                        if all(arg.startswith("-") for arg in test_args):
                            test_args = [*environment.discovery, *test_args]
                        elif test_args[0] == "discover":
                            options = test_args[1:]
                            value_flags = {"-p", "--pattern", "-t", "--top-level-directory", "-k"}
                            if not any(
                                arg.startswith(("-s", "--start-directory"))
                                or (
                                    not arg.startswith("-")
                                    and (i == 0 or options[i - 1] not in value_flags)
                                )
                                for i, arg in enumerate(options)
                            ):
                                test_args = [*environment.discovery, *options]
                    command = [environment.interpreter, "-B", "-m", runner, *test_args]
                timeout = float(args.get("timeout_seconds") or 120.0)
                command_result = await execute_test_command(self.sandbox, command, timeout)

                npm_diagnostic = bool(
                    len(command) > 1
                    and Path(command[0]).name in {"npm", "npm.cmd"}
                    and (command[1] in {"ci", "start"} or command[1:3] == ["run", "build"])
                )
                if name == "run_diagnostic_command":
                    return (
                        f"Exit {command_result.exit_code}\n{command_result.output}",
                        not command_result.execution_error,
                        None,
                    )
                if python_inline or npm_diagnostic:
                    return (
                        f"Exit {command_result.exit_code}\n{command_result.output}",
                        command_result.exit_code == 0 and not command_result.execution_error,
                        None,
                    )
                if (
                    command_result.exit_code == 127
                    or "No module named pytest" in command_result.output
                ):
                    return (
                        command_result.output + "\nRequested tool is unavailable. For a standalone "
                        "Python unittest suite, use ['python', '-B', '-m', 'unittest', 'discover', '-v']. "
                        "Do not replace an existing framework's tests with unittest discovery.",
                        False,
                        None,
                    )

                if (
                    re.search(r"\bRan\s+0\s+tests?\b", command_result.output)
                    or "ImportError: Start directory is not importable:" in command_result.output
                ):
                    return (
                        command_result.output + "\nNo tests ran: correct unittest discovery. "
                        "For tests/test_app.py use ['python', '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'] "
                        "without '-t'. For a standalone app.py, prefer a single root test_app.py.",
                        False,
                        None,
                    )

                if (
                    command_result.exit_code == 2
                    and "ERROR collecting" in command_result.output
                    and "ModuleNotFoundError: No module named" in command_result.output
                    and Path(command[0]).name in {"pytest", "pytest.exe"}
                ):
                    return (
                        command_result.output
                        + "\nPytest collection could not import workspace modules without '-m': "
                        "use ['python', '-B', '-m', 'pytest', ...].",
                        False,
                        None,
                    )

                # Tool invocation succeeded if the command executed in the sandbox without runtime crash/timeout
                is_tool_success = not (
                    command_result.exit_code == 124
                    or "Sandbox execution error" in command_result.output
                    or "PermissionDenied" in command_result.output
                )
                return (
                    f"Exit {command_result.exit_code} ({command_result.duration_seconds:.2f}s)\n"
                    f"{command_result.output}",
                    is_tool_success,
                    command_result,
                )

            else:
                return f"Error: Unknown tool '{name}'", False, None

        except Exception as exc:
            logger.error("tester.tool_exception", tool=name, error=str(exc))
            return f"ToolExecutionError in '{name}': {exc}", False, None

    @staticmethod
    def _parse_completion_draft(text: str) -> dict[str, Any] | None:
        """Extract and parse completion JSON draft from model output with fallback tolerance."""
        clean = text.strip()
        candidates: list[str] = []

        # 1. Blocks within markdown json tags
        for match in _JSON_BLOCK_REGEX.finditer(clean):
            candidates.append(match.group(1))

        # 2. Outer brace slice fallback
        first_brace = clean.find("{")
        last_brace = clean.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(clean[first_brace : last_brace + 1])

        # 3. Raw text candidate
        candidates.append(clean)

        for candidate in candidates:
            try:
                value = json.loads(candidate, strict=False)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(value, dict) and "content" in value:
                status = str(value.get("status", "")).upper()
                if status in ("COMPLETED", "ESCALATED"):
                    value["status"] = status
                    return value
                # If status is omitted or unconventional, default based on explicit presence of content
                if "status" in value:
                    return value
        return None

    @staticmethod
    def _extract_metrics(commands: list[CommandResult]) -> tuple[int, int]:
        """Extract quantitative test metrics (tests_run, tests_failed) from latest test executions."""
        tests_run = 0
        tests_failed = 0

        for result in commands:
            text = _ANSI_ESCAPE_REGEX.sub("", result.output)
            # Vitest prints file counts before test counts. Prefer the test summary.
            test_summary = re.search(r"^\s*Tests:?\s+([^\n]+)", text, re.MULTILINE)
            if test_summary:
                text = test_summary.group(1)

            # Standard-library unittest: counts are on a separate line from failures.
            unittest_match = re.search(r"\bRan\s+(\d+)\s+tests?\b", text)
            if unittest_match:
                tests_run += int(unittest_match.group(1))
                summary = re.search(r"FAILED \(([^)]+)\)", text)
                if summary:
                    tests_failed += sum(
                        int(n) for n in re.findall(r"(?:failures|errors)=(\d+)", summary.group(1))
                    )
                continue

            # 1. Pytest format (e.g. "= 2 passed, 1 failed in 0.12s =" or "= 1 failed in 0.05s =")
            passed_match = re.search(r"\b(\d+)\s+passed\b", text)
            failed_match = re.search(r"\b(\d+)\s+failed\b", text)
            error_match = re.search(r"\b(\d+)\s+errors?\b", text)

            if passed_match or failed_match or error_match:
                p = int(passed_match.group(1)) if passed_match else 0
                f = int(failed_match.group(1)) if failed_match else 0
                e = int(error_match.group(1)) if error_match else 0
                tests_run += p + f + e
                tests_failed += f + e
                continue

            # 2. Rust Cargo format (e.g. "test result: ok. 4 passed; 0 failed")
            cargo_match = re.search(
                r"test result: (?:ok|FAILED)\.\s+(\d+)\s+passed;\s+(\d+)\s+failed", text
            )
            if cargo_match:
                p = int(cargo_match.group(1))
                f = int(cargo_match.group(2))
                tests_run += p + f
                tests_failed += f
                continue

            # 3. Jest / Vitest format (e.g. "Tests: 1 failed, 2 passed, 3 total")
            jest_match = re.search(
                r"Tests:\s+(?:(\d+)\s+failed,\s*)?(\d+)\s+passed,\s*(\d+)\s+total", text
            )
            if jest_match:
                f = int(jest_match.group(1) or 0)
                tot = int(jest_match.group(3))
                tests_run += tot
                tests_failed += f
                continue

            # 4. Fallback based on exit code if tests ran but output was non-standard
            if result.exit_code != 0 and tests_run == 0:
                tests_failed += 1
                tests_run += 1

        return tests_run, tests_failed

    async def run(self, data: TesterInput) -> TestResults:
        """Run with bounded progress logging and exception-safe timer cleanup."""
        async with agent_scope("tester", data.task_id, data.attempt) as progress:
            result = await self._run(data)
            progress.result(result)
            return result

    def _resolve_environment(self, data: TesterInput) -> ResolvedEnvironment:
        """Resolve execution environment metadata from explicit input or sandbox config."""
        if data.environment is not None:
            return data.environment
        cfg = self.sandbox.config
        setup_hash = hashlib.sha256(
            json.dumps(sorted(cfg.host_cache_mounts.items())).encode("utf-8")
        ).hexdigest()
        return ResolvedEnvironment(
            image=cfg.image,
            image_digest=str(getattr(self.sandbox, "image_digest", "") or ""),
            network_disabled=cfg.network_disabled,
            setup_hash=setup_hash,
        )

    async def _run(self, data: TesterInput) -> TestResults:
        """Run the Tester turn loop and return mechanically grounded test results."""

        await self.event_sink.emit(
            RunEvent(
                task_id=data.task_id,
                agent="tester",
                event_type="tester.started",
                attempt=data.attempt,
                payload={
                    "spec_target_files": data.spec.target_files,
                    "modified_files": data.changes.modified_files,
                },
            )
        )

        # Establish immutable source boundary; test files are excluded so pre-existing
        # or multi-attempt tests remain editable by the Tester agent.
        raw_forbidden = set(data.spec.target_files) | set(data.changes.modified_files)
        test_roots = frozenset(data.spec.test_roots)
        forbidden_paths = {p for p in raw_forbidden if not is_test_related_path(p, test_roots)}

        approvals = {item.path: item for item in data.spec.test_amendments}
        # Rebuild original evidence on the new source candidate. Only roll back
        # amendments whose complete post-edit state is recorded in the prior report.
        if data.base_commit and (self.workspace_root / ".git").exists():
            for evidence in data.previous_amendments:
                approval = approvals.get(evidence.approval.path)
                if approval is None or approval != evidence.approval:
                    continue
                target = validate_workspace_path(self.workspace_root, approval.path)
                digest = (
                    hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
                )
                if digest != evidence.amended_sha256:
                    continue
                if approval.operation == "add":
                    target.unlink(missing_ok=True)
                else:
                    await run_git(
                        self.workspace_root,
                        [
                            "--literal-pathspecs",
                            "restore",
                            "--worktree",
                            "--source",
                            data.base_commit,
                            "--",
                            approval.path,
                        ],
                    )

        # Capture pre-test workspace contents to detect command side-effects
        snapshot = WorkspaceSnapshot.capture(self.workspace_root)
        baseline_paths = frozenset(snapshot.files)
        changed_baseline_paths: set[str] = set()
        if data.base_commit and (self.workspace_root / ".git").exists():
            _, paths, _ = await run_git(
                self.workspace_root,
                ["ls-tree", "-r", "--name-only", "-z", data.base_commit],
            )
            baseline_paths = frozenset(paths.split("\0"))
            _, changed_paths, _ = await run_git(
                self.workspace_root,
                ["diff", "--no-renames", "--name-only", "-z", data.base_commit, "--"],
            )
            changed_baseline_paths = {
                path
                for path in changed_paths.split("\0")
                if path in baseline_paths and is_test_related_path(path, test_roots)
            }
        authorized_writes: dict[str, str | None] = {}
        changed_baseline_paths |= {
            path
            for path in snapshot.files
            if path not in baseline_paths
            and classify_test_path(path, test_roots) == TestPath.CONFIG
        }
        baseline_drift = changed_baseline_paths - approvals.keys()
        original_hash = (
            hash_workspace_state(self.workspace_root, snapshot)
            if not changed_baseline_paths
            else None
        )
        resolved_env = self._resolve_environment(data)
        messages = self._build_initial_messages(data)
        if test_roots or approvals:
            messages.append(
                Message(
                    role=Role.USER,
                    content="Approved test roots and amendments\n"
                    + json.dumps(
                        {
                            "test_roots": sorted(test_roots),
                            "test_amendments": [item.model_dump() for item in approvals.values()],
                        },
                        indent=2,
                    ),
                )
            )

        commands: list[CommandResult] = []
        diagnostics: list[str] = []
        execution_ledger: list[ExecutionLedgerEntry] = []
        flaky_commands: set[str] = set()
        final_draft: dict[str, Any] | None = None
        schema_retries = 0
        tool_failures: dict[str, int] = {}
        per_tool_failures: dict[str, int] = {}
        install_denial_count = 0
        verified_workspaces: dict[str, str] = {}
        report_requested = False
        tool_call_history: dict[str, tuple[int, str, str]] = {}

        effective_max_turns = self.max_turns
        hard_turn_cap = self.max_turns + 15 if self.max_turns >= 10 else self.max_turns
        successful_test_writes = 0
        consecutive_read_only_turns = 0
        turn = 0
        while turn < effective_max_turns:
            turn += 1
            check_dispatch_budget(self.budget_guard, data.task_id)
            report_only = turn == effective_max_turns or report_requested
            messages = compact_tool_history(
                messages,
                tool_call_history,
                turn,
                retention_turns=5,
                context_window=self.context_window,
                tools=[] if report_only else TESTER_TOOL_DEFINITIONS,
                max_output_tokens=self.max_output_tokens,
            )
            if report_only:
                messages.append(
                    Message(
                        role=Role.USER,
                        content=(
                            "This turn is reserved for reporting. No tools are available. "
                            "Return completion JSON now using the test evidence already collected. "
                            "Report failed tests honestly; use ESCALATED if testing is blocked or "
                            "no valid test suite has run."
                        ),
                    )
                )

            try:
                response = await complete(
                    self.llm,
                    LLMRequest(
                        model=self.model,
                        messages=messages,
                        tools=[] if report_only else TESTER_TOOL_DEFINITIONS,
                        temperature=0.0,
                    ),
                    turn=turn,
                )
            except LLMError as exc:
                logger.error("tester.llm_error", task_id=data.task_id, turn=turn, error=str(exc))
                final_draft = {
                    "status": "ESCALATED",
                    "content": f"# Test Report\n\nExecution halted due to LLM failure: {exc}",
                }
                break

            record_budget_usage(self.budget_guard, data.task_id, response, model=self.model)

            await self.event_sink.emit(
                RunEvent(
                    task_id=data.task_id,
                    agent="tester",
                    event_type="tester.llm_completion",
                    attempt=data.attempt,
                    payload={
                        "turn": turn,
                        "tool_calls": len(response.tool_calls),
                        "tokens": response.usage.model_dump(),
                    },
                )
            )

            if response.tool_calls:
                if report_only:
                    final_draft = {
                        "status": "ESCALATED",
                        "content": "# Test Report\n\nTester requested tools during its final "
                        "reporting turn instead of returning completion JSON.",
                    }
                    break
                messages.append(
                    Message(
                        role=Role.ASSISTANT,
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )

                async def _run_tester_tool(
                    call: ToolCall,
                ) -> tuple[str, bool, CommandResult | None, bool, str]:
                    command_key = _command_key(call.arguments.get("command"))
                    unchanged_success = False
                    if call.name == "run_test_command" and command_key in verified_workspaces:
                        unchanged_success = verified_workspaces[
                            command_key
                        ] == await asyncio.to_thread(hash_workspace_state, self.workspace_root)
                    with tool_call(call.name) as tool:
                        if unchanged_success:
                            tool.repeated = True
                            output, tool_success, command_result = (
                                "This test selection already passed on the unchanged workspace. "
                                "Its evidence is retained; no rerun was performed. "
                                "Return your completion report now.",
                                True,
                                None,
                            )
                        elif call.name in SHARED_READ_TOOL_NAMES:
                            output, tool_success = await asyncio.to_thread(
                                execute_shared_read_tool,
                                self.workspace_root,
                                call,
                                self.indexer,
                            )
                            command_result = None
                        else:
                            output, tool_success, command_result = await self._execute_tool(
                                call,
                                forbidden_paths,
                                environment=data.environment,
                                baseline_paths=baseline_paths,
                                test_roots=test_roots,
                                approvals=approvals,
                                authorized_writes=authorized_writes,
                            )
                        tool.success = tool_success
                    # Capture evidence before any later edit in the same tool batch.
                    digest = ""
                    if command_result is not None:
                        digest = await asyncio.to_thread(hash_workspace_state, self.workspace_root)
                        if (
                            command_result.exit_code == 0
                            and not command_result.execution_error
                            and self._extract_metrics([command_result])[0]
                        ):
                            verified_workspaces[command_key] = digest
                        else:
                            verified_workspaces.pop(command_key, None)
                    return output, tool_success, command_result, unchanged_success, digest

                results = await run_tool_calls_with_read_concurrency(
                    response.tool_calls,
                    read_only_names=SHARED_READ_TOOL_NAMES | {"list_installed_packages"},
                    run_one=_run_tester_tool,
                )

                circuit_broken = False
                for call, (
                    output,
                    tool_success,
                    command_result,
                    unchanged_success,
                    workspace_hash,
                ) in zip(response.tool_calls, results, strict=True):
                    if unchanged_success:
                        report_requested = True

                    if tool_success and call.name in {"write_test_file", "run_diagnostic_command"}:
                        report_requested = False

                    if not tool_success and output.startswith(
                        "PermissionDenied: do not install packages"
                    ):
                        install_denial_count += 1
                        if install_denial_count >= 2:
                            report_requested = True

                    if call.name == "write_test_file" and tool_success:
                        successful_test_writes += 1

                    if (
                        call.name
                        in {"run_test_command", "run_diagnostic_command", "run_http_probe"}
                        and command_result is None
                    ):
                        diagnostics.append(f"[Diagnostic, not a test result]\n{output}")
                    if command_result is not None:
                        commands.append(command_result)
                        cmd_key = " ".join(command_result.command)

                        cmd_tests_run, cmd_tests_failed = self._extract_metrics([command_result])

                        entry = ExecutionLedgerEntry(
                            command=command_result.command,
                            command_str=cmd_key,
                            result=command_result,
                            workspace_hash=workspace_hash,
                            environment=resolved_env,
                            base_commit=data.base_commit,
                            tests_run=cmd_tests_run,
                            tests_failed=cmd_tests_failed,
                        )
                        execution_ledger.append(entry)

                        matching_entries = [
                            e
                            for e in execution_ledger
                            if e.command_str == cmd_key and e.workspace_hash == workspace_hash
                        ]
                        distinct_exit_codes = {e.result.exit_code for e in matching_entries}
                        if len(distinct_exit_codes) > 1:
                            flaky_commands.add(cmd_key)
                            logger.warning(
                                "tester.flaky_test_detected",
                                command=command_result.command,
                                workspace_hash=workspace_hash,
                                exit_codes=list(distinct_exit_codes),
                            )
                            output += (
                                "\n\n[FLAKY] Conflicting exit codes detected for this command on "
                                "identical workspace state."
                            )

                    # Circuit breaker tracking on repeated genuine tool errors
                    sig = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
                    if tool_success:
                        tool_failures.pop(sig, None)
                        per_tool_failures.pop(call.name, None)
                    else:
                        tool_failures[sig] = tool_failures.get(sig, 0) + 1
                        per_tool_failures[call.name] = per_tool_failures.get(call.name, 0) + 1
                        if tool_failures[sig] >= 3 or per_tool_failures[call.name] >= 4:
                            circuit_broken = True

                    await self.event_sink.emit(
                        RunEvent(
                            task_id=data.task_id,
                            agent="tester",
                            event_type="tester.tool_executed",
                            attempt=data.attempt,
                            payload={"tool": call.name, "success": tool_success},
                        )
                    )
                    target_arg = (
                        call.arguments.get("file_path")
                        or call.arguments.get("query")
                        or call.arguments.get("directory")
                        or call.arguments.get("symbol_name")
                        or ""
                    )
                    tool_call_history[call.id] = (turn, call.name, str(target_arg))
                    messages.append(Message(role=Role.TOOL, content=output, tool_call_id=call.id))
                    if command_result is not None and command_result.execution_error:
                        final_draft = {
                            "status": "ESCALATED",
                            "content": "# Test Runtime Error\n\n" + command_result.execution_error,
                        }
                        break

                if final_draft is not None:
                    break
                if circuit_broken:
                    logger.warning(
                        "tester.circuit_breaker_tripped", task_id=data.task_id, turn=turn
                    )
                    final_draft = {
                        "status": "ESCALATED",
                        "content": "# Test Report\n\nCircuit breaker tripped: repeated tool execution failures.",
                    }
                    break

                if any(
                    c.name in {"write_test_file", "run_test_command", "run_http_probe"}
                    for c in response.tool_calls
                ):
                    consecutive_read_only_turns = 0
                else:
                    consecutive_read_only_turns += 1

                if (
                    not report_requested
                    and turn == effective_max_turns - 1
                    and effective_max_turns < hard_turn_cap
                    and (successful_test_writes > 0 or len(commands) > 0)
                    and consecutive_read_only_turns < 6
                    and not per_tool_failures
                ):
                    new_limit = min(effective_max_turns + 5, hard_turn_cap)
                    logger.info(
                        "tester.turn_budget_extended",
                        task_id=data.task_id,
                        from_turns=effective_max_turns,
                        to_turns=new_limit,
                        commands_run=len(commands),
                    )
                    effective_max_turns = new_limit

                continue

            # Assistant response without tool calls -> parse completion report
            messages.append(Message(role=Role.ASSISTANT, content=response.content))
            draft = self._parse_completion_draft(response.content)

            if draft is not None:
                final_draft = draft
                break

            if response.stop_reason in (StopReason.MAX_TOKENS, StopReason.CONTENT_FILTER):
                final_draft = {
                    "status": "ESCALATED",
                    "content": f"# Test Report\n\nLLM generation halted prematurely: {response.stop_reason}.",
                }
                break

            if schema_retries < self.max_schema_retries:
                schema_retries += 1
                messages.append(
                    Message(
                        role=Role.USER,
                        content=(
                            "Please provide your final test evaluation as a valid JSON block with "
                            "'status' ('COMPLETED' or 'ESCALATED') and 'content' (detailed markdown report)."
                        ),
                    )
                )
                continue

            # Schema retries exhausted
            final_draft = {
                "status": "ESCALATED",
                "content": "# Test Report\n\nTester agent produced unparseable completion output after schema retries.",
            }
            break

        # If turn limit was exceeded without draft
        if final_draft is None:
            final_draft = {
                "status": "ESCALATED",
                "content": f"# Test Report\n\nTester agent reached maximum turns limit ({self.max_turns}) without completion.",
            }

        # Mechanical validation & non-test workspace restore
        restored = snapshot.restore_non_test_changes(
            self.workspace_root, authorized_writes=authorized_writes
        )
        changed = sorted(baseline_drift | set(restored))
        current = WorkspaceSnapshot.capture(self.workspace_root).files

        changed_test_files = {
            path
            for path in set(snapshot.files) | set(current)
            if (is_test_related_path(path, test_roots))
            and (
                snapshot.files.get(path) is None
                or current.get(path) is None
                or snapshot.files[path].sha256 != current[path].sha256
            )
        }

        # Collect executed test files from commands and workspace test directory
        executed_test_files = {
            arg.replace("\\", "/").strip("/")
            for cmd in commands
            for arg in cmd.command
            if classify_test_path(arg, test_roots) == TestPath.CASE
        }

        # If full test suite command ran (e.g. pytest without file args), discover all test files in workspace
        all_workspace_tests = {
            path for path in current if classify_test_path(path, test_roots) == TestPath.CASE
        }
        task_test_files = changed_test_files | {
            path
            for path in current
            if path not in baseline_paths and is_test_related_path(path, test_roots)
        }
        test_support_files = sorted(
            path
            for path in task_test_files
            if classify_test_path(path, test_roots) != TestPath.CASE
        )
        test_files = sorted((task_test_files - set(test_support_files)) | executed_test_files)
        if not test_files and commands and all_workspace_tests:
            test_files = sorted(all_workspace_tests)

        # Quantitative metrics parsed from the latest distinct command invocations
        # on the final workspace state (ignoring stale pre-edit exploratory runs).
        final_workspace_hash = hash_workspace_state(self.workspace_root, WorkspaceSnapshot(current))
        latest_by_command: dict[str, ExecutionLedgerEntry] = {}
        for entry in execution_ledger:
            if entry.workspace_hash == final_workspace_hash:
                latest_by_command[_command_key(entry.command)] = entry

        latest_cmd_list = [e.result for e in latest_by_command.values()]
        tests_run, tests_failed = self._extract_metrics(latest_cmd_list)

        # Detect flakiness: any command with conflicting exit codes on the same workspace hash
        for cmd_str, latest_entry in latest_by_command.items():
            same_state_entries = [
                e
                for e in execution_ledger
                if _command_key(e.command) == cmd_str
                and e.workspace_hash == latest_entry.workspace_hash
            ]
            if len({e.result.exit_code for e in same_state_entries}) > 1:
                flaky_commands.add(cmd_str)

        is_flaky = bool(flaky_commands)

        # Ensure any test file created or edited by Tester was executed on the final candidate.
        uncovered_test_files = sorted(
            tf
            for tf in changed_test_files
            if tf in current
            and classify_test_path(tf, test_roots) == TestPath.CASE
            and not any(
                _command_covers_test_file(e.command, tf, current)
                for e in latest_by_command.values()
            )
        )

        # Deterministic outcome calculation:
        # 1. At least one test command must have been executed.
        # 2. All final/latest distinct test commands must have exited cleanly with 0.
        # 3. No unauthorized non-test mutations were detected.
        # 4. Final completion status must be COMPLETED.
        # 5. Tests were executed (tests_run > 0) with zero failures (tests_failed == 0).
        # 6. No flaky test commands with conflicting exit codes on identical workspace state.
        # 7. Every test file created or edited by Tester is covered by a passing run on the final candidate.
        has_commands = bool(latest_by_command)
        all_latest_clean = (
            has_commands
            and not is_flaky
            and all(e.result.exit_code == 0 for e in latest_by_command.values())
        )
        no_unauthorized_mutations = not bool(changed)
        is_completed = (final_draft or {}).get("status") == "COMPLETED"
        valid_test_metrics = tests_run > 0 and tests_failed == 0
        all_edited_tests_covered = not bool(uncovered_test_files)

        passed = (
            has_commands
            and all_latest_clean
            and no_unauthorized_mutations
            and is_completed
            and valid_test_metrics
            and all_edited_tests_covered
        )

        # Exit code determination
        if passed:
            exit_code = 0
        elif latest_by_command:
            exit_code = next(
                (e.result.exit_code for e in latest_by_command.values() if e.result.exit_code != 0),
                1 if is_flaky else (0 if passed else 1),
            )
        else:
            exit_code = 1

        # Format execution output summary
        output_parts = diagnostics + [
            f"$ {' '.join(res.command)}\n{res.output}" for res in commands
        ]
        if changed:
            output_parts.append(f"Unauthorized workspace changes detected: {', '.join(changed)}")
        if not commands:
            output_parts.append("No test command was executed.")
        if is_flaky:
            output_parts.append(
                f"[FLAKY] Conflicting exit codes detected on identical workspace state: {', '.join(sorted(flaky_commands))}"
            )
        output_text = "\n\n".join(output_parts).strip()

        content = final_draft.get(
            "content", "# Test Report\n\nTester did not produce a completion report."
        )

        execution_error = next(
            (res.execution_error for res in commands if res.execution_error), None
        )
        if not is_completed:
            execution_error = execution_error or content
        elif changed:
            execution_error = "Unauthorized workspace changes detected: " + ", ".join(changed)
        elif not has_commands:
            execution_error = "No test command was executed."
        elif is_flaky:
            execution_error = (
                f"Test suite flagged as FLAKY: conflicting exit codes on identical workspace "
                f"state for: {', '.join(sorted(flaky_commands))}."
            )
        elif uncovered_test_files:
            execution_error = (
                "Edited test file(s) lack a passing test run on the final candidate: "
                + ", ".join(uncovered_test_files)
            )
        if execution_error:
            passed = False
            exit_code = exit_code or 1

        evidence_entries = [
            CommandEvidence(
                base_commit=entry.base_commit,
                candidate_hash=entry.workspace_hash,
                command=list(entry.command),
                environment=entry.environment,
                exit_code=entry.result.exit_code,
                duration_seconds=entry.result.duration_seconds,
                tests_run=entry.tests_run,
                tests_failed=entry.tests_failed,
                execution_error=entry.result.execution_error,
                stale=entry.workspace_hash != final_workspace_hash,
            )
            for entry in execution_ledger
        ]
        amendment_evidence = []
        for path, approval in sorted(approvals.items()):
            final_digest = current[path].sha256 if path in current else None
            if (final_digest or "") == approval.baseline_sha256:
                continue
            original_file = snapshot.files.get(path)
            original_digest = original_file.sha256 if original_file else ""
            original = next(
                (
                    entry
                    for entry in evidence_entries
                    if original_digest == approval.baseline_sha256
                    and entry.candidate_hash == original_hash
                    and not entry.execution_error
                    and entry.tests_run > 0
                    and (
                        classify_test_path(path, test_roots) != TestPath.CASE
                        or _command_covers_test_file(entry.command, path, snapshot.files)
                    )
                    and _command_key(entry.command) in latest_by_command
                ),
                None,
            )
            amended = next(
                (
                    entry
                    for entry in reversed(evidence_entries)
                    if original is not None
                    and entry.command == original.command
                    and not entry.stale
                    and not entry.execution_error
                    and entry.tests_run > 0
                ),
                None,
            )
            amendment_evidence.append(
                TestAmendmentEvidence(
                    approval=approval,
                    amended_sha256=final_digest,
                    original=original,
                    amended=amended,
                )
            )
        if amendment_evidence:
            content = content.rstrip() + "\n\n## Test amendments\n"
            for amendment in amendment_evidence:
                item = amendment.approval
                original_outcome = (
                    f"exit {amendment.original.exit_code}, "
                    f"{amendment.original.tests_run} run, {amendment.original.tests_failed} failed"
                    if amendment.original
                    else "unverified"
                )
                amended_outcome = (
                    f"exit {amendment.amended.exit_code}, "
                    f"{amendment.amended.tests_run} run, {amendment.amended.tests_failed} failed"
                    if amendment.amended
                    else "unverified"
                )
                content += (
                    f"\n- {item.operation} `{item.path}` ({item.criterion}) — {item.reason}."
                    f" Original {original_outcome}. Amended {amended_outcome}.\n"
                )
            if any(item.original is None or item.amended is None for item in amendment_evidence):
                passed = False
                exit_code = exit_code or 1
                execution_error = (
                    execution_error or "Approved test amendment comparison is unverified."
                )

        provenance = TestProvenance(
            base_commit=data.base_commit,
            candidate_hash=final_workspace_hash,
            environment=resolved_env,
            evidence=evidence_entries,
        )

        criterion_outcomes = _resolve_criterion_outcomes(
            data.spec.acceptance_criteria,
            final_draft.get("criterion_outcomes"),
            passed=passed,
            execution_error=execution_error,
        )
        if criterion_outcomes and "## Acceptance Criteria Verification" not in content:
            content = (
                content.rstrip() + "\n\n" + _render_criterion_outcomes_markdown(criterion_outcomes)
            )

        result = TestResults(
            execution_error=execution_error,
            task_id=data.task_id,
            passed=passed,
            exit_code=exit_code,
            tests_run=tests_run,
            unique_tests=_unique_tests(latest_cmd_list, tests_run),
            test_executions=sum(e.tests_run for e in execution_ledger),
            tests_failed=tests_failed,
            test_files=test_files,
            test_support_files=test_support_files,
            test_amendments=amendment_evidence,
            test_roots=sorted(test_roots),
            output=output_text,
            content=content,
            provenance=provenance,
            criterion_outcomes=criterion_outcomes,
        )

        await self.event_sink.emit(
            RunEvent(
                task_id=data.task_id,
                agent="tester",
                event_type="tester.completed",
                attempt=data.attempt,
                payload={
                    "status": final_draft.get("status", "COMPLETED" if passed else "ESCALATED"),
                    "passed": passed,
                    "exit_code": exit_code,
                    "tests_run": tests_run,
                    "tests_failed": tests_failed,
                    "test_files": test_files,
                },
            )
        )

        return result


def _as_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _resolve_criterion_outcomes(
    acceptance_criteria: list[str],
    raw_outcomes: object,
    *,
    passed: bool,
    execution_error: str | None,
) -> list[CriterionCheckEvidence]:
    """Normalize LLM-reported criterion outcomes and mark unexercised criteria UNVERIFIED."""
    by_criterion: dict[str, dict[str, object]] = {}
    if isinstance(raw_outcomes, list):
        for entry in raw_outcomes:
            if isinstance(entry, dict):
                key = str(entry.get("criterion", "")).strip()
                if key and key not in by_criterion:
                    by_criterion[key] = entry

    resolved: list[CriterionCheckEvidence] = []
    seen: set[str] = set()
    ordered_criteria = list(acceptance_criteria)
    for key in by_criterion:
        if key not in ordered_criteria:
            ordered_criteria.append(key)

    for criterion in ordered_criteria:
        if not criterion or criterion in seen:
            continue
        seen.add(criterion)
        raw = by_criterion.get(criterion)
        if raw is None:
            resolved.append(
                CriterionCheckEvidence(
                    criterion=criterion,
                    outcome="UNVERIFIED",
                    unverified_reason="Not exercised by any reported test check.",
                )
            )
            continue

        baseline_checks = _as_str_list(raw.get("baseline_checks"))
        generated_checks = _as_str_list(raw.get("generated_checks"))
        checks = _as_str_list(raw.get("checks"))
        if not checks:
            checks = [*baseline_checks, *generated_checks]
        evidence = str(raw.get("evidence", "")).strip()
        unverified_reason = str(raw.get("unverified_reason", "")).strip()
        failure_cases = _as_str_list(raw.get("failure_cases"))
        boundary_cases = _as_str_list(raw.get("boundary_cases"))
        regression_cases = _as_str_list(raw.get("regression_cases"))
        missing_case_gaps = _as_str_list(raw.get("missing_case_gaps"))

        raw_outcome = str(raw.get("outcome", "")).strip().upper()
        outcome: CriterionOutcomeStatus
        if raw_outcome in ("VERIFIED", "FAILED", "UNVERIFIED"):
            outcome = raw_outcome  # type: ignore[assignment]
        else:
            outcome = "VERIFIED" if checks else "UNVERIFIED"

        if not checks and not evidence:
            outcome = "UNVERIFIED"
            if not unverified_reason:
                unverified_reason = "Not exercised by any reported test check."
        elif execution_error and outcome == "VERIFIED":
            outcome = "UNVERIFIED"
            if not unverified_reason:
                unverified_reason = execution_error
        elif not passed and outcome == "VERIFIED":
            outcome = "FAILED"

        resolved.append(
            CriterionCheckEvidence(
                criterion=criterion,
                outcome=outcome,
                checks=checks,
                baseline_checks=baseline_checks,
                generated_checks=generated_checks,
                evidence=evidence,
                unverified_reason=unverified_reason,
                failure_cases=failure_cases,
                boundary_cases=boundary_cases,
                regression_cases=regression_cases,
                missing_case_gaps=missing_case_gaps,
            )
        )
    return resolved


def _render_criterion_outcomes_markdown(outcomes: list[CriterionCheckEvidence]) -> str:
    """Render per-criterion verification outcomes as a markdown section."""
    lines = ["## Acceptance Criteria Verification"]
    for item in outcomes:
        lines.append(f"- **{item.criterion}** — `{item.outcome}`")
        if item.baseline_checks:
            lines.append(f"  - Baseline checks: {', '.join(item.baseline_checks)}")
        if item.generated_checks:
            lines.append(f"  - Generated checks: {', '.join(item.generated_checks)}")
        if item.checks and not (item.baseline_checks or item.generated_checks):
            lines.append(f"  - Checks: {', '.join(item.checks)}")
        if item.evidence:
            lines.append(f"  - Evidence: {item.evidence}")
        if item.unverified_reason:
            lines.append(f"  - Unverified reason: {item.unverified_reason}")
        if item.failure_cases:
            lines.append(f"  - Failure cases: {', '.join(item.failure_cases)}")
        if item.boundary_cases:
            lines.append(f"  - Boundary cases: {', '.join(item.boundary_cases)}")
        if item.regression_cases:
            lines.append(f"  - Regression cases: {', '.join(item.regression_cases)}")
        if item.missing_case_gaps:
            lines.append(f"  - Missing case gaps: {', '.join(item.missing_case_gaps)}")
    return "\n".join(lines)
