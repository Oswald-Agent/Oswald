"""Conversation history compaction to prevent unbounded context growth."""

from __future__ import annotations

import re

from oswald.core.llm.types import Message, Role, ToolCall

FILE_READ_TOOLS: frozenset[str] = frozenset(
    {
        "read_file_range",
        "search_code",
        "list_files",
        "read_symbol",
        "get_file_summary",
    }
)

COMMAND_OUTPUT_TOOLS: frozenset[str] = frozenset(
    {
        "run_diagnostic_command",
        "run_test_command",
        "run_static_check",
        "check_declared_imports",
    }
)

WRITE_PAYLOAD_TOOLS: frozenset[str] = frozenset(
    {
        "edit_file",
        "write_test_file",
    }
)

_HISTORICAL_PREFIX = "[Historical "
_EXIT_CODE_RE = re.compile(r"(?:^Exit\s+(\d+)|\(exit\s+(\d+)\))", re.MULTILINE)

DEFAULT_COMMAND_HEAD_LINES = 3
DEFAULT_COMMAND_TAIL_LINES = 10
DEFAULT_MAX_LINE_CHARS = 300
DEFAULT_MAX_NEW_STR_CHARS = 200
DEFAULT_MAX_NEW_STR_LINES = 5


def _extract_exit_code(content: str) -> str | None:
    """Extract the numeric exit code from a command or static check output, if present."""
    match = _EXIT_CODE_RE.search(content)
    if not match:
        return None
    return match.group(1) or match.group(2)


def _truncate_line(line: str, max_chars: int = DEFAULT_MAX_LINE_CHARS) -> str:
    """Cap an individual line's length so single-line blobs cannot bypass compaction."""
    if len(line) <= max_chars:
        return line
    return f"{line[:max_chars]}... [truncated]"


def _compact_command_output(
    content: str,
    tool_name: str,
    target_arg: str,
    head_lines: int = DEFAULT_COMMAND_HEAD_LINES,
    tail_lines: int = DEFAULT_COMMAND_TAIL_LINES,
) -> str:
    """Compact a command or check tool output, preserving exit code and head/tail summary."""
    lines = content.splitlines()
    total_lines = len(lines)

    if total_lines <= head_lines + tail_lines:
        body = "\n".join(_truncate_line(line) for line in lines)
    else:
        head = "\n".join(_truncate_line(line) for line in lines[:head_lines])
        tail = "\n".join(_truncate_line(line) for line in lines[-tail_lines:])
        omitted = total_lines - head_lines - tail_lines
        body = f"{head}\n... ({omitted} lines omitted) ...\n{tail}"

    exit_code = _extract_exit_code(content)
    meta_parts: list[str] = []
    if exit_code is not None:
        meta_parts.append(f"exit {exit_code}")
    meta_parts.append(f"{total_lines} lines")
    meta = ", ".join(meta_parts)

    target_part = f" for '{target_arg}'" if target_arg else ""
    header = f"{_HISTORICAL_PREFIX}{tool_name} output{target_part} ({meta}) compacted]"
    return f"{header}\n{body}" if body else header


def _compact_assistant_tool_calls(
    tool_calls: list[ToolCall],
    tool_call_turns: dict[str, tuple[int, str, str]],
    current_turn: int,
    retention_turns: int,
    max_new_str_chars: int = DEFAULT_MAX_NEW_STR_CHARS,
    max_new_str_lines: int = DEFAULT_MAX_NEW_STR_LINES,
) -> tuple[list[ToolCall], bool]:
    """Compact large new_str payloads in historical edit_file/write_test_file tool calls."""
    updated_calls: list[ToolCall] = []
    changed = False

    for tc in tool_calls:
        if tc.name in WRITE_PAYLOAD_TOOLS and tc.id in tool_call_turns:
            turn_num, _, target_arg = tool_call_turns[tc.id]
            new_str = tc.arguments.get("new_str")
            if (
                (current_turn - turn_num) >= retention_turns
                and isinstance(new_str, str)
                and not new_str.startswith(_HISTORICAL_PREFIX)
                and (len(new_str) > max_new_str_chars or new_str.count("\n") >= max_new_str_lines)
            ):
                file_path = (
                    tc.arguments.get("file_path")
                    or tc.arguments.get("path")
                    or target_arg
                    or "<unknown>"
                )
                line_count = len(new_str.splitlines())
                char_count = len(new_str)
                placeholder = (
                    f"{_HISTORICAL_PREFIX}{tc.name} new_str for '{file_path}' "
                    f"({line_count} lines, {char_count} chars) compacted to conserve context]"
                )
                updated_args = {**tc.arguments, "new_str": placeholder}
                updated_calls.append(tc.model_copy(update={"arguments": updated_args}))
                changed = True
                continue
        updated_calls.append(tc)

    return updated_calls, changed


def compact_tool_history(
    messages: list[Message],
    tool_call_turns: dict[str, tuple[int, str, str]],
    current_turn: int,
    retention_turns: int = 3,
) -> list[Message]:
    """Compact historical tool outputs and large write payloads older than retention_turns.

    Args:
        messages: Conversation message list to inspect and compact.
        tool_call_turns: Mapping from tool_call_id to (turn_number, tool_name, target_arg).
        current_turn: Current turn number in the agent interaction loop.
        retention_turns: Number of recent turns to retain before compacting (default 3).

    Returns:
        List of messages where historical file-reading outputs are tombstoned,
        command/check outputs are summarized (keeping exit code + head/tail),
        and large new_str payloads in edit_file/write_test_file assistant tool_calls
        are replaced with concise placeholders.
    """
    compacted: list[Message] = []
    for msg in messages:
        if msg.role == Role.TOOL and msg.tool_call_id and msg.tool_call_id in tool_call_turns:
            turn_num, tool_name, target_arg = tool_call_turns[msg.tool_call_id]
            if (current_turn - turn_num) >= retention_turns and not msg.content.startswith(
                _HISTORICAL_PREFIX
            ):
                if tool_name in FILE_READ_TOOLS:
                    lines = len(msg.content.splitlines())
                    tombstone = (
                        f"{_HISTORICAL_PREFIX}{tool_name} output for '{target_arg}' "
                        f"({lines} lines) tombstoned to conserve context]"
                    )
                    compacted.append(msg.model_copy(update={"content": tombstone}))
                    continue
                if tool_name in COMMAND_OUTPUT_TOOLS:
                    summary = _compact_command_output(msg.content, tool_name, target_arg)
                    compacted.append(msg.model_copy(update={"content": summary}))
                    continue
        elif msg.role == Role.ASSISTANT and msg.tool_calls:
            updated_calls, changed = _compact_assistant_tool_calls(
                msg.tool_calls,
                tool_call_turns,
                current_turn,
                retention_turns,
            )
            if changed:
                compacted.append(msg.model_copy(update={"tool_calls": updated_calls}))
                continue
        compacted.append(msg)
    return compacted
