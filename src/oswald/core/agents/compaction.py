"""Conversation history compaction to prevent unbounded context growth."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from oswald.core.llm.types import Message, Role, ToolCall, ToolDefinition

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


def _estimate_message_tokens(msg: Message) -> int:
    """Estimate token count conservatively (~4 chars per token plus message framing)."""
    chars = len(msg.content)
    for tc in msg.tool_calls:
        chars += len(tc.name) + len(json.dumps(tc.arguments))
    return 4 + chars // 4


def _estimate_messages_tokens(messages: list[Message]) -> int:
    """Estimate total token count across a conversation message list."""
    return sum(_estimate_message_tokens(msg) for msg in messages)


def _estimate_tools_tokens(tools: Sequence[ToolDefinition] | None) -> int:
    """Estimate token overhead for tool schemas sent in LLMRequest.tools."""
    if not tools:
        return 0
    total = 0
    for tool in tools:
        chars = len(tool.name) + len(tool.description) + len(json.dumps(tool.parameters))
        total += 8 + chars // 4
    return total


def _trim_oldest_turns(messages: list[Message], target_tokens: int) -> list[Message]:
    """Drop oldest non-system turn groups after the initial prompt until within target_tokens."""
    if _estimate_messages_tokens(messages) <= target_tokens or len(messages) <= 2:
        return messages

    # Preserve leading system message(s) and the initial user task message.
    prefix_end = 0
    while prefix_end < len(messages) and messages[prefix_end].role == Role.SYSTEM:
        prefix_end += 1
    if prefix_end < len(messages) and messages[prefix_end].role == Role.USER:
        prefix_end += 1

    # Group remaining messages into atomic turn units so Role.TOOL never loses its assistant call.
    groups: list[list[Message]] = []
    idx = prefix_end
    while idx < len(messages):
        msg = messages[idx]
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            group = [msg]
            idx += 1
            while idx < len(messages) and messages[idx].role == Role.TOOL:
                group.append(messages[idx])
                idx += 1
            groups.append(group)
        else:
            groups.append([msg])
            idx += 1

    prefix = messages[:prefix_end]
    prefix_tokens = _estimate_messages_tokens(prefix)
    group_tokens = [_estimate_messages_tokens(group) for group in groups]
    total_tokens = prefix_tokens + sum(group_tokens)

    drop_idx = 0
    # Always keep at least the most recent group.
    while drop_idx < len(groups) - 1 and total_tokens > target_tokens:
        total_tokens -= group_tokens[drop_idx]
        drop_idx += 1

    kept: list[Message] = list(prefix)
    for group in groups[drop_idx:]:
        kept.extend(group)
    return kept


def _compact_pass(
    messages: list[Message],
    tool_call_turns: dict[str, tuple[int, str, str]],
    current_turn: int,
    retention_turns: int,
) -> list[Message]:
    """Run one pass of historical tool output and write payload compaction."""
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


def compact_tool_history(
    messages: list[Message],
    tool_call_turns: dict[str, tuple[int, str, str]],
    current_turn: int,
    retention_turns: int = 3,
    context_window: int | None = None,
    tools: Sequence[ToolDefinition] | None = None,
    max_output_tokens: int | None = None,
) -> list[Message]:
    """Compact historical tool outputs and large write payloads older than retention_turns.

    When ``context_window`` is provided, reserves ``max_output_tokens`` (defaulting to 25% of
    ``context_window``), ``tools`` schema tokens, and a 10% safety buffer. If estimated message
    tokens exceed that budget, compaction tightens ``retention_turns`` down to 0 and trims
    oldest non-system turn groups if needed.
    """
    compacted = _compact_pass(messages, tool_call_turns, current_turn, retention_turns)
    if context_window is None or context_window <= 0:
        return compacted

    reserved_output = (
        max_output_tokens if max_output_tokens is not None else int(context_window * 0.25)
    )
    tool_tokens = _estimate_tools_tokens(tools)
    target_tokens = max(1, int((context_window - reserved_output - tool_tokens) * 0.9))
    if _estimate_messages_tokens(compacted) <= target_tokens:
        return compacted

    for tighter_retention in range(retention_turns - 1, -1, -1):
        compacted = _compact_pass(compacted, tool_call_turns, current_turn, tighter_retention)
        if _estimate_messages_tokens(compacted) <= target_tokens:
            return compacted

    return _trim_oldest_turns(compacted, target_tokens)
