"""Translate a pinned orchestration request into the Planner agent's input contract."""

import asyncio
import os
from pathlib import Path

from oswald.core.agents.planner import PlannerAgent
from oswald.core.agents.planner import PlannerInput as AgentPlannerInput
from oswald.core.artifacts.models import PlanSpec
from oswald.core.codeindex.indexer import DEFAULT_EXCLUDE_DIRS, CodeIndexer
from oswald.core.codeindex.storage import SQLiteSymbolIndex
from oswald.core.orchestrator.pipeline import PlannerInput
from oswald.core.tools.coder.read import MAX_TOOL_OUTPUT_BYTES

_MAX_LISTED_FALLBACK_FILES = 50
_OUTLINE_OMISSION = (
    "\n... (remaining outline omitted; use read_symbol, search_code, or list_files.)"
)


def _limit_workspace_outline(outline: str) -> str:
    """Keep the entire Planner outline, including its omission note, within the byte budget."""
    encoded = outline.encode("utf-8", errors="replace")
    if len(encoded) <= MAX_TOOL_OUTPUT_BYTES:
        return outline

    limit = MAX_TOOL_OUTPUT_BYTES - len(_OUTLINE_OMISSION.encode("utf-8"))
    preview = encoded[:limit].decode("utf-8", errors="ignore")
    complete_lines, _, _ = preview.rpartition("\n")
    return (complete_lines or preview).rstrip() + _OUTLINE_OMISSION


def _build_workspace_skeleton(workspace_root: Path, indexer: CodeIndexer | None = None) -> str:
    """Build a structural skeleton or explicit empty-workspace marker for Planner."""
    files: list[str] = []
    for root, dirs, filenames in os.walk(workspace_root):
        dirs[:] = sorted(d for d in dirs if d not in DEFAULT_EXCLUDE_DIRS)
        for filename in sorted(filenames):
            rel = (Path(root) / filename).relative_to(workspace_root).as_posix()
            files.append(rel)

    if not files:
        return "Workspace is empty (0 files)."

    active_indexer = indexer or CodeIndexer(workspace_root, store=SQLiteSymbolIndex(":memory:"))
    active_indexer.scan_and_update()
    skeleton = active_indexer.get_skeleton()
    if skeleton:
        return _limit_workspace_outline(skeleton)

    listed = "\n".join(files[:_MAX_LISTED_FALLBACK_FILES])
    if len(files) > _MAX_LISTED_FALLBACK_FILES:
        listed += f"\n... ({len(files) - _MAX_LISTED_FALLBACK_FILES} more files)"
    return _limit_workspace_outline(f"Workspace files (no indexed code symbols):\n{listed}")


class PlannerAdapter:
    """Bind the real Planner to the task worktree supplied by the orchestrator."""

    def __init__(self, agent: PlannerAgent) -> None:
        self.agent = agent

    async def run(self, data: PlannerInput) -> PlanSpec:
        if self.agent.workspace_root != data.workspace_root:
            raise ValueError("Planner workspace must match the isolated task worktree")
        skeleton = await asyncio.to_thread(
            _build_workspace_skeleton, data.workspace_root, self.agent.indexer
        )
        return await self.agent.run(
            AgentPlannerInput(
                task_id=data.task_id,
                prompt=data.request,
                skeleton=skeleton,
                context=f"Repository base commit: {data.base_commit}. Inspect the isolated workspace read-only.",
            )
        )
