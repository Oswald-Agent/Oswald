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

_MAX_LISTED_FALLBACK_FILES = 50
# Line budget for the indexed outline in the first planning request: whole file
# blocks while they fit, then one visible omission marker. Everything outside
# the outline stays reachable through Planner's targeted reads.
_MAX_SKELETON_LINES = 400
_OMITTED_FILES_NOTE = "use read_symbol, search_code, or list_files to inspect the omitted files"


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
    skeleton = active_indexer.get_skeleton(
        max_lines=_MAX_SKELETON_LINES,
        truncation_note=_OMITTED_FILES_NOTE,
    )
    if skeleton:
        return skeleton

    listed = "\n".join(files[:_MAX_LISTED_FALLBACK_FILES])
    if len(files) > _MAX_LISTED_FALLBACK_FILES:
        listed += f"\n... ({len(files) - _MAX_LISTED_FALLBACK_FILES} more files)"
    return f"Workspace files (no indexed code symbols):\n{listed}"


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
