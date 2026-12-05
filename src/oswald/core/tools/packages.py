"""Structured package inspection tool for Planner and Tester agents."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

from oswald.core.llm.types import ToolDefinition
from oswald.core.sandbox.exceptions import SandboxError, SandboxTimeoutError
from oswald.core.sandbox.protocol import SandboxRuntime
from oswald.core.tools.coder.imports import get_declared_packages
from oswald.core.tools.coder.read import truncate_output

LIST_INSTALLED_PACKAGES_TOOL_DEFINITION = ToolDefinition(
    name="list_installed_packages",
    description=(
        "List installed Python (pip) and Node.js (npm) packages in one structured call. "
        "Avoids wasting turns probing binaries or guessing installed libraries."
    ),
    parameters={
        "type": "object",
        "properties": {
            "ecosystem": {
                "type": "string",
                "enum": ["all", "python", "node"],
                "description": "Filter by package ecosystem (default 'all')",
                "default": "all",
            },
        },
        "additionalProperties": False,
    },
)

_SANDBOX_TIMEOUT_SECONDS = 15.0


def _parse_pip_json(stdout: str) -> list[dict[str, str]]:
    """Parse `pip list --format=json` output into normalized name/version entries."""
    raw = json.loads(stdout)
    if not isinstance(raw, list):
        return []
    packages: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, dict) and "name" in item:
            packages.append(
                {
                    "name": str(item["name"]),
                    "version": str(item.get("version", "")),
                }
            )
    return packages


def _parse_npm_json(stdout: str) -> list[dict[str, str]]:
    """Parse `npm ls --depth=0 --json` output into normalized name/version entries."""
    raw = json.loads(stdout)
    if not isinstance(raw, dict):
        return []
    deps = raw.get("dependencies")
    if not isinstance(deps, dict):
        return []
    packages: list[dict[str, str]] = []
    for name, meta in sorted(deps.items()):
        version = str(meta.get("version", "")) if isinstance(meta, dict) else ""
        packages.append({"name": str(name), "version": version})
    return packages


async def _inspect_python_sandbox(
    workspace_root: Path, sandbox: SandboxRuntime
) -> dict[str, Any]:
    candidates: list[list[str]] = []
    if (workspace_root / ".venv").is_dir():
        candidates.append(["/workspace/.venv/bin/python", "-m", "pip", "list", "--format=json"])
    candidates.append(["python3", "-m", "pip", "list", "--format=json"])
    candidates.append(["python", "-m", "pip", "list", "--format=json"])

    last_err = ""
    for cmd in candidates:
        try:
            res = await sandbox.exec_command(cmd, timeout_seconds=_SANDBOX_TIMEOUT_SECONDS)
        except (SandboxError, SandboxTimeoutError) as exc:
            last_err = str(exc)
            continue
        if res.exit_code == 0 and res.stdout.strip():
            try:
                return {"available": True, "packages": _parse_pip_json(res.stdout)}
            except json.JSONDecodeError as exc:
                return {"available": False, "error": f"Failed to parse pip output: {exc}"}
        last_err = (res.stderr or res.stdout).strip()
    return {"available": False, "reason": last_err or "Python/pip not available in sandbox"}


async def _inspect_node_sandbox(
    workspace_root: Path, sandbox: SandboxRuntime, *, explicit: bool
) -> dict[str, Any]:
    has_node_project = (workspace_root / "package.json").exists() or (
        workspace_root / "node_modules"
    ).is_dir()
    if not has_node_project and not explicit:
        return {"available": False, "reason": "No package.json or node_modules in workspace"}
    try:
        res = await sandbox.exec_command(
            ["npm", "ls", "--depth=0", "--json"],
            timeout_seconds=_SANDBOX_TIMEOUT_SECONDS,
        )
    except (SandboxError, SandboxTimeoutError) as exc:
        return {"available": False, "reason": str(exc)}
    if res.stdout.strip():
        try:
            return {"available": True, "packages": _parse_npm_json(res.stdout)}
        except json.JSONDecodeError as exc:
            return {"available": False, "error": f"Failed to parse npm output: {exc}"}
    return {
        "available": False,
        "reason": (res.stderr or res.stdout).strip() or "npm not available in sandbox",
    }


def _inspect_python_local(workspace_root: Path) -> dict[str, Any]:
    venv_dir = workspace_root / ".venv"
    if not venv_dir.is_dir():
        return {
            "available": False,
            "reason": "No sandbox or workspace .venv active during planning; see 'declared' for manifest packages.",
        }
    site_dirs = [
        p
        for p in (
            *venv_dir.glob("lib/python*/site-packages"),
            venv_dir / "Lib" / "site-packages",
        )
        if p.is_dir()
    ]
    if not site_dirs:
        return {"available": False, "reason": "Workspace .venv has no site-packages directory"}
    packages: list[dict[str, str]] = []
    seen: set[str] = set()
    for dist in importlib.metadata.distributions(path=[str(d) for d in site_dirs]):
        name = str(dist.metadata.get("Name") or "").strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            packages.append({"name": name, "version": str(dist.version or "")})
    packages.sort(key=lambda item: item["name"].lower())
    return {"available": True, "packages": packages}


def _inspect_node_local(workspace_root: Path) -> dict[str, Any]:
    nm_dir = workspace_root / "node_modules"
    if not nm_dir.is_dir():
        return {
            "available": False,
            "reason": "No sandbox or workspace node_modules active during planning; see 'declared' for manifest packages.",
        }
    packages: list[dict[str, str]] = []
    for entry in sorted(nm_dir.iterdir()):
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        if entry.name.startswith("@"):
            for scoped in sorted(entry.iterdir()):
                pkg_json = scoped / "package.json"
                if pkg_json.is_file():
                    try:
                        meta = json.loads(pkg_json.read_text(encoding="utf-8"))
                        packages.append(
                            {
                                "name": f"{entry.name}/{scoped.name}",
                                "version": str(meta.get("version", "")),
                            }
                        )
                    except (OSError, json.JSONDecodeError):
                        continue
        else:
            pkg_json = entry / "package.json"
            if pkg_json.is_file():
                try:
                    meta = json.loads(pkg_json.read_text(encoding="utf-8"))
                    packages.append(
                        {"name": entry.name, "version": str(meta.get("version", ""))}
                    )
                except (OSError, json.JSONDecodeError):
                    continue
    return {"available": True, "packages": packages}


async def list_installed_packages(
    workspace_root: Path,
    sandbox: SandboxRuntime | None = None,
    ecosystem: str = "all",
) -> str:
    """Return declared and installed Python/Node packages in one structured JSON response."""
    eco = (ecosystem or "all").strip().lower()
    if eco not in {"all", "python", "node"}:
        return f"Error: Invalid ecosystem '{ecosystem}'. Expected 'all', 'python', or 'node'."

    payload: dict[str, Any] = {
        "declared": sorted(get_declared_packages(workspace_root)),
    }

    if eco in {"all", "python"}:
        payload["python"] = (
            await _inspect_python_sandbox(workspace_root, sandbox)
            if sandbox is not None
            else _inspect_python_local(workspace_root)
        )

    if eco in {"all", "node"}:
        payload["node"] = (
            await _inspect_node_sandbox(workspace_root, sandbox, explicit=(eco == "node"))
            if sandbox is not None
            else _inspect_node_local(workspace_root)
        )

    return truncate_output(json.dumps(payload, indent=2))
