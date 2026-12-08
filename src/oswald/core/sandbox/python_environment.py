"""Resolve and verify the supported Python sandbox environments."""

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from oswald.core.sandbox.exceptions import SandboxError
from oswald.core.sandbox.protocol import SandboxRuntime

PythonRunner = Literal["pytest", "unittest"]
_INPUTS = (
    ".python-version",
    "pyproject.toml",
    "requirements.txt",
    "requirements.lock",
    "uv.lock",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "setup.py",
    "setup.cfg",
    "pytest.ini",
    ".pytest.ini",
    "tox.ini",
)
PYTHON_VENV = Path("/tmp") / "oswald-python"  # noqa: S108 - private sandbox tmpfs
_HASH = re.compile(r"--hash=sha256:([0-9a-fA-F]{64})")
_PROBE = """\
import json, os, platform, sys
print(json.dumps({
    "executable": sys.executable,
    "implementation_name": sys.implementation.name,
    "implementation_version": platform.python_version(),
    "os_name": os.name,
    "platform_machine": platform.machine(),
    "platform_python_implementation": platform.python_implementation(),
    "platform_release": platform.release(),
    "platform_system": platform.system(),
    "platform_version": platform.version(),
    "python_full_version": platform.python_version(),
    "python_version": ".".join(platform.python_version_tuple()[:2]),
    "sys_platform": sys.platform,
}))
"""
_INVENTORY = """\
import importlib.metadata as metadata
import json
print(json.dumps([
    [dist.metadata["Name"], dist.version, dist.requires or [],
     dist.metadata.get_all("Provides-Extra") or []]
    for dist in metadata.distributions()
]))
"""


@dataclass(frozen=True)
class LockedRequirement:
    requirement: Requirement
    version: str
    hashes: tuple[str, ...]


@dataclass(frozen=True)
class PythonProject:
    inputs: dict[str, str]
    requirements: tuple[tuple[Requirement, str], ...]
    locked: tuple[LockedRequirement, ...]
    python_version: str
    requires_python: SpecifierSet
    runner: PythonRunner | None
    discovery: tuple[str, ...]
    source_layout: bool
    needs_prepared_image: bool
    distribution: str


def _name(value: str) -> str:
    return str(canonicalize_name(value))


def _read_inputs(root: Path) -> dict[str, bytes]:
    result = {}
    for name in _INPUTS:
        path = root / name
        if path.is_symlink():
            raise SandboxError(f"Python environment input {name} must be a regular workspace file")
        if path.is_file():
            result[name] = path.read_bytes()
    return result


def _digests(files: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def python_input_digests(root: Path) -> dict[str, str]:
    return _digests(_read_inputs(root))


def _lines(data: bytes) -> list[str]:
    joined = re.sub(r"\\\r?\n", " ", data.decode("utf-8"))
    return [
        line
        for raw in joined.splitlines()
        if (line := re.split(r"(^|\s)#", raw, maxsplit=1)[0].strip())
    ]


def _requirement(text: str) -> Requirement:
    parsed = Requirement(text)
    if parsed.url:
        raise ValueError(f"Direct reference for {parsed.name} is unsupported")
    return parsed


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("Dependency declarations must be arrays of requirement strings")
    return value


def _group(groups: dict[str, Any], name: str, chain: tuple[str, ...] = ()) -> list[str]:
    if name in chain or not isinstance(items := groups.get(name), list):
        raise ValueError(f"Missing, invalid, or cyclic dependency group {name}")
    requirements = []
    for item in items:
        if isinstance(item, str):
            requirements.append(item)
        elif (
            isinstance(item, dict)
            and item.keys() == {"include-group"}
            and isinstance(item["include-group"], str)
        ):
            requirements.extend(_group(groups, _name(item["include-group"]), (*chain, name)))
        else:
            raise ValueError(f"Invalid entry in dependency group {name}")
    return requirements


def _locked(line: str) -> LockedRequirement:
    parts = re.split(r"\s+(?=--hash=)", line)
    req = _requirement(parts[0])
    pins = list(req.specifier)
    if len(pins) != 1 or pins[0].operator != "==" or "*" in pins[0].version:
        raise ValueError(f"requirements.lock must pin {req.name} with ==")
    hashes = [match[1].lower() for part in parts[1:] if (match := _HASH.fullmatch(part))]
    if not hashes or len(hashes) != len(parts) - 1:
        raise ValueError(f"requirements.lock must give {req.name} valid SHA-256 hashes")
    return LockedRequirement(req, pins[0].version, tuple(sorted(set(hashes))))


def read_python_project(root: Path, override: PythonRunner | None) -> PythonProject:
    try:
        files = _read_inputs(root)
        pyproject = tomllib.loads(files.get("pyproject.toml", b"").decode())
        project = pyproject.get("project", {})
        optional = project.get("optional-dependencies", {})
        raw_groups = pyproject.get("dependency-groups", {})
        groups = {_name(key): value for key, value in raw_groups.items()}
        if len(groups) != len(raw_groups):
            raise ValueError("Duplicate normalized dependency group names")
        dependencies = [
            *_lines(files.get("requirements.txt", b"")),
            *_strings(project.get("dependencies", [])),
            *(_group(groups, "test") if "test" in groups else []),
        ]
        requirements = tuple(
            [(_requirement(item), "") for item in dependencies]
            + [(_requirement(item), "test") for item in _strings(optional.get("test", []))]
        )
        locked = tuple(_locked(line) for line in _lines(files.get("requirements.lock", b"")))
        if "requirements.lock" in files and not locked:
            raise ValueError("requirements.lock is empty")
        pin = files.get(".python-version", b"").decode().strip()
        if ".python-version" in files and not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", pin):
            raise ValueError(".python-version must specify one CPython major.minor[.patch]")
        tool = pyproject.get("tool", {})
        backend = pyproject.get("build-system", {}).get("build-backend", "")
        if backend.split(".")[0] in {"maturin", "mesonpy", "scikit_build_core"} or tool.get(
            "setuptools", {}
        ).get("ext-modules"):
            raise ValueError("V1 supports Python source layouts that need no native project build")

        pytest_config = (
            "pytest.ini" in files
            or ".pytest.ini" in files
            or "pytest" in tool
            or b"[tool:pytest]" in files.get("setup.cfg", b"")
            or b"[pytest]" in files.get("tox.ini", b"")
        )
        runner = override or ("pytest" if pytest_config else None)
        discovery = ("discover", "-s", "tests" if (root / "tests").is_dir() else ".")
        dynamic = project.get("dynamic", [])
        legacy = (
            "setup.py" in files
            or b"[options]" in files.get("setup.cfg", b"")
            or "poetry" in tool
            or any(name in files for name in ("uv.lock", "poetry.lock", "Pipfile", "Pipfile.lock"))
            or any(field in dynamic for field in ("dependencies", "optional-dependencies"))
        )
        return PythonProject(
            _digests(files),
            requirements,
            locked,
            pin,
            SpecifierSet(project.get("requires-python", "")),
            runner,
            discovery,
            (root / "src").is_dir(),
            legacy,
            _name(project.get("name", "")),
        )
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        raise SandboxError(f"Invalid Python environment declaration: {exc}") from exc


def ensure_python_inputs(root: Path, project: PythonProject) -> None:
    if python_input_digests(root) != project.inputs:
        raise SandboxError(
            "Python environment inputs changed after setup. Start a new run with the "
            "updated declarations, lock, or runner configuration in the base workspace."
        )


async def _command(
    runtime: SandboxRuntime, command: list[str], step: str, *, timeout_seconds: float = 30.0
) -> str:
    result = await runtime.exec_command(
        command,
        timeout_seconds=timeout_seconds,
        env={"PIP_CONFIG_FILE": "/dev/null"},
    )
    if result.exit_code != 0:
        detail = (result.stderr.strip() or result.stdout.strip() or "no output")[-1000:]
        raise SandboxError(f"Python setup failed during {step} (exit {result.exit_code}): {detail}")
    return result.stdout


def _active(req: Requirement, env: dict[str, str], extra: str = "") -> bool:
    return req.marker is None or req.marker.evaluate({**env, "extra": extra})


def _check_requirement(req: Requirement, versions: dict[str, str], source: str) -> str:
    name = _name(req.name)
    if name not in versions or not req.specifier.contains(versions[name], prereleases=True):
        actual = versions.get(name, "missing")
        raise SandboxError(f"{source} does not satisfy {req} (found {actual})")
    return name


async def provision_python(
    runtime: SandboxRuntime, project: PythonProject, *, prepared: bool, wheelhouse: bool
) -> tuple[str, dict[str, str], dict[str, str], PythonRunner]:
    output = await _command(runtime, ["python3", "-I", "-c", _PROBE], "interpreter probe")
    env: dict[str, str] = json.loads(output)
    interpreter = env["executable"]
    version = env["python_full_version"]
    pin_matches = not project.python_version or (
        Version(version).release[: len(project.python_version.split("."))]
        == Version(project.python_version).release
    )
    if (
        env["implementation_name"] != "cpython"
        or env["sys_platform"] != "linux"
        or not pin_matches
        or not project.requires_python.contains(version, prereleases=True)
    ):
        raise SandboxError(
            f"Image provides {env['implementation_name']} {version} on {env['sys_platform']}, "
            f"incompatible with Python inputs (.python-version={project.python_version or 'unset'}, "
            f"requires-python={project.requires_python or 'unset'}). Supply a compatible --image."
        )

    active = [req for req, extra in project.requirements if _active(req, env, extra)]
    selected = [entry for entry in project.locked if _active(entry.requirement, env)]
    runner = project.runner or (
        "pytest"
        if any(_name(req.name) == "pytest" for req in active)
        or any(_name(entry.requirement.name) == "pytest" for entry in selected)
        else "unittest"
    )
    if runner == "pytest":
        active.append(Requirement("pytest"))
    if not project.locked:
        if (active or project.needs_prepared_image) and not prepared:
            raise SandboxError(
                "Python project requires a hash-pinned requirements.lock or an explicit prepared --image"
            )
        return interpreter, env, {}, runner

    versions = {_name(entry.requirement.name): entry.version for entry in selected}
    if len(versions) != len(selected):
        raise SandboxError("requirements.lock contains duplicate active pins")
    for req in active:
        _check_requirement(req, versions, "requirements.lock")
    if not selected:
        return interpreter, env, {}, runner

    venv = str(PYTHON_VENV)
    await _command(runtime, [interpreter, "-I", "-m", "venv", venv], "virtual environment creation")
    interpreter = f"{venv}/bin/python"
    # Feed pip only the validated active pins. Repository options never reach pip.
    lock = "\n".join(
        f"{entry.requirement.name}=={entry.version} "
        + " ".join(f"--hash=sha256:{sha}" for sha in entry.hashes)
        for entry in selected
    )
    report_path = str(PYTHON_VENV / "wheel-report.json")
    installer = [
        interpreter,
        "-I",
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "install",
        "--ignore-installed",
        "--no-deps",
        "--require-hashes",
        "--only-binary=:all:",
        "--report",
        report_path,
    ]
    if runtime.config.network_disabled:
        installer.append("--no-index")
        if wheelhouse:
            installer.extend(["--find-links", "/host-cache/wheelhouse"])
    else:
        installer.extend(["--index-url", "https://pypi.org/simple/"])
    writer = (
        "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8')"
    )
    lock_path = str(PYTHON_VENV / "requirements.lock")
    await _command(runtime, [interpreter, "-I", "-c", writer, lock_path, lock], "lock staging")
    await _command(
        runtime, [*installer, "-r", lock_path], "locked wheel installation", timeout_seconds=300
    )
    report = json.loads(await _command(runtime, ["cat", report_path], "wheel hash inspection"))
    hashes = {
        _name(item["metadata"]["name"]): item["download_info"]["archive_info"]["hashes"]["sha256"]
        for item in report["install"]
    }
    if hashes.keys() != versions.keys() or any(
        hashes[_name(entry.requirement.name)] not in entry.hashes for entry in selected
    ):
        raise SandboxError("Could not verify the hashes of all installed Python wheels")
    return interpreter, env, hashes, runner


async def verify_python(
    runtime: SandboxRuntime,
    project: PythonProject,
    interpreter: str,
    env: dict[str, str],
    runner: PythonRunner,
) -> dict[str, str]:
    inventory = json.loads(
        await _command(runtime, [interpreter, "-I", "-c", _INVENTORY], "package inventory")
    )
    records = {_name(name): (version, deps, extras) for name, version, deps, extras in inventory}
    if len(records) != len(inventory):
        raise SandboxError("Python environment contains duplicate installed distributions")
    if project.distribution in records:
        raise SandboxError(
            "The sandbox image must contain dependencies only. Remove the installed workspace project."
        )
    versions = {name: record[0] for name, record in records.items()}
    pending = [(req, extra) for req, extra in project.requirements]
    if runner == "pytest":
        pending.append((Requirement("pytest"), ""))
    pending.extend(
        (entry.requirement, "") for entry in project.locked if _active(entry.requirement, env)
    )
    seen = set()
    for name, (_, dependencies, _) in records.items():
        pending.extend((Requirement(text), "") for text in dependencies)
        seen.add((name, ""))
    # Include transitive requirements enabled by requested extras.
    while pending:
        req, context = pending.pop()
        if not _active(req, env, context):
            continue
        if req.url:
            raise SandboxError(f"Installed dependency {req.name} requires a direct reference")
        name = _check_requirement(req, versions, "Installed Python environment")
        _, dependencies, extras = records[name]
        for extra in req.extras:
            normalized = _name(extra)
            if normalized not in {_name(value) for value in extras}:
                raise SandboxError(f"Installed Python environment does not provide {name}[{extra}]")
            if (name, normalized) not in seen:
                seen.add((name, normalized))
                pending.extend((Requirement(text), normalized) for text in dependencies)
    await _command(
        runtime,
        [interpreter, "-I", "-c", f"import {runner}"],
        f"{runner} availability",
    )
    return versions
