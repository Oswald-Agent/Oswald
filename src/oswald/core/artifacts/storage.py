"""Storage protocols and implementations for OSWALD pipeline artifacts.

Architecture Rules:
    - Zero imports of sqlalchemy or ORM models.
    - Pure Python stdlib and Pydantic.
    - Versioned, content-addressed append-only lineage with optimistic concurrency.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from oswald.core.artifacts.models import ArtifactRef, Provenance


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when an artifact reference or version is not found in store."""


class ArtifactConcurrencyError(ValueError):
    """Raised when expected_parent does not match latest artifact version."""


class ArtifactCorruptionError(ValueError):
    """Raised when a saved artifact payload or lineage fails integrity verification."""


def atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    """Atomically write text to ``path`` via a same-directory temp file, fsync, and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content.encode(encoding))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _compute_canonical_dict_sha256(data: dict[str, object]) -> str:
    """Compute SHA-256 of a JSON object excluding ``created_at``."""
    normalized = dict(data)
    normalized.pop("created_at", None)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _verify_payload_integrity[T: BaseModel](
    raw_text: str,
    ref: ArtifactRef,
    model_cls: type[T],
    *,
    location: str,
) -> T:
    """Validate JSON shape and verify the payload hash against ``ref.sha256``."""
    try:
        raw_data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ArtifactCorruptionError(
            f"Corrupted artifact JSON for ({ref.task_id}, {ref.name}) v{ref.version} at {location}: {exc}"
        ) from exc
    if not isinstance(raw_data, dict):
        raise ArtifactCorruptionError(
            f"Corrupted artifact payload for ({ref.task_id}, {ref.name}) v{ref.version} at {location}: expected JSON object"
        )
    try:
        artifact = model_cls.model_validate(raw_data)
    except ValidationError as exc:
        raise ArtifactCorruptionError(
            f"Artifact schema validation failed for ({ref.task_id}, {ref.name}) v{ref.version} at {location}: {exc}"
        ) from exc

    raw_sha = _compute_canonical_dict_sha256(raw_data)
    model_sha = compute_artifact_sha256(artifact)
    if raw_sha != ref.sha256 and model_sha != ref.sha256:
        raise ArtifactCorruptionError(
            f"Artifact payload hash mismatch for ({ref.task_id}, {ref.name}) v{ref.version} at {location}: "
            f"expected {ref.sha256[:12]}, got {raw_sha[:12]}"
        )
    artifact_task_id = getattr(artifact, "task_id", ref.task_id)
    if artifact_task_id != ref.task_id:
        raise ArtifactCorruptionError(
            f"Artifact task_id mismatch for ({ref.task_id}, {ref.name}) v{ref.version} at {location}: "
            f"found '{artifact_task_id}'"
        )
    return artifact


def compute_artifact_sha256(artifact: BaseModel) -> str:
    """Compute deterministic SHA-256 hash of canonical artifact JSON excluding created_at."""
    data = artifact.model_dump(mode="json")
    data.pop("created_at", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@runtime_checkable
class ArtifactStore(Protocol):
    """Protocol defining persistence and lineage operations for pipeline stage artifacts."""

    async def save(
        self,
        task_id: str,
        name: str,
        artifact: BaseModel,
        *,
        produced_by: Provenance | None = None,
        inputs: Sequence[ArtifactRef] = (),
        expected_parent: str | None = None,
    ) -> ArtifactRef:
        """Persist an artifact version with lineage and return its content-addressed reference."""
        ...

    async def load[T: BaseModel](self, ref: ArtifactRef, model_cls: type[T]) -> T:
        """Load and validate an artifact by content-addressed reference."""
        ...

    async def load_latest[T: BaseModel](self, task_id: str, name: str, model_cls: type[T]) -> T:
        """Load and validate the latest version of an artifact by task_id and name."""
        ...

    async def latest(self, task_id: str, name: str) -> ArtifactRef | None:
        """Retrieve the latest ArtifactRef for a task and artifact name."""
        ...

    async def history(self, task_id: str, name: str) -> list[ArtifactRef]:
        """Retrieve chronological history of ArtifactRefs for a task and artifact name."""
        ...

    async def exists(self, task_id: str, name: str) -> bool:
        """Check whether at least one version of an artifact exists."""
        ...


class _VersionRecord:
    def __init__(
        self,
        ref: ArtifactRef,
        payload: str,
        produced_by: Provenance,
        inputs: list[ArtifactRef],
        parent_sha256: str | None,
    ) -> None:
        self.ref = ref
        self.payload = payload
        self.produced_by = produced_by
        self.inputs = inputs
        self.parent_sha256 = parent_sha256


class InMemoryArtifactStore:
    """In-memory append-only artifact store for testing and fast local execution."""

    def __init__(self) -> None:
        self._history: dict[tuple[str, str], list[_VersionRecord]] = {}
        self._by_ref: dict[tuple[str, str, int, str], str] = {}

    async def save(
        self,
        task_id: str,
        name: str,
        artifact: BaseModel,
        *,
        produced_by: Provenance | None = None,
        inputs: Sequence[ArtifactRef] = (),
        expected_parent: str | None = None,
    ) -> ArtifactRef:
        key = (task_id, name)
        history = self._history.setdefault(key, [])
        sha = compute_artifact_sha256(artifact)
        payload = artifact.model_dump_json(indent=2)
        provenance = produced_by or Provenance(agent="unknown")

        # Deduplication check: identical output is an idempotent no-op
        if history and history[-1].ref.sha256 == sha:
            return history[-1].ref

        # Optimistic concurrency check
        if expected_parent is not None:
            if not history:
                raise ArtifactConcurrencyError(
                    f"Expected parent '{expected_parent}' but no prior versions exist for ({task_id}, {name})"
                )
            if history[-1].ref.sha256 != expected_parent:
                raise ArtifactConcurrencyError(
                    f"Parent mismatch for ({task_id}, {name}): expected '{expected_parent}', current is '{history[-1].ref.sha256}'"
                )

        version = len(history) + 1
        ref = ArtifactRef(task_id=task_id, name=name, version=version, sha256=sha)
        parent_sha = history[-1].ref.sha256 if history else None

        record = _VersionRecord(
            ref=ref,
            payload=payload,
            produced_by=provenance,
            inputs=list(inputs),
            parent_sha256=parent_sha,
        )
        history.append(record)
        self._by_ref[(task_id, name, version, sha)] = payload
        return ref

    async def load[T: BaseModel](self, ref: ArtifactRef, model_cls: type[T]) -> T:
        ref_key = (ref.task_id, ref.name, ref.version, ref.sha256)
        if ref_key not in self._by_ref:
            raise ArtifactNotFoundError(
                f"Artifact version {ref.version} ({ref.sha256[:8]}) not found for ({ref.task_id}, {ref.name})"
            )
        return _verify_payload_integrity(
            self._by_ref[ref_key],
            ref,
            model_cls,
            location=f"in-memory ({ref.task_id}, {ref.name}, v{ref.version})",
        )

    async def load_latest[T: BaseModel](self, task_id: str, name: str, model_cls: type[T]) -> T:
        lat = await self.latest(task_id, name)
        if lat is None:
            raise ArtifactNotFoundError(f"No artifact found for ({task_id}, {name})")
        return await self.load(lat, model_cls)

    async def latest(self, task_id: str, name: str) -> ArtifactRef | None:
        records = self._history.get((task_id, name), [])
        return records[-1].ref if records else None

    async def history(self, task_id: str, name: str) -> list[ArtifactRef]:
        return [r.ref for r in self._history.get((task_id, name), [])]

    async def exists(self, task_id: str, name: str) -> bool:
        return bool(self._history.get((task_id, name)))


class FileSystemArtifactStore:
    """Stores versioned artifacts and lineage metadata on the local filesystem."""

    def __init__(self, base_dir: Path | str = "runs") -> None:
        self.base_dir = Path(base_dir).resolve()

    def _dir_for(self, task_id: str, name: str) -> Path:
        return self.base_dir / task_id / name

    def _lineage_path(self, task_id: str, name: str) -> Path:
        return self._dir_for(task_id, name) / "_lineage.json"

    def path_for(self, ref: ArtifactRef) -> Path:
        """Return the versioned file used to store a validated artifact reference."""
        return self._dir_for(ref.task_id, ref.name) / f"v{ref.version}_{ref.sha256[:12]}.json"

    def _read_lineage_sync(self, task_id: str, name: str) -> list[dict[str, object]]:
        lineage_file = self._lineage_path(task_id, name)
        if not lineage_file.is_file():
            return []
        try:
            raw = lineage_file.read_text(encoding="utf-8")
            entries = json.loads(raw)
        except (json.JSONDecodeError, OSError) as exc:
            raise ArtifactCorruptionError(
                f"Corrupted lineage metadata for ({task_id}, {name}) at {lineage_file}: {exc}"
            ) from exc
        if not isinstance(entries, list):
            raise ArtifactCorruptionError(
                f"Corrupted lineage metadata for ({task_id}, {name}) at {lineage_file}: expected a JSON list"
            )
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict) or "ref" not in entry:
                raise ArtifactCorruptionError(
                    f"Corrupted lineage entry #{index + 1} for ({task_id}, {name}) at {lineage_file}"
                )
            try:
                ref = ArtifactRef.model_validate(entry["ref"])
            except ValidationError as exc:
                raise ArtifactCorruptionError(
                    f"Invalid lineage reference #{index + 1} for ({task_id}, {name}) at {lineage_file}: {exc}"
                ) from exc
            if ref.task_id != task_id or ref.name != name:
                raise ArtifactCorruptionError(
                    f"Mismatched lineage reference #{index + 1} at {lineage_file}: "
                    f"expected ({task_id}, {name}), found ({ref.task_id}, {ref.name})"
                )
        return entries

    def _write_lineage_sync(
        self, task_id: str, name: str, entries: list[dict[str, object]]
    ) -> None:
        atomic_write_text(
            self._lineage_path(task_id, name),
            json.dumps(entries, indent=2),
            encoding="utf-8",
        )

    async def save(
        self,
        task_id: str,
        name: str,
        artifact: BaseModel,
        *,
        produced_by: Provenance | None = None,
        inputs: Sequence[ArtifactRef] = (),
        expected_parent: str | None = None,
    ) -> ArtifactRef:
        def _save_sync() -> ArtifactRef:
            entries = self._read_lineage_sync(task_id, name)
            sha = compute_artifact_sha256(artifact)
            payload = artifact.model_dump_json(indent=2)
            provenance = produced_by or Provenance(agent="unknown")

            # Deduplication
            if entries:
                last_ref_raw = entries[-1].get("ref")
                if isinstance(last_ref_raw, dict) and last_ref_raw.get("sha256") == sha:
                    return ArtifactRef.model_validate(last_ref_raw)

            # Optimistic concurrency check
            if expected_parent is not None:
                if not entries:
                    raise ArtifactConcurrencyError(
                        f"Expected parent '{expected_parent}' but no prior versions exist for ({task_id}, {name})"
                    )
                last_ref_raw = entries[-1].get("ref")
                last_sha = last_ref_raw.get("sha256") if isinstance(last_ref_raw, dict) else None
                if last_sha != expected_parent:
                    raise ArtifactConcurrencyError(
                        f"Parent mismatch for ({task_id}, {name}): expected '{expected_parent}', current is '{last_sha}'"
                    )

            version = len(entries) + 1
            ref = ArtifactRef(task_id=task_id, name=name, version=version, sha256=sha)
            last_ref_raw = entries[-1].get("ref") if entries else None
            parent_sha = (
                str(last_ref_raw["sha256"])
                if isinstance(last_ref_raw, dict) and "sha256" in last_ref_raw
                else None
            )

            target_file = self.path_for(ref)
            atomic_write_text(target_file, payload, encoding="utf-8")

            entries.append(
                {
                    "ref": ref.model_dump(),
                    "produced_by": provenance.model_dump(),
                    "inputs": [i.model_dump() for i in inputs],
                    "parent_sha256": parent_sha,
                }
            )
            self._write_lineage_sync(task_id, name, entries)
            return ref

        return await asyncio.to_thread(_save_sync)

    async def load[T: BaseModel](self, ref: ArtifactRef, model_cls: type[T]) -> T:
        def _load_sync() -> T:
            target_file = self.path_for(ref)
            if not target_file.is_file():
                raise ArtifactNotFoundError(
                    f"Artifact file not found for version {ref.version} ({ref.sha256[:8]}) at {target_file}"
                )
            try:
                raw_text = target_file.read_text(encoding="utf-8")
            except OSError as exc:
                raise ArtifactCorruptionError(
                    f"Unreadable artifact file for ({ref.task_id}, {ref.name}) v{ref.version} at {target_file}: {exc}"
                ) from exc
            return _verify_payload_integrity(raw_text, ref, model_cls, location=str(target_file))

        return await asyncio.to_thread(_load_sync)

    async def load_latest[T: BaseModel](self, task_id: str, name: str, model_cls: type[T]) -> T:
        lat = await self.latest(task_id, name)
        if lat is None:
            raise ArtifactNotFoundError(f"No artifact found for ({task_id}, {name})")
        return await self.load(lat, model_cls)

    async def latest(self, task_id: str, name: str) -> ArtifactRef | None:
        def _latest_sync() -> ArtifactRef | None:
            entries = self._read_lineage_sync(task_id, name)
            return ArtifactRef.model_validate(entries[-1]["ref"]) if entries else None

        return await asyncio.to_thread(_latest_sync)

    async def history(self, task_id: str, name: str) -> list[ArtifactRef]:
        def _history_sync() -> list[ArtifactRef]:
            entries = self._read_lineage_sync(task_id, name)
            return [ArtifactRef.model_validate(e["ref"]) for e in entries]

        return await asyncio.to_thread(_history_sync)

    async def exists(self, task_id: str, name: str) -> bool:
        def _exists_sync() -> bool:
            return bool(self._read_lineage_sync(task_id, name))

        return await asyncio.to_thread(_exists_sync)
