"""Core artifacts package.

Responsibility:
    Pydantic schemas and a storage Protocol for agent artifact passing.

Forbidden imports:
    Must not import from `oswald.api`, `oswald.workers`, `oswald.db`, or `sqlalchemy`.
"""

from oswald.core.artifacts.identifiers import generate_task_id, uuid7
from oswald.core.artifacts.models import (
    ArtifactRef,
    BaseArtifact,
    CodeChanges,
    CodeChangesStatus,
    CriterionCheckEvidence,
    CriterionOutcomeStatus,
    CriterionReviewFinding,
    DependencySpec,
    Finding,
    FindingSeverity,
    FindingSource,
    PlanSpec,
    Provenance,
    ReviewVerdict,
    ReviewVerdictStatus,
    TaskItem,
    TestResults,
)
from oswald.core.artifacts.storage import (
    ArtifactConcurrencyError,
    ArtifactCorruptionError,
    ArtifactNotFoundError,
    ArtifactStore,
    FileSystemArtifactStore,
    InMemoryArtifactStore,
    atomic_write_text,
    compute_artifact_sha256,
)

__all__ = [
    "ArtifactConcurrencyError",
    "ArtifactCorruptionError",
    "ArtifactNotFoundError",
    "ArtifactRef",
    "ArtifactStore",
    "BaseArtifact",
    "CodeChanges",
    "CodeChangesStatus",
    "CriterionCheckEvidence",
    "CriterionOutcomeStatus",
    "CriterionReviewFinding",
    "DependencySpec",
    "FileSystemArtifactStore",
    "Finding",
    "FindingSeverity",
    "FindingSource",
    "InMemoryArtifactStore",
    "PlanSpec",
    "Provenance",
    "ReviewVerdict",
    "ReviewVerdictStatus",
    "TaskItem",
    "TestResults",
    "atomic_write_text",
    "compute_artifact_sha256",
    "generate_task_id",
    "uuid7",
]
