"""Immutable artifact schemas for OSWALD pipeline handoffs.

Each artifact represents the immutable output of a pipeline stage.
Architecture Rules:
    - Pure Pydantic v2 schemas.
    - Zero imports of sqlalchemy or ORM models.
    - Control fields are parsed for state machine routing; markdown content
      is preserved as raw text for downstream agent prompts.
"""

from datetime import UTC, datetime
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


class BaseArtifact(BaseModel):
    """Base model enforcing strict validation and immutability for all artifacts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    task_id: str = Field(description="Unique task or run correlation identifier")
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="ISO 8601 UTC timestamp of artifact creation",
    )


def _validate_plan_file_path(value: str) -> str:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not path.name
        or path.is_absolute()
        or PureWindowsPath(value).anchor
        or ".." in path.parts
        or "\0" in value
        or value.endswith("/")
    ):
        raise ValueError("Expected a workspace-relative file path")
    if any(part.casefold() == ".git" for part in path.parts):
        raise ValueError("Paths targeting .git metadata are forbidden")
    return value


PlanFilePath = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True),
    AfterValidator(_validate_plan_file_path),
]


class TaskItem(BaseModel):
    """Discrete sub-task produced by Planner inside PlanSpec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int = Field(ge=1, description="1-indexed step number")
    description: str = Field(min_length=1, description="Description of the task")
    target_file: PlanFilePath | None = Field(
        default=None, description="Relative file path for edit actions, null for a read-only check"
    )
    action: Literal["create", "modify", "delete", "check"] = Field(
        description="File edit action or read-only check"
    )
    details: str = Field(default="", description="Optional additional instructions or context")

    @model_validator(mode="after")
    def validate_action_target(self) -> Self:
        if self.action == "check":
            if self.target_file is not None:
                raise ValueError("Read-only checks cannot have a target_file")
        elif self.target_file is None:
            raise ValueError("Edit tasks require a target_file")
        return self


class DependencySpec(BaseModel):
    """Declarative dependency declaration produced by Planner inside PlanSpec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ecosystem: str = Field(
        min_length=1, description="Target language ecosystem (e.g. python, node, go, rust)"
    )
    package: str = Field(min_length=1, description="Dependency package name or specifier")
    version: str | None = Field(default=None, description="Optional version constraint")


def _canonical_plan_path(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).as_posix()


CanonicalPlanPath = Annotated[PlanFilePath, AfterValidator(_canonical_plan_path)]


TestOperation = Literal["add", "modify", "delete"]


class TestAmendmentApproval(BaseModel):
    """A human-approved change to verification inputs."""

    __test__ = False
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: CanonicalPlanPath
    operation: TestOperation
    baseline_sha256: str = Field(pattern=r"^(?:[0-9a-f]{64})?$")
    reason: str = Field(min_length=1)
    criterion: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_baseline(self) -> Self:
        if bool(self.baseline_sha256) == (self.operation == "add"):
            raise ValueError("A baseline digest is required for modifications and deletions")
        return self


class PlanSpec(BaseArtifact):
    """Planner Agent output artifact (spec.md contract).

    Control fields:
        target_files: Whitelist of files to touch, enforcing sandbox boundaries.
        tasks: Ordered list of discrete implementation tasks.
        has_open_questions: Flag allowing the state machine to pause for human clarification.
    Raw content:
        content: Markdown specification passed directly into Coder prompt.
    """

    summary: str = Field(
        min_length=1,
        description="One-sentence executive summary of the planned work",
    )
    target_files: list[PlanFilePath] = Field(
        default_factory=list,
        description="List of file paths authorized for creation, modification, or deletion",
    )
    runner_manifest_paths: list[CanonicalPlanPath] = Field(default_factory=list)
    test_roots: list[CanonicalPlanPath] = Field(default_factory=list)
    test_amendments: list[TestAmendmentApproval] = Field(default_factory=list)
    tasks: list[TaskItem] = Field(
        default_factory=list,
        description="Ordered sequence of implementation sub-tasks",
    )
    acceptance_criteria: list[str] = Field(
        default_factory=list,
        description="Specific verifiable requirements for completion",
    )
    has_open_questions: bool = Field(
        default=False,
        description="True if planning cannot proceed without human clarification",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Unresolved questions for the requester if has_open_questions is True",
    )
    dependencies: list[DependencySpec] = Field(
        default_factory=list,
        description="Declarative package dependencies to install into workspace during setup turn",
    )
    content: str = Field(
        min_length=1,
        description="Full markdown specification (spec.md) passed to Coder",
    )

    def model_post_init(self, __context: object) -> None:
        paths = [approval.path for approval in self.test_amendments]
        if len(paths) != len(set(paths)):
            raise ValueError("Each test amendment needs a unique path")
        for approval in self.test_amendments:
            if approval.criterion not in self.acceptance_criteria:
                raise ValueError("Test amendments must reference a plan acceptance criterion")
        if self.target_files and self.tasks:
            allowed = set(self.target_files)
            for t in self.tasks:
                if t.target_file is not None and t.target_file not in allowed:
                    raise ValueError(
                        f"Task target_file '{t.target_file}' not permitted by target_files whitelist"
                    )


CodeChangesStatus = Literal["COMPLETED", "ESCALATED", "TEST_ONLY"]


class CodeChanges(BaseArtifact):
    """Coder Agent output artifact (changes.md + diff contract).

    Control fields:
        status: Execution status. TEST_ONLY defers all edits to Tester.
        modified_files: Actual files created or edited in the sandbox.
        deviations: Intentional deviations from specification with technical justification.
        known_limitations: Unimplemented edge cases or limitations.
        test_attention: Areas requiring focused testing by Tester.
        dependency_changes: Manifests or lockfiles modified during implementation.
        escalation: Rationale if execution could not complete.
    Raw content:
        diff: Standard unified git diff of code changes.
        content: Markdown summary (changes.md) explaining implementation decisions.
    """

    status: CodeChangesStatus = Field(
        default="COMPLETED",
        description="Execution status (COMPLETED, ESCALATED, or TEST_ONLY)",
    )
    summary: str = Field(
        min_length=1,
        description="Summary of the code changes implemented or escalation reason",
    )
    modified_files: list[str] = Field(
        default_factory=list,
        description="List of files that were modified or created",
    )
    diff: str = Field(
        default="",
        description="Unified git diff representing the changes made in sandbox",
    )
    content: str = Field(
        min_length=1,
        description="Full markdown change log (changes.md) for Tester and Reviewer",
    )
    deviations: list[str] = Field(
        default_factory=list,
        description="Deviations from spec with rationale",
    )
    known_limitations: list[str] = Field(
        default_factory=list,
        description="Known edge cases or limitations",
    )
    test_attention: list[str] = Field(
        default_factory=list,
        description="Areas the Tester should specifically verify",
    )
    dependency_changes: list[str] = Field(
        default_factory=list,
        description="Dependencies or manifests touched",
    )
    escalation: str | None = Field(
        default=None,
        description="Reason for escalation if status is ESCALATED",
    )

    def model_post_init(self, __context: object) -> None:
        if self.status == "COMPLETED":
            if not self.modified_files:
                raise ValueError("COMPLETED CodeChanges requires at least one modified file")
            if not self.diff:
                raise ValueError("COMPLETED CodeChanges requires a non-empty diff")
            if self.escalation is not None:
                raise ValueError("COMPLETED CodeChanges must not set escalation")
        elif self.status == "TEST_ONLY":
            if self.modified_files or self.diff or self.escalation is not None:
                raise ValueError("TEST_ONLY handoff cannot contain edits or escalation")
        elif self.status == "ESCALATED" and (not self.escalation or not self.escalation.strip()):
            raise ValueError("ESCALATED CodeChanges requires a non-empty escalation message")


FindingSource = Literal["tester", "reviewer"]
FindingSeverity = Literal["blocker", "major", "minor"]


class Finding(BaseModel):
    """Structured finding emitted by Tester or Reviewer on fix loops."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: FindingSource = Field(description="Originating agent reporting this finding")
    severity: FindingSeverity = Field(description="Severity classification of the defect")
    problem: str = Field(min_length=1, description="Concise description of the observed defect")
    location: str | None = Field(default=None, description="Optional path:line location pointer")
    test_id: str | None = Field(default=None, description="Identifier of failing test (Tester)")
    why_it_matters: str = Field(default="", description="Impact or rationale for fixing this issue")
    expected_correction: str = Field(default="", description="Prescribed fix or expected behavior")
    evidence: str | None = Field(
        default=None,
        max_length=500,
        description="Short assertion failure or snippet (<= 500 chars)",
    )


class ArtifactRef(BaseModel):
    """Content-addressed reference to an immutable artifact version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(description="Task identifier associated with artifact")
    name: str = Field(description="Logical artifact name (e.g. 'spec', 'code_changes')")
    version: int = Field(ge=1, description="Monotonically increasing version number")
    sha256: str = Field(description="Hexadecimal SHA-256 hash of canonical artifact payload")


class Provenance(BaseModel):
    """Execution provenance metadata recording who produced an artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent: str = Field(description="Agent identifier (e.g. 'coder', 'planner')")
    attempt: int = Field(default=1, ge=1, description="Attempt number for fix loop")
    model: str = Field(default="", description="LLM model identifier used")
    prompt_version: str = Field(default="", description="Version or hash of system prompt")
    sandbox_image_digest: str = Field(default="", description="Digest of sandbox container image")


class ResolvedEnvironment(BaseModel):
    """Resolved sandbox execution environment metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image: str = Field(default="", description="Resolved container image name or tag")
    image_digest: str = Field(default="", description="Resolved container image digest or ID")
    network_disabled: bool = Field(
        default=True,
        description="Whether network access was disabled during execution",
    )
    setup_hash: str = Field(
        default="",
        description="Deterministic digest of dependency and environment setup inputs",
    )
    policy_version: int = 0
    interpreter: str = ""
    python_version: str = ""
    platform: str = ""
    dependency_inputs: dict[str, str] = Field(default_factory=dict)
    packages: dict[str, str] = Field(default_factory=dict)
    wheel_hashes: dict[str, str] = Field(default_factory=dict)
    python_runner: Literal["pytest", "unittest"] | None = None
    discovery: list[str] = Field(default_factory=list)
    source_layout: bool = False


class CommandEvidence(BaseModel):
    """Immutable record of an authorized test command execution bound to a candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_commit: str = Field(default="", description="Base commit SHA for the candidate")
    candidate_hash: str = Field(description="Workspace state digest when command completed")
    command: list[str] = Field(description="Authorized command argument list executed")
    environment: ResolvedEnvironment = Field(
        description="Resolved execution environment in which the command ran"
    )
    exit_code: int = Field(description="Process exit code")
    duration_seconds: float = Field(
        ge=0.0, default=0.0, description="Execution duration in seconds"
    )
    tests_run: int = Field(ge=0, default=0, description="Tests executed by this command")
    tests_failed: int = Field(ge=0, default=0, description="Tests failed in this command")
    execution_error: str | None = Field(
        default=None,
        description="Runtime or sandbox error if execution failed abnormally",
    )
    stale: bool = Field(
        default=False,
        description="True if workspace changed after this command ran",
    )


class TestProvenance(BaseModel):
    """Candidate and environment provenance binding for TestResults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_commit: str = Field(default="", description="Base commit SHA for the candidate")
    candidate_hash: str = Field(description="Final workspace state digest after test execution")
    environment: ResolvedEnvironment = Field(
        description="Resolved execution environment used for testing"
    )
    evidence: list[CommandEvidence] = Field(
        default_factory=list,
        description="Recorded test command executions with per-run provenance",
    )


class ReviewProvenance(BaseModel):
    """Candidate and evidence provenance binding for ReviewVerdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_commit: str = Field(default="", description="Base commit SHA for the reviewed candidate")
    candidate_hash: str = Field(
        default="",
        description="Workspace state digest of the reviewed candidate",
    )
    diff_sha256: str = Field(description="SHA-256 digest of the reviewed unified diff")
    test_results_sha256: str = Field(
        default="",
        description="SHA-256 digest of the TestResults artifact evaluated by Reviewer",
    )


CriterionOutcomeStatus = Literal["VERIFIED", "FAILED", "UNVERIFIED"]


class CriterionCheckEvidence(BaseModel):
    """Verification outcome and test evidence for a single acceptance criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion: str = Field(min_length=1, description="Acceptance criterion text")
    outcome: CriterionOutcomeStatus = Field(
        description="Verification outcome for this criterion",
    )
    checks: list[str] = Field(
        default_factory=list,
        description="Test checks (names, files, or commands) that exercised this criterion",
    )
    baseline_checks: list[str] = Field(
        default_factory=list,
        description="Existing baseline tests that exercised this criterion",
    )
    generated_checks: list[str] = Field(
        default_factory=list,
        description="Tester-generated tests that exercised this criterion",
    )
    evidence: str = Field(
        default="",
        description="Observed evidence and outcome summary for this criterion",
    )
    unverified_reason: str = Field(
        default="",
        description="Why the criterion remains unverified, if outcome is UNVERIFIED",
    )
    failure_cases: list[str] = Field(
        default_factory=list,
        description="Evidence for negative/failure cases exercised for this criterion",
    )
    boundary_cases: list[str] = Field(
        default_factory=list,
        description="Evidence for boundary/edge cases exercised for this criterion",
    )
    regression_cases: list[str] = Field(
        default_factory=list,
        description="Evidence for regression cases exercised for this criterion",
    )
    missing_case_gaps: list[str] = Field(
        default_factory=list,
        description="Explicit gaps for missing failure, boundary, or regression cases",
    )


class CriterionReviewFinding(BaseModel):
    """Reviewer findings and associated checks for a single acceptance criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion: str = Field(min_length=1, description="Acceptance criterion text")
    outcome: CriterionOutcomeStatus = Field(
        description="Verification outcome for this criterion",
    )
    checks: list[str] = Field(
        default_factory=list,
        description="Test checks associated with this criterion",
    )
    findings: list[str] = Field(
        default_factory=list,
        description="Review findings associated with this criterion",
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="Unverified reasons or missing case gaps for this criterion",
    )


class TestAmendmentEvidence(BaseModel):
    """Host-observed change and the comparable original and amended executions."""

    __test__ = False
    model_config = ConfigDict(extra="forbid", frozen=True)

    approval: TestAmendmentApproval
    amended_sha256: str | None
    original: CommandEvidence | None = None
    amended: CommandEvidence | None = None


class TestResults(BaseArtifact):
    """Tester Agent output artifact (test-results.md contract).

    Control fields:
        passed: Deterministic boolean deciding whether the run proceeds or loops back.
        exit_code: Process exit code from the test suite runner.
        tests_run / tests_failed: Quantitative metrics for observability and thresholds.
    Raw content:
        output: Raw stdout and stderr output from the test execution.
        content: Markdown report (test-results.md) explaining test coverage and edge cases.
    """

    __test__ = False

    passed: bool = Field(
        description="Whether all tests executed cleanly and passed",
    )
    exit_code: int = Field(
        default=0,
        description="Exit status code returned by the test runner process",
    )
    test_executions: int = Field(default=0, ge=0)
    unique_tests: int | None = Field(default=None, ge=0)
    tests_run: int = Field(
        ge=0,
        default=0,
        description="Total number of tests executed",
    )
    tests_failed: int = Field(
        ge=0,
        default=0,
        description="Number of failed tests",
    )
    execution_error: str | None = Field(
        default=None,
        description="Infrastructure or agent failure; not a correctable test failure",
    )
    test_amendments: list[TestAmendmentEvidence] = Field(default_factory=list)
    test_support_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(
        default_factory=list,
        description="Test files created, updated, or executed",
    )
    test_roots: list[str] = Field(
        default_factory=list,
        description="Validated custom test roots used by Tester",
    )
    output: str = Field(
        default="",
        description="Raw terminal stdout/stderr output from the test execution",
    )
    content: str = Field(
        min_length=1,
        description="Full markdown report (test-results.md) for Reviewer",
    )
    provenance: TestProvenance | None = Field(
        default=None,
        description="Candidate and environment provenance for test evidence",
    )
    criterion_outcomes: list[CriterionCheckEvidence] = Field(
        default_factory=list,
        description="Per-criterion verification outcomes and test evidence",
    )


ReviewVerdictStatus = Literal["APPROVED", "CHANGES_REQUESTED", "REJECTED"]


class ReviewVerdict(BaseArtifact):
    """Reviewer Agent output artifact (review.md contract).

    Control fields:
        verdict: Routing decision for the state machine (unlocks approval gate if APPROVED).
        blocking_issues: Explicit list of blocking defects if not approved.
    Raw content:
        content: Markdown review report (review.md) surfaced to human reviewer and PR.
    """

    tests_only: bool = False
    verdict: ReviewVerdictStatus = Field(
        description="Final evaluation status for the code changes",
    )
    summary: str = Field(
        min_length=1,
        description="Executive summary of the review findings",
    )
    blocking_issues: list[str] = Field(
        default_factory=list,
        description="List of blocking concerns if changes were requested or rejected",
    )
    content: str = Field(
        min_length=1,
        description="Full markdown evaluation report (review.md) for human technical sign-off",
    )
    provenance: ReviewProvenance | None = Field(
        default=None,
        description="Candidate and evidence provenance evaluated by Reviewer",
    )
    criterion_findings: list[CriterionReviewFinding] = Field(
        default_factory=list,
        description="Per-criterion review findings and associated checks",
    )
