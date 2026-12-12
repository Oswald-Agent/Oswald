"""Read-only review of pipeline artifacts through the LLMClient protocol."""

import asyncio
import json
import re
from pathlib import Path

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from oswald.core.agents.budget import check_dispatch_budget, record_budget_usage
from oswald.core.agents.coder import (
    BudgetGuard,
    EventSink,
    NoOpBudgetGuard,
    NoOpEventSink,
    RunEvent,
)
from oswald.core.agents.compaction import compact_tool_history
from oswald.core.agents.scope import collect_candidate_paths, find_out_of_scope_paths
from oswald.core.agents.telemetry import agent_scope, complete, tool_call
from oswald.core.agents.tool_runner import (
    SHARED_READ_TOOL_NAMES,
    execute_shared_read_tool,
    run_tool_calls_with_read_concurrency,
)
from oswald.core.artifacts.models import (
    CodeChanges,
    CriterionReviewFinding,
    PlanSpec,
    ReviewVerdict,
    ReviewVerdictStatus,
    TestResults,
)
from oswald.core.codeindex.indexer import CodeIndexer
from oswald.core.llm.exceptions import LLMError
from oswald.core.llm.protocol import LLMClient
from oswald.core.llm.types import LLMRequest, Message, Role, StopReason, ToolCall
from oswald.core.tools.coder.read import SHARED_READ_TOOL_DEFINITIONS

logger = structlog.get_logger(component="agent.reviewer")

_DEFAULT_PROMPT_PATH = Path(__file__).parent / "prompts" / "reviewer_system.md"
_JSON_BLOCK_REGEX = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class ReviewerInput(BaseModel):
    """Immutable upstream artifacts delivered to the Reviewer for one attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    attempt: int = Field(default=1, ge=1)
    spec: PlanSpec
    changes: CodeChanges
    test_results: TestResults
    baseline_context: str = ""


class _ReviewResponse(BaseModel):
    """Model-authored fields; task identity and timestamps belong to the caller."""

    model_config = ConfigDict(extra="forbid", strict=True)

    verdict: ReviewVerdictStatus
    tests_only: bool = False
    summary: str = Field(min_length=1)
    blocking_issues: list[str]
    content: str = Field(min_length=1)
    criterion_findings: list[CriterionReviewFinding] = Field(default_factory=list)


class ReviewerAgent:
    """Evaluate a specification, diff, and test report without executing tools.

    Inject an LLMClient and the model identifier from Settings.reviewer_model.
    The caller owns artifact persistence and the separate human approval gate.
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        model: str,
        workspace_root: Path | None = None,
        indexer: CodeIndexer | None = None,
        budget_guard: BudgetGuard | None = None,
        event_sink: EventSink | None = None,
        prompt_path: Path | None = None,
        max_schema_retries: int = 2,
        max_turns: int = 10,
        context_window: int | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        from oswald.core.llm.adapters.providers import resolve_provider_profile

        if not model.strip():
            raise ValueError("Reviewer model must not be blank")
        self.llm = llm
        self.model = model
        self.workspace_root = workspace_root
        self.indexer = indexer
        profile = resolve_provider_profile(self.model)
        self.context_window = (
            context_window if context_window is not None else profile.context_window
        )
        self.max_output_tokens = (
            max_output_tokens if max_output_tokens is not None else profile.default_max_tokens
        )
        self.budget_guard = budget_guard or NoOpBudgetGuard()
        self.event_sink = event_sink if event_sink is not None else NoOpEventSink()
        self.prompt_path = prompt_path or _DEFAULT_PROMPT_PATH
        self.max_schema_retries = max_schema_retries
        self.max_turns = max_turns

    @classmethod
    def _extract_candidates(cls, text: str) -> list[str]:
        """Extract JSON candidates from markdown fences, outer braces, or raw text."""
        clean = text.strip()
        candidates: list[str] = []
        for match in _JSON_BLOCK_REGEX.finditer(clean):
            candidates.append(match.group(1).strip())
        first_brace = clean.find("{")
        last_brace = clean.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            outer = clean[first_brace : last_brace + 1].strip()
            if outer not in candidates:
                candidates.append(outer)
        if clean not in candidates:
            candidates.append(clean)
        return candidates

    @classmethod
    def _extract_json_text(cls, text: str) -> str:
        """Strip markdown code block wrappers or extract outermost JSON object."""
        candidates = cls._extract_candidates(text)
        for cand in candidates:
            try:
                _ReviewResponse.model_validate_json(cand)
                return cand
            except ValidationError:
                continue
        return candidates[0] if candidates else text.strip()

    async def run(self, data: ReviewerInput) -> ReviewVerdict:
        """Run with bounded progress logging and exception-safe timer cleanup."""
        async with agent_scope("reviewer", data.task_id, data.attempt) as progress:
            result = await self._run(data)
            progress.result(result)
            return result

    async def _run(self, data: ReviewerInput) -> ReviewVerdict:
        """Return a validated review for artifacts belonging to the same task.

        Raises:
            BudgetExceededError: The shared budget guard rejects the review attempt.
            ValueError: Task identifiers differ, the completion is incomplete,
                or the verdict contradicts blocking evidence.
            ValidationError: The completion does not match the response schema.
            LLMError: The injected client cannot complete the request.
        """
        spec, changes, test_results = data.spec, data.changes, data.test_results
        if any(artifact.task_id != data.task_id for artifact in (spec, changes, test_results)):
            raise ValueError("Reviewer input artifacts must belong to the same task")

        check_dispatch_budget(self.budget_guard, data.task_id)
        await self.event_sink.emit(
            RunEvent(
                task_id=data.task_id,
                agent="reviewer",
                event_type="reviewer.started",
                attempt=data.attempt,
            )
        )
        test_payload = test_results.model_dump(mode="json")
        # The same dependency inventory can be repeated once per command. Keep the
        # candidate hashes and full evidence on disk, send the environment once.
        if test_results.provenance:
            provenance = test_payload["provenance"]
            for entry in provenance.get("evidence", []):
                if entry.get("environment") == provenance.get("environment"):
                    entry.pop("environment", None)
            if len(test_results.output) > 8000:
                test_payload["output"] = (
                    test_results.output[:2500]
                    + "\n[Middle omitted, full output in test_results.json]\n"
                    + test_results.output[-5000:]
                )
        messages = [
            Message(role=Role.SYSTEM, content=self.prompt_path.read_text(encoding="utf-8")),
            Message(
                role=Role.USER,
                content=json.dumps(
                    {
                        "spec": spec.model_dump(mode="json"),
                        "changes": changes.model_dump(mode="json"),
                        "test_results": test_payload,
                        **(
                            {"original_request": data.baseline_context}
                            if data.baseline_context.strip()
                            else {}
                        ),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            ),
        ]

        review: _ReviewResponse | None = None
        last_schema_error: ValidationError | None = None
        tool_call_history: dict[str, tuple[int, str, str]] = {}
        schema_retries = 0
        max_loop_turns = (
            self.max_turns + self.max_schema_retries
            if self.workspace_root is not None
            else self.max_schema_retries + 1
        )

        for turn in range(1, max_loop_turns + 1):
            if self.workspace_root is not None:
                check_dispatch_budget(self.budget_guard, data.task_id)
                final_turn = turn >= self.max_turns
                messages = compact_tool_history(
                    messages,
                    tool_call_history,
                    turn,
                    context_window=self.context_window,
                    tools=[] if final_turn else SHARED_READ_TOOL_DEFINITIONS,
                    max_output_tokens=self.max_output_tokens,
                )
                if turn == self.max_turns:
                    messages.append(
                        Message(
                            role=Role.USER,
                            content=(
                                "Workspace inspection is finished. No tools are available on this "
                                "final turn. Return the final ReviewVerdict JSON now."
                            ),
                        )
                    )
                tools = [] if final_turn else SHARED_READ_TOOL_DEFINITIONS
            else:
                tools = []

            if schema_retries > 0:
                logger.info(
                    "agent.schema_retry",
                    agent="reviewer",
                    task_id=data.task_id,
                    attempt=data.attempt,
                    retry=schema_retries,
                )
            request = LLMRequest(model=self.model, messages=messages, tools=tools)
            try:
                response = await complete(self.llm, request, turn=turn)
            except LLMError as err:
                if schema_retries > 0 and last_schema_error is not None:
                    raise last_schema_error from err
                raise
            record_budget_usage(self.budget_guard, data.task_id, response, model=self.model)
            await self.event_sink.emit(
                RunEvent(
                    task_id=data.task_id,
                    agent="reviewer",
                    event_type="reviewer.llm_completion",
                    attempt=data.attempt,
                    payload={
                        "stop_reason": str(response.stop_reason),
                        "tool_calls": len(response.tool_calls),
                        "tokens": response.usage.model_dump(),
                    },
                )
            )

            if response.tool_calls:
                if self.workspace_root is None or turn >= self.max_turns:
                    raise ValueError("Reviewer requires a complete response without tool calls")
                ws_root = self.workspace_root
                messages.append(
                    Message(
                        role=Role.ASSISTANT,
                        content=response.content or "",
                        tool_calls=response.tool_calls,
                    )
                )

                async def _run_reviewer_tool(
                    tc: ToolCall,
                    *,
                    root: Path = ws_root,
                ) -> str:
                    with tool_call(tc.name) as tool:
                        if tc.name in SHARED_READ_TOOL_NAMES:
                            try:
                                out, ok = await asyncio.to_thread(
                                    execute_shared_read_tool,
                                    root,
                                    tc,
                                    self.indexer,
                                )
                            except Exception as exc:
                                out, ok = f"Tool Execution Error ({tc.name}): {exc}", False
                        else:
                            out = (
                                f"Error: Tool '{tc.name}' is not allowed for ReviewerAgent. "
                                "Only read-only inspection tools are available."
                            )
                            ok = False
                        tool.success = ok
                    return out

                outputs = await run_tool_calls_with_read_concurrency(
                    response.tool_calls,
                    read_only_names=SHARED_READ_TOOL_NAMES,
                    run_one=_run_reviewer_tool,
                )
                for tc, out in zip(response.tool_calls, outputs, strict=True):
                    target_arg = (
                        tc.arguments.get("file_path")
                        or tc.arguments.get("query")
                        or tc.arguments.get("directory")
                        or tc.arguments.get("symbol_name")
                        or ""
                    )
                    tool_call_history[tc.id] = (turn, tc.name, str(target_arg))
                    messages.append(Message(role=Role.TOOL, content=out, tool_call_id=tc.id))
                continue

            if response.stop_reason != StopReason.END_TURN:
                raise ValueError("Reviewer requires a complete response without tool calls")

            for cand in self._extract_candidates(response.content):
                try:
                    review = _ReviewResponse.model_validate_json(cand)
                    break
                except ValidationError as err:
                    last_schema_error = err

            if review is not None:
                break

            if schema_retries < self.max_schema_retries:
                schema_retries += 1
                messages.append(Message(role=Role.ASSISTANT, content=response.content))
                messages.append(
                    Message(
                        role=Role.USER,
                        content=(
                            f"Review response validation failed: {last_schema_error}. Please return a valid JSON object "
                            "with 'verdict' ('APPROVED', 'CHANGES_REQUESTED', or 'REJECTED'), 'summary', "
                            "'blocking_issues', and 'content'."
                        ),
                    )
                )
                continue
            if last_schema_error is not None:
                raise last_schema_error
            break

        if review is None:
            raise ValueError("Reviewer failed to produce a valid response")
        if not review.summary.strip() or not review.content.strip():
            raise ValueError("Reviewer summary and content must not be blank")
        if any(not issue.strip() for issue in review.blocking_issues):
            raise ValueError("Reviewer blocking issues must not be blank")
        failing_tests = (
            not test_results.passed
            or bool(test_results.execution_error)
            or test_results.exit_code != 0
            or test_results.tests_failed > 0
            or test_results.tests_run <= 0
        )
        if review.verdict == "APPROVED" and failing_tests:
            blocking = list(review.blocking_issues)
            issue = "Changes cannot be approved while tests fail"
            if issue not in blocking:
                blocking.append(issue)
            review = review.model_copy(
                update={
                    "verdict": "CHANGES_REQUESTED",
                    "blocking_issues": blocking,
                }
            )

        if review.verdict == "APPROVED":
            if review.blocking_issues:
                raise ValueError("Reviewer cannot approve changes with blocking issues")
            if changes.status != "COMPLETED":
                raise ValueError("Reviewer cannot approve escalated code changes")
            if spec.has_open_questions or spec.open_questions:
                raise ValueError("Reviewer cannot approve a specification with open questions")
            candidate_paths = collect_candidate_paths(changes.diff, changes.modified_files)
            if not candidate_paths or not changes.diff.strip():
                raise ValueError("Reviewer cannot approve empty code changes")
            out_of_scope = find_out_of_scope_paths(
                candidate_paths,
                target_files=spec.target_files,
                permitted_test_files=test_results.test_files,
                permitted_test_roots=set(spec.test_roots).intersection(test_results.test_roots),
                permitted_test_support=test_results.test_support_files,
            )
            if out_of_scope:
                raise ValueError(
                    "Reviewer cannot approve changes outside the specification targets: "
                    + ", ".join(out_of_scope)
                )
        elif not review.blocking_issues:
            raise ValueError("Reviewer must explain blocking issues when changes are not approved")

        criterion_findings = _resolve_criterion_findings(
            spec.acceptance_criteria,
            test_results,
            review.criterion_findings,
        )
        content = review.content
        if (review.criterion_findings or test_results.criterion_outcomes) and (
            "## Acceptance Criteria" not in content
        ):
            content = (
                content.rstrip() + "\n\n" + _render_criterion_findings_markdown(criterion_findings)
            )

        verdict_data = review.model_dump()
        verdict_data["content"] = content
        verdict_data["criterion_findings"] = criterion_findings
        verdict = ReviewVerdict(task_id=data.task_id, **verdict_data)
        await self.event_sink.emit(
            RunEvent(
                task_id=data.task_id,
                agent="reviewer",
                event_type="reviewer.completed",
                attempt=data.attempt,
                payload={"verdict": verdict.verdict, "blocking_issues": verdict.blocking_issues},
            )
        )
        return verdict


def _resolve_criterion_findings(
    acceptance_criteria: list[str],
    test_results: TestResults,
    reported: list[CriterionReviewFinding],
) -> list[CriterionReviewFinding]:
    """Ensure every acceptance criterion has review findings and associated checks."""
    by_criterion: dict[str, CriterionReviewFinding] = {
        item.criterion: item for item in reported if item.criterion
    }
    test_by_criterion = {
        item.criterion: item for item in test_results.criterion_outcomes if item.criterion
    }

    ordered_criteria = list(acceptance_criteria)
    for key in by_criterion:
        if key not in ordered_criteria:
            ordered_criteria.append(key)
    for key in test_by_criterion:
        if key not in ordered_criteria:
            ordered_criteria.append(key)

    resolved: list[CriterionReviewFinding] = []
    seen: set[str] = set()
    for criterion in ordered_criteria:
        if not criterion or criterion in seen:
            continue
        seen.add(criterion)
        existing = by_criterion.get(criterion)
        test_evidence = test_by_criterion.get(criterion)
        if existing is not None:
            checks = list(existing.checks)
            if not checks and test_evidence is not None:
                checks = list(test_evidence.checks)
            gaps = list(existing.gaps)
            if not gaps and test_evidence is not None:
                if test_evidence.unverified_reason:
                    gaps.append(test_evidence.unverified_reason)
                gaps.extend(test_evidence.missing_case_gaps)
            resolved.append(
                CriterionReviewFinding(
                    criterion=criterion,
                    outcome=existing.outcome,
                    checks=checks,
                    findings=list(existing.findings),
                    gaps=gaps,
                )
            )
        elif test_evidence is not None:
            gaps = []
            if test_evidence.unverified_reason:
                gaps.append(test_evidence.unverified_reason)
            gaps.extend(test_evidence.missing_case_gaps)
            resolved.append(
                CriterionReviewFinding(
                    criterion=criterion,
                    outcome=test_evidence.outcome,
                    checks=list(test_evidence.checks),
                    findings=[],
                    gaps=gaps,
                )
            )
        else:
            resolved.append(
                CriterionReviewFinding(
                    criterion=criterion,
                    outcome="UNVERIFIED",
                    checks=[],
                    findings=[],
                    gaps=["Not exercised by any reported test check."],
                )
            )
    return resolved


def _render_criterion_findings_markdown(findings: list[CriterionReviewFinding]) -> str:
    """Render per-criterion review findings and checks as a markdown section."""
    lines = ["## Acceptance Criteria"]
    for item in findings:
        lines.append(f"- **{item.criterion}** — `{item.outcome}`")
        if item.checks:
            lines.append(f"  - Checks: {', '.join(item.checks)}")
        if item.findings:
            lines.append(f"  - Findings: {'; '.join(item.findings)}")
        if item.gaps:
            lines.append(f"  - Gaps: {'; '.join(item.gaps)}")
    return "\n".join(lines)
