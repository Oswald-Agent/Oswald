"""Render persisted metrics without accessing the provider or sandbox."""

from math import ceil
from statistics import mean, median

from oswald.core.orchestrator.pipeline import RunResult


def dashboard(result: RunResult) -> str:
    m = result.metrics

    def seconds(n: float | None) -> str:
        return f"{n:.3f}" if n is not None else "-"

    latency = sorted(m.response_seconds)
    p95 = latency[ceil(0.95 * len(latency)) - 1] if latency else None
    lines = [
        f"OSWALD  {result.task_id}  {result.status}  {result.workspace_kind}",
        f"Pipeline {m.elapsed_seconds:.2f}s   Model wait {m.model_wait_seconds:.2f}s   Tools {m.tool_seconds:.2f}s",
        f"Successful API time (s) {seconds(m.api_seconds)}   Mean first token (s) {seconds(mean(m.first_token_seconds) if m.first_token_seconds else None)}",
        f"Requests {m.llm_calls}   Median API (s) {seconds(median(latency) if latency else None)}   P95 (s) {seconds(p95)}   Max (s) {seconds(max(latency, default=None))}",
        f"Input/output tokens {m.tokens_in}/{m.tokens_out}   Cached {m.cached_tokens}   Model errors {m.model_errors}",
        f"Skipped static checks {', '.join(m.skipped_checks) or '-'}",
        f"Final suite {result.tests_run}   Unique IDs {result.unique_tests if result.unique_tests is not None else '-'}   Executions {result.test_executions}   Reused commands {m.repeated_commands}",
        "",
        "Stage       Try   Total s   Wait s   API s   Tools s   Calls   Tokens in/out",
    ]
    for a in m.agents:
        lines.append(
            f"{a.agent:<11} {a.attempt:3} {a.elapsed_seconds:9.2f} {a.model_wait_seconds:8.2f} {seconds(a.api_seconds):>7} {a.tool_seconds:9.3f} {a.llm_calls:7}   {a.tokens_in}/{a.tokens_out}"
        )
    if result.budget_usage.cost_usd:
        lines.append(f"Cumulative estimated cost USD {result.budget_usage.cost_usd:.6f}")
    lines.extend(["", "Tool                       Calls   Errors    Skips   Sum s"])
    for name, t in sorted(m.tools.items()):
        lines.append(f"{name:<26} {t.calls:5} {t.errors:8} {t.skipped:8} {t.seconds:7.3f}")
    lines.append("Wait includes API time. Concurrent tools overlap. A dash indicates missing data.")
    if "tool_seconds" not in m.model_fields_set:
        lines.append("Legacy run. New timing fields and test counters were not recorded.")
    return "\n".join(lines)
