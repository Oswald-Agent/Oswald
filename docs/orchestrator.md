# Running the minimal orchestrator locally

The orchestrator is ordinary async Python. It creates a task ID and an isolated Git
worktree, starts a Docker sandbox, and runs Planner → Coder → Tester → Reviewer.
It saves validated outputs, reports the terminal stage and reason, saves a cumulative
patch, stops the container, and removes the task worktree and branch.

The CLI uses the real Planner, Coder, Tester, and Reviewer implementations by
default. Planner is integrated from upstream prototype PR #21 (`488d630`). A small
adapter maps the task request to Planner's `prompt` field, passes the pinned base
commit as context, and checks that Planner is bound to the task worktree.

The automated flow tests script model responses while exercising all four real
agents, their tools, and the production CLI composition. They verify the integration
without API keys; they do not prove a live model will implement arbitrary requests.

## Verify without an API key

From this branch's checkout, in Bash/WSL:

```bash
uv sync --locked --all-groups
export LITELLM_LOCAL_MODEL_COST_MAP=True
uv run pytest tests/unit/test_orchestrator.py tests/unit/test_orchestrator_cli.py tests/integration/test_orchestrator_flow.py -m 'not integration' -q
```

The environment variable makes LiteLLM use its bundled model-cost data, avoiding a
network fetch during imports. This check uses real Git worktrees and real agent
classes with scripted model responses. Its local test command runs against a small
fixture repository, without Docker or external services.

For the real Docker check, ensure Docker Desktop/Engine is running and your current
shell can run `docker info`, then run:

```bash
docker pull python:3.12-slim
uv run pytest tests/integration/test_orchestrator_flow.py -m integration -v
```

Expect **two Docker cases to pass**, rather than skip: first-attempt success and
one correction. The correction case deliberately implements the wrong answer,
runs a failing `unittest` command inside Docker, sends findings back to Coder, and
passes on attempt two. In both cases, Planner uses its actual list/read tools on
the committed task snapshot, even though the source checkout has a dirty file.
Tests also check that Reviewer sees the test-file diff, the final patch passes
`git apply --check`, and the task branch, worktree, and container are cleaned up.
No model API key is used.

For the repository checks:

```bash
uv run ruff format --check
uv run ruff check
uv run mypy src tests
uv run lint-imports
uv run pytest
```

## Interactive terminal

Run `uv run oswald` or `uv run python -m oswald.cli` in a terminal with no task
argument. It opens the current directory by default. Use `--repo` and `--output`
to select a workspace and report directory. In a Git checkout, the app pins the
selected commit at startup. In a plain folder or a repository without commits,
the status bar shows **Folder** and each task snapshots the current files.
Type `@` to insert a workspace-relative path. Use the arrow keys to
highlight a suggestion, Tab or Enter to select it, and Enter again to submit
the task. When Planner finishes, **Review plan** shows the saved tasks, files,
checks, and full specification. Scroll with the arrow or Page Up and Page Down
keys. Home and End jump to either end. Tab moves between the plan and actions.
Use Left and Right to move between action buttons, and Enter to activate one.
Press E or choose **Edit plan** to change the Markdown specification and the
structured fields for tasks, file scope, dependencies, and acceptance criteria.
Ctrl+E switches fields and Ctrl+S saves a new plan version. Review the saved
version and choose **Approve and run** to start execution.
**Review later** or Escape keeps the plan available in `/resume`. **Cancel run**
asks for confirmation and saves a cancelled report. The pipeline uses the
configured models and Docker runtime when executing an approved plan.

`/resume` lists saved runs for the current project. Use the **All repositories**
toggle to find other runs in the same report directory. A run awaiting Planner
clarification opens its saved questions. Review answers before continuing, or
choose **Answer later** to return to the composer. Unsubmitted drafts are kept in
memory for the current terminal session. Exit and restart the app to select a
new base snapshot.

Use `/help` for keyboard shortcuts. Ctrl+C cancels the active run. Ctrl+Q waits
for cancellation, artifact persistence, and cleanup before returning to the
shell. The final log shows patch and report paths.

## Run a task through the CLI with real models

Use `uv run oswald` from the checkout, or build a wheel with `uv build --wheel`
and install the resulting file with `python -m pip install /absolute/path/to/wheel.whl`
in a Python 3.12+ environment. The installed `oswald` command works from your
project directory. The real Planner runs by default.

Create `.env` in this checkout (or export the corresponding environment variables)
with `LLM_PROVIDER_KEY`, `PLANNER_MODEL`, `CODER_MODEL`, `TESTER_MODEL`, and
`REVIEWER_MODEL`. Use your provider's key and supported LiteLLM model identifiers.
A Git worktree does not automatically inherit another checkout's ignored `.env`.

The following Bash example creates a separate demo folder. Keep Oswald as your
current directory so `uv run` uses Oswald's environment:

```bash
demo_dir=$(mktemp -d)
printf 'def value():\n    return 1\n' > "$demo_dir/app.py"
printf '__pycache__/\n.oswald/\n' > "$demo_dir/.gitignore"
uv run python -m oswald.cli \
  'Make value() in app.py return 2. Verify it with Python unittest, which is available in the sandbox.' \
  --repo "$demo_dir" \
  --image python:3.12-slim \
  --output "$demo_dir/.oswald/runs"
```

This command makes real model API calls. The automated tests do not require model
credentials. For your own project, replace `--repo` with its absolute path and
`--image` with a prebuilt image containing its test dependencies.

Oswald uses `HEAD` in a committed Git checkout. Pass `--base-ref` to select another
commit, branch, or tag. Plain folders need no Git history. Task execution uses
the installed Git command to store a private baseline in the run's report directory.
Folder snapshots skip ignored files, common credential and dependency paths,
symlinks, special files, and the configured output directory. Review and apply
`final.patch` from the workspace root.
React/Node projects need a Node image with their npm dependencies cached or installed;
`python:3.12-slim` does not provide Node/npm, and sandbox networking is disabled.

Model responses allow up to 16,384 output tokens by default so larger structured
plans and file edits can complete. For low provider request quotas, set
`LLM_MIN_REQUEST_INTERVAL_SECONDS=15` to space requests, including retries, within
one CLI process. Concurrent runs still share provider quotas. Pacing cannot restore
an exhausted daily quota; enable billing, wait for reset, or select an available
model using the agent model environment variables. Model listings can include
models that reject generation for a particular account.

The runtime binds the isolated worktree at `/workspace`; Planner's read tools,
Coder's edit tools, and Tester's Docker commands all use the same repository
snapshot. Uncommitted changes in the source checkout are excluded. `--base-ref`
selects the commit/branch to snapshot (defaults to `HEAD`).

Exit code `0` means tests passed and Reviewer approved. Exit code `1` means stopped
or failed. Ctrl-C records cancellation and exits `130` after cleanup. JSON output
includes the task ID, stage, reason, attempts, base commit, artifact references, and
patch path. Logs go to stderr.

## Reading agent progress logs

Progress uses the existing scrolling logs on stderr. Stdout remains a single JSON
result, so redirecting it to a file still works. Every agent attempt reports its
identity, elapsed time, confirmed input/output tokens, attempted tool calls, model
calls, and tool errors. For example (illustrative values):

```text
12:00:08Z INFO    CODER    started        elapsed=0.0s tokens=0/0 tool_calls=0 llm_calls=0 attempt=1 task_id=a81c1234
12:00:12Z INFO    CODER    llm_completed  elapsed=4.0s tokens=2300/310 tool_calls=0 llm_calls=1 attempt=1 task_id=a81c1234 turn=1 model="provider/model"
12:00:12Z INFO    CODER    tool_started   elapsed=4.0s tokens=2300/310 tool_calls=1 llm_calls=1 attempt=1 task_id=a81c1234 tool="read_file_range"
12:00:22Z INFO    CODER    running        elapsed=14.0s tokens=2300/310 tool_calls=1 llm_calls=2 attempt=1 task_id=a81c1234 action="waiting_for_model"
12:00:39Z INFO    CODER    completed      elapsed=31.0s tokens=4800/810 tool_calls=3 llm_calls=3 attempt=1 task_id=a81c1234 files_changed=2
```

`tokens=input/output` is cumulative within the current agent attempt, rather than
just the latest model request. Counts update after a response returns; a pending
request shows the last confirmed count. If any request fails, is cancelled, or
omits usage, the attempt's token totals become `unknown` (`null` in JSON), rather
than claiming complete accounting. Provider-reported zero usage remains zero.
These are response usage counts, not billing estimates; unavailable usage from
provider-internal retries cannot be reconstructed.

`tool_calls` counts actual dispatch attempts, including rejected/failed tools.
Model-proposed calls that are never dispatched are not counted. `tool_errors`
counts dispatches the agent reports as unsuccessful, including aborted calls;
a test command that finds failing tests may therefore also be an unsuccessful
tool invocation. Reviewer normally has zero tool calls. A saved plan has no model
usage. A custom Planner's internal calls are metered only if it uses the shared
`complete` and `tool_call` helpers from `oswald.core.agents.telemetry`.

A quiet agent emits `running` approximately every 10 seconds with its current
action, such as `waiting_for_model` or `tool:run_test_command`. Other progress
messages suppress redundant heartbeat messages. This is an async timer, so a
synchronous tool that blocks the event loop can delay a heartbeat. Agent elapsed
time includes its tools and model waits; run elapsed time also includes workspace
setup and cleanup. Timers use a monotonic clock. Log timestamps use UTC (`Z`).

Use `--progress-interval 2` for a shorter quiet-period interval, or `--verbose`
for provider request/retry details and successful tool completion events. The
interval must be finite and positive. Counters reset for each correction attempt;
run totals accumulate across all attempts. Existing warnings and provider retry
logs include the active task, agent, attempt, and current counters.

The final `run.completed` line reports status, run totals, the latest available
test counts and review verdict, and the patch/report paths. Failed/stopped runs
also include a short reason. Zero counted tests are explicitly labelled
`No tests reported` in the Tester log; the logger does not invent collection
results or alter test routing. Terminal fields are shortened for readability;
the structured log preserves full task IDs and UTC timestamps.

The CLI also streams JSONL progress events to `<output>/progress.jsonl`, shared
across runs in that output directory. Rotation keeps the current file and two
backups (`progress.jsonl.1` and `.2`), targeting 1 MiB per file. Rotation bounds
history, not a single exceptionally large record; full task artifacts and sandbox
command logs have their own existing retention behavior. Processes sharing an
output root serialize writes and rotation through `progress.lock`. Use the full
`task_id` field to filter task events in the shared log. Per-run final metrics,
including one small summary for each agent attempt, remain in
`<output>/<task-id>/run.json` under `metrics` and in stdout JSON.

The default event sink discards raw lifecycle/tool event objects after use. Only
small counters, the current action, and the bounded pipeline's attempt summaries
are retained for progress. Tests or integrations that need raw events can still
explicitly inject `InMemoryEventSink`. Progress requires no extra model calls.
Programmatic callers retain their logging configuration; to use the CLI formatting
and bounded JSONL output, wrap execution in
`with oswald.observability.logging.configure_logging(output_dir): ...`.

## Saved outputs

Inspect `.oswald/runs/<task-id>/`:

- `request.json`: original request, workspace, and pinned base commit.
- `attempt-0/spec.json`: validated Planner output.
- `attempt-1/` and optionally `attempt-2/`: Coder, Tester, cumulative review input,
  and Reviewer JSON reports. Their `content` fields contain the Markdown reports.
- `spec/`, `code_changes/`, `test_results/`, `review_changes/`, `review/`: existing
  content-addressed artifact storage with lineage. Identical payloads are deduplicated.
- `logs/`: copied Docker command stdout/stderr logs.
- `final.patch`: cumulative implementation and test changes, also saved on failures.
- `run.json`: terminal outcome, cleanup errors, and aggregate/per-attempt `metrics`.

Review the patch before applying it to the original repository:

```bash
git -C "$demo_dir" apply --check /absolute/path/to/final.patch
git -C "$demo_dir" apply /absolute/path/to/final.patch
```

The orchestrator does not commit, push, merge, or publish changes. Approval here
means the automated Reviewer approved; it does not substitute for human approval.
If patch/log saving or container teardown fails, the result records the failure
and retains the worktree for recovery. Do not remove it until you recover the changes.

## Headless plan review and exit codes

A positional task request always uses the headless flow, even in a terminal. It
writes one JSON object to stdout. Progress and diagnostics go to stderr. The
default workflow saves the plan and returns `INPUT_REQUIRED` before sandbox
setup or Coder. Use the original output directory in each command.

```bash
oswald "Add a health check" --output /tmp/oswald-runs > result.json
# Exit 3. When input_required is "plan_approval", read the result with jq.
task_id=$(jq -r '.task_id' result.json)
plan_path=$(jq -r '.plan.path' result.json)
approval=$(jq -r '.plan.approval_token' result.json)
cat "$plan_path"
oswald continue "$task_id" --approve "$approval" --output /tmp/oswald-runs
```

The approval token is `VERSION:SHA256` and comes from the JSON result. It
identifies the exact saved plan. An approval for a changed or consumed checkpoint
returns `stale_checkpoint`. A plain `continue <task-id>` prints the current input
request again. Use `oswald cancel <task-id> --output /tmp/oswald-runs` to cancel a
plan awaiting approval. The plan and report remain available for inspection.
Submit a new task to run after cancelling a pending plan.

When `input_required` is `clarification`, read the `questions` array and pass your
answer with `oswald continue <task-id> --clarification "Use /healthz"`. Repeat the
same `--output` option. The resulting plan still needs approval. Existing scripts
that depend on immediate execution can add `--auto-approve` to a fresh request
or to `continue --clarification`. Open questions still yield an input request.

| Exit code | JSON `outcome` | When it occurs |
| --- | --- | --- |
| `0` | `SUCCESS` | The run succeeded. |
| `1` | `FAILURE` | Startup, execution, checkpoint, or cleanup failed, the run is busy, or it stopped without actionable input. |
| `2` | `FAILURE` | Command syntax or arguments were invalid. |
| `3` | `INPUT_REQUIRED` | Read `input_required` for `clarification` or `plan_approval`. |
| `130` | `CANCELLED` | The pending plan was cancelled or the active command was interrupted. |

Report fields such as `status`, `stage`, `task_id`, and `patch_path` are present
when available. `report_path` identifies the saved report, and `error.code` and
`error.message` describe failures. A startup failure or early Ctrl+C can leave
the task ID, stage, and report path null. Use `outcome` and `input_required` to
interpret a stopped run. `--help` prints command help.

## Continue a task

Retry an execution checkpoint with its printed task ID. This includes active runs interrupted by Ctrl+C.

```bash
uv run python -m oswald.cli continue <task-id>
```

Use the same `--output` directory (default `.oswald/runs`). New runs remember
the source repository and sandbox image automatically. For older runs, supply
the original `--repo` and `--image`. An explicit `--image` overrides the saved image
when resuming, for example after preparing missing dependencies on the host.
The command restores the saved patch on the original baseline and keeps the same
task ID. For plain-folder runs, keep the report's `baseline` directory so resume
can restore the original files after the source folder changes.
A failed Tester resumes at Tester; a failed
Reviewer reuses the saved passing/failing test report and resumes at Reviewer.
Completed Planner and Coder outputs are reused. The unfinished agent starts a new
agent call; its internal conversation/tool loop is not resumed.

After the correction limit or a Reviewer rejection, continuing sends the saved
findings to Coder for another bounded invocation (at most two Coder attempts).
Attempt numbers continue increasing. A Coder escalation retries Coder.
A pending clarification requires an explicit answer before Planner retries.
Successful runs return the saved result without agent calls. Earlier outcomes are preserved as `run-<id>.json`, and artifact versions
remain in the store.

This uses the saved `run.json`, `request.json`, artifacts, and `final.patch`, so it
also supports runs produced before this command existed. Abrupt process kills
without a saved terminal report are unsupported. Runs with cleanup errors require
recovery of their retained workspace first. An invocation owns the task from
execution through report persistence and worktree cleanup. If another CLI process
tries to continue a saved task during that time, it exits with code `1` and prints
a busy error with the task ID. Retry after the owning invocation exits.

## Concurrent local CLI runs

The tested envelope is two independent tasks on the same committed Git repository
on a Linux host with local storage and Docker. Both tasks can use the same
`--output` directory or separate output directories. Each task has its own Git
worktree, container, artifacts, and final patch. A continuation must use the
original output root. Keep a single copy of each active task directory and keep
outputs on a local filesystem that supports file locking. For parallel runs
against a plain folder, keep all output outside the source folder so one run's
reports cannot be captured in another run's baseline. The parallel tests cover
committed Git repositories.

Each default sandbox has a ceiling of 2 CPUs, 2 GiB of RAM, and 512 PIDs. Two
concurrent sandboxes can request up to 4 CPUs, 4 GiB, and 1,024 PIDs in aggregate.
Allow additional capacity for the host, Docker, and both CLI processes. Worktrees,
patches, artifacts, command logs, and images also consume disk space. Oswald
doesn't schedule across invocations or enforce an aggregate resource or model
provider limit. Keep the combined model request rate and token usage within your
provider's quotas.

## Programmatic use and optional Planner overrides

For programmatic use, inject an `Agents` factory and a `SandboxRuntime` factory into
`Orchestrator`, then `await orchestrator.run(request, base_ref="HEAD")` or
`await orchestrator.continue_task(task_id)`. Wrap a
`PlannerAgent` with `PlannerAdapter`. Import the orchestration types from
`oswald.core.orchestrator` and `PlannerAgent` from `oswald.core.agents`. Construct
`PlannerAgent` with the `root` path supplied
to your agent factory, as the default CLI does.

`PlannerInput` from `oswald.core.orchestrator` contains `task_id`, `request`,
`workspace_root`, and `base_commit`. `PlannerAdapter` translates it to the agent's
`PlannerInput` (`task_id`, `prompt`, and `context`). All four CLI agents use
`Settings` for model configuration. No API server, database, Redis, Taskiq, or
orchestration framework is needed.

The CLI retains two optional overrides for diagnostics or custom integrations:

- `--plan /absolute/path/to/plan.json` uses a saved plan instead of calling Planner.
  The file contains `{"base_commit": "<exact commit SHA>", "spec": {<PlanSpec fields>}}`.
  A mismatched commit is rejected; the adapter assigns the new task ID to the plan.
- `--planner module:factory` loads a synchronous factory receiving the isolated
  workspace `Path`. Return an object with
  `async run(data: oswald.core.orchestrator.PlannerInput) -> PlanSpec`.

These overrides are mutually exclusive and optional. The orchestrator validates
and persists the returned specification regardless of which Planner is used.

## Routing and limits

| Result | Action |
| --- | --- |
| Planning questions in either control field | Return the saved clarification checkpoint |
| Local plan awaiting approval | Return the saved plan checkpoint before sandbox setup |
| Coder escalation | Stop at Coder |
| Agent exception, timeout, invalid output, foreign task ID, persistence or sandbox error | Fail with stage and reason |
| Tester infrastructure/agent failure | Fail at Tester; no correction |
| Reviewer `REJECTED` | Stop at Reviewer; no correction |
| Failed tests or Reviewer `CHANGES_REQUESTED` | Send findings to Coder once, then rerun Tester and Reviewer |
| Second unsuccessful attempt | Stop this invocation; `continue` can start another bounded invocation |
| Passing tests plus Reviewer `APPROVED` with no blockers | Succeed |

Reviewer runs after normal test failures to supply additional findings. A rejection
still ends the run. The per-stage timeout defaults to 1800 seconds (30 minutes) and is configurable
with `--stage-timeout`; agent turn ceilings remain in effect. Each model request
has a 300-second deadline (5 minutes) and one transient retry by default, configured with
`LLM_TIMEOUT_SECONDS` and `LLM_MAX_RETRIES` in `.env`. SDK-internal retries are
disabled so the adapter owns the retry limit. A stalled request emits a start log
and either retries or produces a saved stage failure, within the configured deadlines.

Tester uses `run_diagnostic_command` for runtime probes. Diagnostics and unavailable
optional runners do not count as tests or poison a subsequent valid suite run. Git
inspection uses the supplied host diff; task Git metadata is not mounted into the
container. For the standalone demo, Tester uses standard-library unittest. It parses
unittest's real test counts and rejects zero-test discovery. Failed discovery
attempts are diagnostic evidence, so correcting the directory and running a real
suite can recover without stale failures. Inline Python probes also remain diagnostics. Existing projects still
need an image containing their actual framework and dependencies.

Docker starts a task container using an already running Docker daemon. It does not
start the daemon or install your project dependencies. The default image supports
the standard-library demo above. For a real project, use `--image` with a prebuilt
image containing its test tools and dependencies: the sandbox has networking disabled
and a read-only root filesystem. Native Windows execution has not been verified;
the documented commands and integration checks target Bash/WSL/Linux.

DeepSeek V4/Flash requests explicitly disable extended thinking. The provider's
[thinking-mode contract](https://api-docs.deepseek.com/guides/thinking_mode/) requires
reasoning replay for thinking tool conversations; this minimal pipeline uses ordinary
content/tool messages and a bounded output budget. Other providers keep their current
request mode.

Shared plans can contain production and test tasks. Coder's assignment lists only
production tasks; Tester handles test tasks. Reviewer receives the cumulative diff
after Tester, so its instructions distinguish Tester additions from Coder's earlier
source-only notes and whitelist.
