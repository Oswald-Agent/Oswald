# Oswald terminal refresh

12 December 2026 · `codex/oswald-tui` · Original test base `0aec036`

This report records the original test run before rebasing onto `prototype` at `9ec8333`. The newer base already includes Windows portability fixes. See the pull request for checks on the rebased branch.

**All 37 TUI cases passed on Windows and Linux.** The full Ubuntu run passed 770 tests with two optional checks skipped. Native Windows still has eight workflow failures in the local fake sandbox. For end-to-end execution, use Linux or WSL with Docker.

## What changed

The header keeps the project and Git reference or folder mode visible. The bottom line starts with the run state and token counts, so a long branch name cannot push them out of view. The initial prompt offers model setup, saved runs, and help. It disappears when you type, and returns after `/clear` on larger terminals.

### Opening screen at 86 × 23

**Before**

![Original startup with an empty transcript and a crowded footer](originalhome.png)

**After**

![Startup with the project header, command examples and focused editor](afterhome.png)

### Working at 42 × 13

| Before | After |
| --- | --- |
| ![Disabled editor and clipped counters](originalsmall.png) | ![More transcript rows, both token counters and retry number](aftersmall.png) |

The editor is hidden while a run owns the session. In this example the transcript gets ten rows instead of six. Below 56 columns the active counters take priority over the model name. The heading truncates long workspace details to one line. The model remains available in `/model` when idle.

![Same active run with NO_COLOR enabled](monosmall.png)

Stage names, warnings, arrows and keyboard labels remain visible without color. Terminal font and color support can change how individual glyphs look.

### Commands and progress

![All six slash commands with navigation help](aftercommands.png)

Type `/` for commands or `@` for workspace paths. Arrow keys move through matches, Tab selects and Esc dismisses. Enter submits and Shift+Enter inserts a line in terminals that distinguish that combination. Ctrl+L focuses the transcript. Page Up and Page Down scroll it, End jumps to the latest output, and Ctrl+L returns to the prompt when idle. Ctrl+C cancels an active run. Ctrl+Q exits after cleanup.

![Active run showing a highlighted request, stages, warning, tokens and attempt](afterrun.png)

The terminal smoke test exposed an input race. Sending the letters in `help` and Enter together after typing `/` could produce `/resumehelp`. Enter now waits for earlier editor events. A regression test sends the same burst without pauses.

### Compact controls

| Model settings | Clarification |
| --- | --- |
| ![All agent targets visible with masked example key](aftermodels.png) | ![Question number, answer editor and all four actions](afterquestion.png) |
| **Plan approval** | **Patch review** |
| ![Short plan action labels and readable body](afterplansmall.png) | ![Diff, decision controls and unstaged application notice](afterreviewsmall.png) |

All images are Textual screen exports rendered to PNG from the app at the indicated cell sizes. The before images use the original commit. The screens use deterministic test data, including the example model, masked key, agent messages, patch and token counts. The separate terminal smoke test used the installed CLI and local workspace discovery.

## Verification

| Run | Result | Evidence |
| --- | --- | --- |
| Ubuntu under WSL, Python 3.12.3, Docker, full suite | 770 passed, 2 skipped in 142.66 seconds, 86% combined line and branch coverage | [pytest and coverage](linux.txt) |
| Windows, Python 3.12.15, Textual 8.2.8, focused suite | 106 passed, 1 POSIX-only skip in 69.00 seconds | [pytest output](win-final.txt) |
| Windows, orchestrator integration file | 8 failed, 2 Docker skips in 25.18 seconds | [failure output](win-flow.txt) |
| Installed CLI under a Linux pseudo-terminal | 8 checks passed, including resize from 90 × 24 to 42 × 13 and clean exit | [terminal checks](smoke.txt) |
| Static checks | Ruff lint and format passed for 148 files. Mypy passed for 97 source files on both platforms. Git whitespace check passed. | Commands below |

Counts overlap. The Windows focused run covers the TUI, local execution, progress logging, sandbox and checkpoint recovery. The Linux suite includes the real four-agent workflow with scripted model replies and Docker. The WSL test copy matched the worktree's source and tests by recursive comparison excluding Python caches.

Six new TUI cases cover the welcome screen, command suggestions and log focus, narrow progress with long workspace names, three model-panel sizes, and queued Enter input. Existing cases exercise paste restoration, wrapping, scroll anchoring, cancellation, saved runs, clarification drafts, plan editing and approval, patch decisions, provider setup and error recovery. Sizes exercised include 36 × 12, 42 × 13, 48 × 17, 60 × 20, 80 × 24, 86 × 23 and 100 × 54.

### Issues and limits

- The first focused run found a pasted draft squeezing the transcript. Hiding the welcome content while drafting fixed it. The folder-mode test now verifies the project and folder marker in the header.
- Windows fixture fixes preserve patch bytes, avoid deleting read-only Git metadata and accept the platform's process line endings. Windows also skips Unix-only ownership and directory operations.
- All eight native Windows workflow reports identified the same incompatibility. The fake runtime runs the host interpreter, which reports `win32`. Python provisioning requires a Linux image. The Windows Docker CLI was unavailable, so two more cases skipped there. These ten workflow cases passed in WSL. The Linux requirement is unchanged.
- The two Linux skips require an opt-in public PyPI check and a prepared upstream project and image. No paid model or live API key was used. The tests do not establish compatibility with every terminal emulator or live provider.

## Reproduce

Run in the linked checkout. Use a Linux checkout with Docker available for the full suite.

```sh
uv sync --frozen
uv run --frozen oswald
uv run --frozen pytest -q -ra --tb=short
uv run --frozen pytest tests/unit/test_tui.py tests/unit/test_interactive_local.py tests/unit/test_progress_logging.py tests/unit/test_orchestrator.py::test_review_checkpoint_resumes_exact_plan tests/unit/test_sandbox.py -q -ra --no-cov --tb=short
uv run --frozen pytest tests/integration/test_orchestrator_flow.py -q -ra --no-cov --tb=short
uv run --frozen ruff check src tests
uv run --frozen ruff format --check src tests
uv run --frozen mypy src
git diff --check
```
