<p align="center">
  <img src="docs/assets/logo.svg" alt="OSWALD Logo" width="520" />
</p>

<p align="center">
  <strong>Deterministic, multi-agent pipeline for autonomous software engineering</strong>
</p>

<p align="center">
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv" /></a>
  <a href="https://docs.astral.sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/types-mypy%20strict-blue.svg" alt="mypy strict" />
  <img src="https://img.shields.io/badge/architecture-import--linter-orange.svg" alt="import-linter" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#key-features">Key Features</a> ·
  <a href="#pipeline-lifecycle">Pipeline</a> ·
  <a href="#interactive-tui--headless-cli">TUI & CLI</a> ·
  <a href="#documentation">Docs</a> ·
  <a href="#contributing">Contributing</a>
</p>

---

**OSWALD** orchestrates four specialized AI agents—**Planner → Coder → Tester → Reviewer**—through a bounded async Python pipeline. Every run executes inside an isolated Git worktree and an air-gapped Docker sandbox, passing immutable Pydantic v2 artifacts between stages and producing a reviewable patch without touching your working tree until you approve.

---

## Key Features

- **Four-Stage Deterministic Pipeline:** Strict separation of concerns across planning, implementation, test verification, and code review with bounded correction loops (max 2 Coder attempts per invocation).
- **Isolated by Default:** Ephemeral Git worktrees (or private folder baselines) paired with read-only-rootfs, network-disabled Docker sandboxes (`python:3.12-slim` or custom images).
- **Interactive Textual TUI:**
  - Bottom `/model` (`Ctrl+M`) and `/api` configuration panel for adding unlimited `(model, api_key, base_url)` entries, masked secrets, and per-agent model routing (`~/.config/oswald/models.json`).
  - Interactive plan inspection/editing (**Approve and run**, **Review later**, `/resume`), clarification Q&A, and per-file diff review before applying changes.
- **Headless JSON CLI:** Scriptable single-shot and checkpoint-resumed workflows (`oswald "..."`, `oswald continue`, `oswald cancel`) with deterministic exit codes (`0`, `1`, `2`, `3`, `130`).
- **Provider-Neutral LLM Routing:** Built on LiteLLM behind the `LLMClient` protocol with profiles for Gemini, OpenAI, Anthropic, DeepSeek, Groq, NVIDIA NIM, Ollama, SubQ, OpenRouter, and custom OpenAI-compatible endpoints.
- **Hard Architectural Boundaries:** Enforced on every check via `import-linter` (8 contracts), strict `mypy`, and `ruff`.

> [!NOTE]
> **Current State:** OSWALD ships as a local CLI and Textual TUI (`oswald`) requiring only Python 3.12+, Git, and Docker. The FastAPI + Taskiq + PostgreSQL + Redis service layer in `docker-compose.yml` is scaffolded for future multi-tenant use and is **not required** for local runs.

---

## Pipeline Lifecycle

```text
[ Task Request ] ──► ( Planner ) ──► spec.md ──► ( Coder ) ──► changes.md + diff
                                                                   │
[ Apply Patch ] ◄── [ Human Approval Gate ] ◄── review.md ◄───────┴──► ( Tester ) ──► test-results.md ──► ( Reviewer )
```

| Stage | Role | Workspace / Sandbox Access | Output Artifact |
| :--- | :--- | :--- | :--- |
| **1. Planner** | Analyzes the codebase, surfaces open questions, writes the plan | Read-only snapshot inspection | `spec.md` |
| **2. Coder** | Implements production changes from the approved plan | File edit tools in isolated worktree | `changes.md` + diff |
| **3. Tester** | Authors and executes tests inside Docker | Air-gapped Docker sandbox (`--network none`) | `test-results.md` |
| **4. Reviewer** | Audits cumulative diff against spec and test evidence | Read-only diff & spec | `review.md` (verdict) |
| **Approval Gate** | **Human sign-off** before any change hits your working tree | Interactive diff review / `git apply` | Unstaged patch applied |

> **Security Rule:** Agents are strictly forbidden from pushing branches or opening pull requests. All repository mutations require explicit human review.

---

## Quickstart

### Prerequisites

- **Python 3.12+**
- [**uv**](https://docs.astral.sh/uv/getting-started/installation/)
- **Docker** (running daemon; e.g. `docker pull python:3.12-slim`)
- **Git**

### 1. Install

Clone the repository and run the global installer (installs `oswald` on your `PATH`, initializes `.env`, and checks Docker):

```bash
git clone -b prototype https://github.com/Oswald-Agent/Oswald.git
cd Oswald
```

<details>
<summary><strong>Linux / macOS (Bash)</strong></summary>

```bash
./scripts/install.sh
# Or for an editable development install:
./scripts/install.sh --editable
```

</details>

<details>
<summary><strong>Windows (PowerShell)</strong></summary>

```powershell
.\scripts\install.ps1
# Or for an editable development install:
.\scripts\install.ps1 -Editable
```

</details>

<details>
<summary><strong>Local checkout only (no global install)</strong></summary>

```bash
cp .env.example .env
uv sync --locked --all-groups
```

</details>

### 2. Configure Models & API Keys

Launch the TUI in any project directory and configure providers interactively:

```bash
oswald          # or: uv run oswald
```

Press `Ctrl+M` or type `/model` (or `/api`) inside the TUI to open the bottom configuration panel:
- Add as many `(model, api_key, provider_url)` entries as needed (API keys are masked in the UI and saved with `0o600` permissions to `~/.config/oswald/models.json` when you exit with `Done` or `Esc`).
- Assign models globally (`All`) or per agent (`Planner`, `Coder`, `Tester`, `Reviewer`).

#### Choose an endpoint and model

For an OpenAI-compatible Chat Completions endpoint such as OpenRouter, Experiential Labs, or a self-hosted gateway, copy the base URL and exact model ID from the endpoint's catalog. Set these values in your local `.env` or export them in your shell.

```dotenv
LLM_BASE_URL=<base-url>
LLM_PROVIDER_KEY=<gateway-key>
DEFAULT_MODEL=gateway/<exact-model-id>
```

Use the API base URL without `/chat/completions`. The `gateway/` prefix selects the endpoint. Everything after it belongs to the model ID, including capitalization, slashes, and suffixes. For example, if the catalog lists `Vendor/Model:free`, enter `gateway/Vendor/Model:free`. The gateway receives `Vendor/Model:free`.

The same endpoint can serve Qwen, DeepSeek, Claude, or any other model it offers. Check that the selected model supports the tools your agents use. The default `LLM_GATEWAY_PROVIDER=openai` selects LiteLLM's Chat Completions protocol. Change it only when the endpoint requires another LiteLLM transport. For direct provider access, use the provider's native LiteLLM identifier and credentials from [`.env.example`](.env.example).

#### Assign models to agents

- `DEFAULT_MODEL` applies to every role without an explicit assignment. Remove unused role settings from a copied `.env.example` to inherit it.
- Set `PLANNER_MODEL`, `CODER_MODEL`, `TESTER_MODEL`, or `REVIEWER_MODEL` to override individual roles. Saved `/model` assignments take priority.
- To mix endpoints, save a separate `/model` entry with its model, URL, and key for each endpoint and assign entries by role. Leave the global `LLM_BASE_URL` unset when other roles need native provider URLs. A different saved gateway URL requires its own key.
- The optional `experiential/<exact-model-id>` route uses `EXPLABS_BASE_URL` and `EXPLABS_API_KEY` independently of the global URL and key.

### 3. Run a Task

- **Interactive TUI:** Run `oswald`, type a task (use `@` to reference workspace files), review/edit the generated plan, and inspect the resulting patch file-by-file before applying.
- **Headless CLI:**

```bash
# 1. Generate plan (exits 3 with plan.json / approval token)
oswald "Add input validation to parse_config()" --repo /path/to/repo > result.json

# 2. Approve and execute
task_id=$(jq -r '.task_id' result.json)
token=$(jq -r '.plan.approval_token' result.json)
oswald continue "$task_id" --approve "$token"
```

Pass `--auto-approve` to skip the headless plan-approval pause, or see [the orchestrator guide](docs/orchestrator.md) for full CLI flags, progress logs, and saved artifact layouts.

---

## Interactive TUI & Headless CLI

| Command / Shortcut | Action |
| :--- | :--- |
| `/model`, `Ctrl+M` | Open bottom model, API key, provider URL, and per-agent routing panel |
| `/api` | Jump directly to adding a new model / API key / provider URL entry |
| `/resume` | Browse and resume saved runs or deferred plans |
| `/clear` | Clear the session transcript |
| `/help` | Show commands and keyboard shortcuts |
| `@<path>` | Autocomplete workspace-relative files and directories |
| `Ctrl+C` / `Ctrl+Q` | Cancel active run / graceful exit after cleanup |

For headless exit codes (`0`, `1`, `2`, `3`, `130`), continuation semantics, Python environment locking, and Docker troubleshooting, see [docs/orchestrator.md](docs/orchestrator.md).

---

## Plain folders and Git worktrees

Oswald accepts an ordinary directory, an empty directory, or a repository with no commits. It takes a private baseline under the run output directory. No initial commit or `git init` in your project is needed. Git must still be installed on the host for snapshots, patch export, review and recovery.

For a committed repository or linked worktree, the default is the repository's committed HEAD. Use `--folder` to capture exactly the directory you name, including eligible uncommitted and untracked files, even inside a larger repository. This mode respects ignore rules and filters sensitive filenames. Keep credentials outside the workspace. Use `--output` outside the source tree to keep even the saved run data separate.

```bash
oswald "Add tests for the parser" --repo ./my-project --output ../oswald-runs
oswald "Fix the receipt total" --folder --repo ./monorepo/receipt --output ../oswald-runs
```

Use the same output directory on continuation. The saved baseline is reused. Folder mode and `--base-ref` are mutually exclusive. Review the resulting patch in the TUI before applying it.

## Run statistics

```bash
oswald --stats TASK_ID --output ../oswald-runs
```

`--stats` reads the saved invocation without contacting a model. The JSON report also contains stage and tool timings, API latency samples, cached tokens, skipped checks and test counters. Model wait includes provider requests, pacing and retries. Successful API latency measures completed adapter calls. First-token timing requires a streaming provider and `LLM_STREAM=true`. It measures the first text or tool-call delta. Concurrent tool calls overlap, so the sum of individual tool times can exceed elapsed tool time.

Test counters distinguish final command results, unique case IDs when all are observable, and executions including stale commands in the last Tester pass. The harness reuses successful equivalent Python commands only on an unchanged workspace. Test-only review findings can return directly to Tester when production changes passed verification.

## Developer Workflow

Common tasks are wrapped in the root [`Makefile`](Makefile):

```bash
make install          # Sync dependencies via uv sync
make check            # Run ruff, ruff format --check, mypy, import-linter, and unit tests
make test             # Run unit tests (excludes @pytest.mark.integration)
make test-integration # Run integration tests (Docker / Postgres / Redis)
make lint             # Run ruff check
make format           # Auto-format codebase with ruff
make typecheck        # Run strict mypy across src/ and tests/
make imports          # Verify architectural boundary contracts via import-linter
make up / make down   # Start / stop local Postgres and Redis containers
```

### Architectural Boundaries

OSWALD enforces structural isolation via `import-linter` on every `make check` and CI run:

1. **`core/` Framework Isolation:** Pure domain logic; forbidden from importing `oswald.api`, `oswald.workers`, or `oswald.db`.
2. **`core/artifacts/` Purity:** Immutable Pydantic v2 schemas; forbidden from importing `sqlalchemy`.
3. **Single Engine Boundary:** `core/services` is the exclusive entry point into `core/orchestrator`.
4. **TUI Decoupling:** `oswald.cli.tui` depends only on `oswald.core.services.interactive` (never `config`, `core.llm`, or `local`).
5. **VCS Segregation:** Only `core/vcs` executes `git` subprocesses.

---

## Documentation

| Document | Description |
| :--- | :--- |
| [Orchestrator Guide](docs/orchestrator.md) | Interactive TUI, headless CLI, exit codes, progress logs, Python setup, and troubleshooting |
| [Architecture Specification](docs/architecture.md) | Target system architecture, state machine diagrams, and boundary rules |
| [V1 Pilot Release Review](docs/release-review.md) | Recorded V1 environment envelope and real-model Docker verification evidence |
| [Contributing Guidelines](CONTRIBUTING.md) | Local dev setup, dependency policy, Makefile targets, and PR conventions |

<details>
<summary><strong>Architecture Decision Records (ADRs)</strong></summary>

- [ADR-0001: Raw Anthropic SDK](docs/adr/0001-raw-anthropic-sdk.md)
- [ADR-0002: LLMClient Protocol](docs/adr/0002-llmclient-protocol.md)
- [ADR-0003: Artifacts-Only Context Passing](docs/adr/0003-artifacts-only-context-passing.md)
- [ADR-0004: Structured Logs, Run Events, and OTel](docs/adr/0004-structured-logs-run-events-otel.md)
- [ADR-0005: Taskiq Background Jobs](docs/adr/0005-taskiq-background-jobs.md)
- [ADR-0006: Role Write Boundaries](docs/adr/0006-role-write-boundaries.md)
- [ADR-0007: V1 Python Environment](docs/adr/0007-v1-python-environment.md)

</details>

---

## Community & Contributing

Join the OSWALD community on Slack to ask questions, share ideas, and discuss contributions:

[![Slack](https://img.shields.io/badge/chat-on_slack-purple.svg?style=for-the-badge&logo=slack)](https://join.slack.com/t/oswaldheadquarters/shared_invite/zt-4e7y8ltcy-oppiIxdJ0CBRrm6MwPkFHw)

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md), ensure `make check` passes cleanly, and use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`).
