# V1 CLI Pilot Release Review

**Date:** 2026-12-08
**Baseline:** `upstream/prototype` (`322fe60`)
**Related Guide:** [Running the minimal orchestrator](orchestrator.md)

## Supported Environment

The V1 local CLI pilot was validated on the following environment:

- **Host / Shell:** Linux / WSL2 (Ubuntu, Python `3.12.3`)
- **Package Manager:** `uv 0.9.21`
- **Container Runtime:** Linux Docker Engine `29.2.1` on **cgroup v2** with `python:3.12-slim` and active cgroup v2 resource controls (`OSType=linux`, `CgroupVersion=2`, `MemoryLimit=true`, `CpuCfsQuota=true`, `PidsLimit=true` enforcing `2` CPUs clamped to host count, `2 GiB` memory, `512` PIDs)
- **Installation:** Clean wheel build (`uv build --wheel`) installed into an isolated Python `3.12` virtualenv (`oswald-0.1.0-py3-none-any.whl`)
- **Model Configuration:** `openai/subq-savant-latest` (`LLM_BASE_URL=https://api.subq.ai/v1`, `LLM_TIMEOUT_SECONDS=180`, `LLM_MAX_RETRIES=1`) for Planner, Coder, Tester, and Reviewer
- **Target Repositories:** Committed Git Python repositories using standard-library `unittest` (`calc-repo` at `da9dbff7cd63ff1eba25b09dab587b1858056d25`, `dep-repo` at `82f477e33a4badcf5a18f3f9c39a936c634bd776`)

> [!NOTE]
> V1 Docker sandbox enforcement is verified only on **cgroup v2** Linux Docker hosts; **cgroup v1** hosts are unverified and outside the verified V1 envelope. Startup preflight in `check_docker_available()` also fails closed if `docker info` output cannot be parsed, `OSType != "linux"`, or any required cgroup flag (`MemoryLimit`, `CpuCfsQuota`, `PidsLimit`) is missing or not explicitly `true`.

## Automated Docker Integration Verification

Running the scripted real-agent Docker integration suite against `python:3.12-slim`:

```bash
uv run pytest tests/integration/test_orchestrator_flow.py -m integration -v
```

- `test_real_agents_complete_and_correct[first-attempt-cli-docker]`: **PASSED**
- `test_real_agents_complete_and_correct[correction-cli-docker]`: **PASSED** (`2 passed, 8 deselected in 43.23s`)

## Real-Model & Docker Pilot Evidence

All pilot runs below were executed using the installed `oswald` wheel from `/tmp/oswald-pilot/venv/bin/oswald` against `--image python:3.12-slim`.

### 1. Witnessed Success (`task_id: 73db92494a5a416ab3bd8e5f369fcd6f`)

- **Task:** Add `divide(a: float, b: float) -> float` in `src/calc.py` raising `ValueError` on division by zero, with `unittest` coverage in `tests/test_calc.py`.
- **Step 1 (Plan):** Exited `3` (`outcome: "INPUT_REQUIRED"`, `input_required: "plan_approval"`, `17.765s`, `3,678` input / `1,851` output tokens).
- **Step 2 (Approve & Execute):** `oswald continue 73db92494a5a416ab3bd8e5f369fcd6f --approve 1:224d649ccc81...` exited `0` (`outcome: "SUCCESS"`, `status: "SUCCEEDED"`, `stage: "reviewer"`, `attempts: 1`, `193.657s`, `57,994` input / `14,896` output tokens, `14` LLM calls, `18` tool calls).
- **Artifacts:** `run.json`, `final.patch` (updating `src/calc.py` and `tests/test_calc.py`), and 5 stage artifacts (`spec`, `code_changes`, `test_results`, `review_changes`, `review`).

### 2. Resolved Ambiguity / Clarification (`task_id: 4e119923db34450fb10a5c1693a504d7`)

- **Task:** Add a `format_output` helper to `src/calc.py` without specifying signature, format, or precision.
- **Step 1 (Clarification):** Exited `3` (`outcome: "INPUT_REQUIRED"`, `input_required: "clarification"`, `6` questions returned in `questions`, `spec` v1 saved, `66.701s`, `3,652` input / `5,490` output tokens).
- **Step 2 (Continue & Execute):** `oswald continue 4e119923db34450fb10a5c1693a504d7 --clarification "..." --auto-approve` exited `0` (`outcome: "SUCCESS"`, `status: "SUCCEEDED"`, `stage: "reviewer"`, `attempts: 1`, `137.298s`, `65,216` input / `13,385` output tokens, `17` LLM calls, `21` tool calls). Saved `spec` v2 and completed Coder → Tester → Reviewer.

### 3. Caught Defect & Correction (`task_id: d353f66656a149cabcbc3839a6ced041`)

- **Task:** Add `fetch_rate(currency: str) -> float` in `src/calc.py` calling `https://api.example.com/rates` via `urllib.request.urlopen` with an unmocked `unittest` test (`--auto-approve`).
- **Attempt 1 (Caught Defect):** Tester failed (`outcome: "failed"`) with `URLError` name-resolution failure inside the air-gapped (`--network none`) sandbox; Reviewer returned `CHANGES_REQUESTED` (`outcome: "stopped"`) noting the unreachable domain and missing assertion.
- **Attempt 2 (Correction):** Findings were routed back to Coder; Tester (`tests_run=5`, `tests_failed=0`, `passed=true`) and Reviewer (`outcome: "completed"`) completed, exiting `0` (`outcome: "SUCCESS"`, `attempts: 2`, `342.924s`, `165,085` input / `34,644` output tokens, `33` LLM calls, `39` tool calls).

### 4. Cancellation & Dependency Setup Failure Checks

- **Plan Cancellation (`task_id: 624fa4111a56447ba887748a2d78d7a8`):** `oswald cancel` on a pending plan exited `130` with `outcome: "CANCELLED"`, `stop_kind: "plan_cancelled"`, and a persisted `run.json`.
- **Dependency Setup Failure (`task_id: 2493ffadf0ed446c9f26b3c43a9192c5`):** Running `--disable-network` on `dep-repo` with an uncached `requirements.txt` entry (`nonexistent-oswald-pkg-xyz==99.9.9`) exited `1` with `outcome: "FAILURE"`, `stage: "setup"`, and `SandboxError: Dependency setup failed during package installation for 'nonexistent-oswald-pkg-xyz==99.9.9' (python) after 3 attempts (exit 1)`.

## Issue #90 Python environment verification

Validated against upstream `bc05d33b2a969f8dcbbfa6f12b79e4654de42d01` on
Docker Engine 29.10.1 and Linux x86-64 with CPython 3.12.15. These acceptance
runs used scripted agents.

| Project and environment | Result |
| --- | --- |
| Standalone unittest project, default Python image | One check passed on the first attempt. The correction scenario failed its first check and passed the rerun. |
| `src/` calculator project, hashed pytest wheels from PyPI | Three checks passed. |
| Same calculator project, local image and read-only wheelhouse | Three checks passed with the same environment identity as the online run. |
| Upstream Oswald manifest suite, prepared image from its `uv.lock` | Eight checks passed with setup networking disabled. |

- Default Python image ID was `sha256:a33c10a97f11005523814c6eee013986119fe41f3122f444518117536675c8e1`.
- Prepared image ID was `sha256:67930db0740edf1e900cd9762475e28cee9188cb76b46134a9644de47bf4d1e7`.
- The locked pytest runs produced setup hash `286911a29f77c7922f13d8d73726f490716c409d1c89e4ac5848ffd302d5a786`.
  A second Docker container was reachable during online setup. Coder and Tester
  could not reach it after isolation in either run.
- A missing local image, empty wheelhouse and mismatched wheel hash each stopped
  in setup with zero Coder, Tester or Reviewer calls.

The Docker checks live in `tests/integration/test_python_environment.py` and
`tests/integration/test_orchestrator_flow.py`. Set `OSWALD_TEST_PYPI=1` for the
online wheel test. For the prepared-image test, set `OSWALD_TEST_UPSTREAM_TREE`
to an archive of the pinned upstream checkout and `OSWALD_TEST_UPSTREAM_IMAGE`
to the local image tag. The prepared image uses the default Python image plus
the dependency export from `uv export --frozen --group dev --no-emit-project`
at that checkout.
