# ADR-0006: Role write boundaries and trusted tests

- **Status**: Proposed
- **Issues**: #86, #11, #12

## Context

Coder and Tester use the same candidate worktree across attempts. Verification
requires a record of any approved changes to the tests that judge the candidate.

## Decision

| Path | Coder | Tester |
| --- | --- | --- |
| Application source such as `src/parser.py` | Add, modify, or delete within planned targets | Deny |
| Cases such as `src/App.test.tsx`, `server_test.go`, and `spec/client_spec.rb` | Deny | Add new cases and revise task additions. Require approval to modify or delete baseline cases |
| Test support such as `tests/fixtures/input.json` and suite-local snapshots | Deny | Apply the case write rules. Count support files as dependencies of the suite |
| Dedicated runner configuration such as `pytest.ini` and `conftest.py` | Deny | Require approval for additions, modifications, and deletions |
| Protected manifests, lockfiles, and CI configuration | Require explicit scope | Deny |
| Files inside an approved custom root such as `qa/contracts/` | Deny | Apply the same case, support, and runner configuration rules |

The baseline comes from the task's base commit and stays fixed across retries.
The human who approves the plan authorizes amendments by exact path, operation,
baseline digest, reason, and affected acceptance criterion. A rename requires a
deletion and an addition. A runner-relevant change in a mixed-purpose manifest
needs explicit human review during plan approval.

The report records original and amended execution against the candidate, along
with the amendment details. For example, a requirement that changes empty input
from returning a null value to raising an error can supersede the old assertion
after a human approves the amendment. Record the outcome of the old assertion
and the result of the amended suite. If comparable evidence is unavailable, mark
the comparison unverified.

## Regression cases

- Check both roles against test additions, modifications, and deletions across
  Python, JavaScript, Go, Ruby, fixture directories, and configured test roots.
- Keep a task addition writable across retries while preserving baseline identity.
- Check runner config additions, stale approval digests, and custom-root boundaries.
- Reject verification based on unauthorized test changes made during a command.
- Check original and amended report outcomes and load reports from older runs.

## Approving a change

In the saved plan editor, list custom test directories under `test_roots`.
List reviewed changes to recognized runner settings in `pyproject.toml` and
`package.json` under `runner_manifest_paths` and keep those manifests in
`target_files`. For a dedicated test input, add a `test_amendments` entry with
`path`, `operation`, `baseline_sha256`, `reason`, and `criterion`. Use the
exact acceptance criterion text and an empty digest for an addition.

Tester runs the original command before it applies the amendment and repeats
the command after editing. The artifact records both command results and their
test counts. On retry, Tester restores recorded amendments to the task baseline
so it can repeat the comparison against the new source candidate.
