"""Shared repository path normalization, diff parsing, and scope validation."""

import re
from collections.abc import Iterable

from oswald.core.tools.coder.edit import is_protected_path
from oswald.core.tools.test_paths import TestPath, classify_test_path

_DIFF_GIT_RE = re.compile(r'^diff --git (?:"a/(.+?)"|a/(.+?)) (?:"b/(.+?)"|b/(.+?))$')
_HEADER_A_RE = re.compile(r'^--- (?:"a/(.+?)"|a/(.+?))$')
_HEADER_B_RE = re.compile(r'^\+\+\+ (?:"b/(.+?)"|b/(.+?))$')


def normalize_repo_path(path: str) -> str:
    """Normalize a repository-relative path for consistent scope comparisons."""
    clean = path.strip().strip('"').replace("\\", "/")
    while clean.startswith("./") or clean.startswith("/"):
        if clean.startswith("./"):
            clean = clean.removeprefix("./")
        elif clean.startswith("/"):
            clean = clean.removeprefix("/")
    return clean


def parse_diff_paths(diff: str) -> list[str]:
    """Extract unique normalized relative paths touched in a unified git diff.

    Captures both source (`a/...`) and destination (`b/...`) paths from `diff --git`
    headers (including renames and deletions) as well as top-level `--- a/` and
    `+++ b/` file headers outside hunk bodies.
    """
    paths: list[str] = []
    seen: set[str] = set()
    in_hunk = False

    def _record(raw: str | None) -> None:
        if not raw:
            return
        normalized = normalize_repo_path(raw)
        if normalized and normalized not in seen:
            seen.add(normalized)
            paths.append(normalized)

    for line in diff.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
            match = _DIFF_GIT_RE.match(line)
            if match:
                _record(match.group(1) or match.group(2))
                _record(match.group(3) or match.group(4))
            continue

        if line.startswith("@@ "):
            in_hunk = True
            continue

        if not in_hunk:
            if line.startswith("--- "):
                match_a = _HEADER_A_RE.match(line)
                if match_a:
                    _record(match_a.group(1) or match_a.group(2))
            elif line.startswith("+++ "):
                match_b = _HEADER_B_RE.match(line)
                if match_b:
                    _record(match_b.group(1) or match_b.group(2))

    return paths


def collect_candidate_paths(diff: str, files_changed: Iterable[str] = ()) -> list[str]:
    """Build the deduplicated, normalized list of all paths in a review candidate."""
    paths: list[str] = []
    seen: set[str] = set()

    for raw in (*files_changed, *parse_diff_paths(diff)):
        normalized = normalize_repo_path(raw)
        if normalized and normalized not in seen:
            seen.add(normalized)
            paths.append(normalized)

    return paths


def find_out_of_scope_paths(
    candidate_paths: Iterable[str],
    *,
    target_files: Iterable[str],
    permitted_test_files: Iterable[str] = (),
    permitted_test_roots: Iterable[str] = (),
    permitted_test_support: Iterable[str] = (),
) -> list[str]:
    """Return sorted candidate paths that violate the spec and role scope policy.

    A path is permitted if it is in `target_files`, or if it is a non-protected
    test file explicitly reported by Tester in `permitted_test_files` (either
    recognized as a standard test path or located under a validated custom
    test root in `permitted_test_roots`).
    """
    targets = {normalized for path in target_files if (normalized := normalize_repo_path(path))}
    reported_tests = {
        normalized for path in permitted_test_files if (normalized := normalize_repo_path(path))
    }
    reported_roots = {
        normalized
        for root in permitted_test_roots
        if (normalized := normalize_repo_path(root)) and normalized != "."
    }

    reported_support = {
        normalized for path in permitted_test_support if (normalized := normalize_repo_path(path))
    }

    violations: set[str] = set()
    for raw in candidate_paths:
        path = normalize_repo_path(raw)
        if not path:
            continue
        if path in targets:
            continue
        kind = classify_test_path(path, reported_roots)
        if not is_protected_path(path) and (
            (kind == TestPath.CASE and path in reported_tests)
            or (kind in {TestPath.SUPPORT, TestPath.CONFIG} and path in reported_support)
        ):
            continue
        violations.add(path)

    return sorted(violations)
