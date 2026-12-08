"""Shared test-path classification for role write boundaries."""

import fnmatch
from collections.abc import Collection
from enum import Enum
from pathlib import Path


class TestPath(Enum):
    CASE = "case"
    SUPPORT = "support"
    CONFIG = "config"


_TEST_DIR_NAMES = {
    "test",
    "tests",
    "__tests__",
    "spec",
    "specs",
    "qa",
    "testing",
    "e2e",
    "cypress",
    "testcases",
    "integration",
    "t",
    "autotests",
    "verification",
    "acceptance",
    "benchmarks",
}

_NON_TEST_SUBDIRS = {
    "fixtures",
    "fixture",
    "helpers",
    "helper",
    "utils",
    "util",
    "support",
    "common",
    "mocks",
    "mock",
    "data",
    "seeds",
    "seed",
}

_TEST_CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".mjs",
    ".cjs",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".scala",
    ".cs",
    ".rb",
    ".php",
    ".c",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
    ".swift",
    ".dart",
    ".zig",
    ".ex",
    ".exs",
    ".jl",
    ".sh",
}


def classify_test_path(path: str, test_roots: Collection[str] = ()) -> TestPath | None:
    """Classify test cases, support files, and runner configuration."""
    clean = path.replace("\\", "/").strip().strip("/")
    while clean.startswith("./"):
        clean = clean.removeprefix("./")
    candidate = Path(clean)
    name = candidate.name.lower()
    raw_name = candidate.name

    # 1. Known test configuration, runner, or setup manifests across stacks
    if (
        name
        in {
            "conftest.py",
            "tests.py",
            "pytest.ini",
            ".pytest.ini",
            "tox.ini",
            ".rspec",
            ".mocharc",
            "phpunit.xml",
            "phpunit.xml.dist",
            "runtests.jl",
            "setup_tests.py",
            "setup_test.py",
        }
        or fnmatch.fnmatch(name, ".mocharc.*")
        or fnmatch.fnmatch(name, "playwright.config.*")
        or fnmatch.fnmatch(name, "cypress.config.*")
        or fnmatch.fnmatch(name, "jest.config.*")
        or fnmatch.fnmatch(name, "vitest.config.*")
        or fnmatch.fnmatch(name, "jest.setup.*")
        or fnmatch.fnmatch(name, "vitest.setup.*")
        or fnmatch.fnmatch(name, "setuptests.*")
        or fnmatch.fnmatch(name, "setup_tests.*")
    ):
        return TestPath.CONFIG

    # 2. Universal language-agnostic file naming patterns:
    #    Exact: test.*, tests.* (e.g. test.py, test.sh, tests.js)
    #    Prefix: test_*.*, test-*.*, Test*.* (e.g. test_parser.c, test-main.cpp, TestMath.cs)
    #    Suffix: *_test.*, *-test.*, *_spec.*, *-spec.* (e.g. server_test.go, client_spec.rb)
    #    Class/Type naming: *Test.*, *Tests.*, *TestCase.*, *TestSuite.*, *Spec.*, *Suite.*
    #    Infix/Double-extension: *.test.*, *.spec.* (e.g. App.test.tsx, route.spec.js)
    if (
        fnmatch.fnmatch(name, "test.*")
        or fnmatch.fnmatch(name, "tests.*")
        or fnmatch.fnmatch(name, "test_*.*")
        or fnmatch.fnmatch(name, "test-*.*")
        or fnmatch.fnmatch(name, "*_test.*")
        or fnmatch.fnmatch(name, "*-test.*")
        or fnmatch.fnmatch(name, "*_spec.*")
        or fnmatch.fnmatch(name, "*-spec.*")
        or fnmatch.fnmatch(name, "*.test.*")
        or fnmatch.fnmatch(name, "*.spec.*")
        or fnmatch.fnmatchcase(raw_name, "*Test.*")
        or fnmatch.fnmatchcase(raw_name, "*Tests.*")
        or fnmatch.fnmatchcase(raw_name, "*TestCase.*")
        or fnmatch.fnmatchcase(raw_name, "*TestSuite.*")
        or fnmatch.fnmatchcase(raw_name, "*Spec.*")
        or fnmatch.fnmatchcase(raw_name, "*Suite.*")
        or fnmatch.fnmatchcase(raw_name, "Test*.*")
    ):
        return TestPath.CASE

    # 3. Code files inside recognized test directories (excluding fixture/helper subdirs)
    parent_parts = [p.lower() for p in candidate.parts[:-1]]
    if any(part in _TEST_DIR_NAMES for part in parent_parts) or any(
        clean.startswith(f"{root}/") for root in test_roots
    ):
        if candidate.suffix.lower() in _TEST_CODE_EXTENSIONS and not any(
            part in _NON_TEST_SUBDIRS for part in parent_parts
        ):
            return TestPath.CASE
        return TestPath.SUPPORT
    return None


def is_test_related_path(path: str, test_roots: Collection[str] = ()) -> bool:
    return classify_test_path(path, test_roots) is not None
