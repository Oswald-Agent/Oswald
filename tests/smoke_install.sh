#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
smoke_dir="$(mktemp -d)"
trap 'rm -rf -- "$smoke_dir"' EXIT

repo="$smoke_dir/repo"
isolated="$smoke_dir/isolated"
mkdir -p "$repo" "$isolated"

cp "$project_dir/pyproject.toml" "$project_dir/README.md" "$project_dir/.env.example" "$repo/"
cp -R "$project_dir/src" "$project_dir/scripts" "$repo/"
chmod +x "$repo/scripts/install.sh"

# 1. Fresh install with .env as a directory containing a sentinel file
mkdir -p "$repo/.env"
printf 'keep\n' > "$repo/.env/sentinel"

export UV_TOOL_DIR="$smoke_dir/uv-tools-1"
export UV_TOOL_BIN_DIR="$smoke_dir/uv-bin-1"
mkdir -p "$UV_TOOL_BIN_DIR"

(
  cd "$repo"
  PATH="$UV_TOOL_BIN_DIR:$PATH" ./scripts/install.sh --skip-docker
)

test -d "$repo/.env"
test "$(cat "$repo/.env/sentinel")" = "keep"
test ! -e "$repo/.env/.env.example"
test -x "$UV_TOOL_BIN_DIR/oswald"

help_out="$(cd "$isolated" && "$UV_TOOL_BIN_DIR/oswald" --help)"
printf '%s\n' "$help_out" | grep -q -- "--approve"

# 2. Collision refusal without --force, and explicit replacement with --force
rm -rf "$repo/.env"
export UV_TOOL_DIR="$smoke_dir/uv-tools-2"
export UV_TOOL_BIN_DIR="$smoke_dir/uv-bin-2"
mkdir -p "$UV_TOOL_BIN_DIR"
printf '#!/bin/sh\necho dummy\n' > "$UV_TOOL_BIN_DIR/oswald"
chmod +x "$UV_TOOL_BIN_DIR/oswald"

if (cd "$repo" && PATH="$UV_TOOL_BIN_DIR:$PATH" ./scripts/install.sh --skip-docker >/dev/null 2>&1); then
  echo "Expected install.sh without --force to fail on pre-existing oswald binary" >&2
  exit 1
fi
grep -q "dummy" "$UV_TOOL_BIN_DIR/oswald"

(
  cd "$repo"
  PATH="$UV_TOOL_BIN_DIR:$PATH" ./scripts/install.sh --skip-docker --force
)
test -f "$repo/.env"
help_out_2="$(cd "$isolated" && "$UV_TOOL_BIN_DIR/oswald" --help)"
printf '%s\n' "$help_out_2" | grep -q -- "--approve"

# 3. PATH shadowing check reports actual install destination and warns
shadow_bin="$smoke_dir/shadow-bin"
mkdir -p "$shadow_bin"
printf '#!/bin/sh\necho shadow\n' > "$shadow_bin/oswald"
chmod +x "$shadow_bin/oswald"

export UV_TOOL_DIR="$smoke_dir/uv-tools-3"
export UV_TOOL_BIN_DIR="$smoke_dir/uv-bin-3"
mkdir -p "$UV_TOOL_BIN_DIR"

(
  cd "$repo"
  PATH="$shadow_bin:$PATH" ./scripts/install.sh --skip-docker >"$smoke_dir/shadow.out" 2>"$smoke_dir/shadow.err"
)

grep -q "$UV_TOOL_BIN_DIR/oswald" "$smoke_dir/shadow.out"
grep -q "differs from the newly installed binary" "$smoke_dir/shadow.err"

echo "Fresh install smoke test (Bash) passed."
