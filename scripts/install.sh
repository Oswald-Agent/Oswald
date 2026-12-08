#!/usr/bin/env bash
set -euo pipefail

# Installs and sets up OSWALD globally on Linux/macOS.
# Usage: ./scripts/install.sh [--editable] [--skip-docker] [--force]

EDITABLE=false
SKIP_DOCKER=false
FORCE=false

for arg in "$@"; do
  case "$arg" in
    --editable) EDITABLE=true ;;
    --skip-docker) SKIP_DOCKER=true ;;
    --force) FORCE=true ;;
    -h|--help)
      echo "Usage: $0 [--editable] [--skip-docker] [--force]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--editable] [--skip-docker] [--force]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Installing OSWALD globally from $REPO_ROOT"

# 1. Install CLI globally
INSTALL_BIN_DIR=""
if command -v uv >/dev/null 2>&1; then
  echo "==> Found uv: $(command -v uv)"
  UV_ARGS=(tool install)
  if [ "$FORCE" = true ]; then
    UV_ARGS+=(--force)
  fi
  if [ "$EDITABLE" = true ]; then
    UV_ARGS+=(--editable)
  fi
  UV_ARGS+=(.)
  uv "${UV_ARGS[@]}"
  INSTALL_BIN_DIR="$(uv tool dir --bin)"
elif command -v python3 >/dev/null 2>&1; then
  echo "==> uv not found, falling back to python3 -m pip"
  PIP_ARGS=(-m pip install --user)
  if [ "$FORCE" = true ]; then
    PIP_ARGS+=(--upgrade --force-reinstall)
  fi
  if [ "$EDITABLE" = true ]; then
    PIP_ARGS+=(-e)
  fi
  PIP_ARGS+=(.)
  python3 "${PIP_ARGS[@]}"
  INSTALL_BIN_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_path("scripts", "posix_user"))')"
else
  echo "Error: Neither 'uv' nor 'python3' was found in PATH." >&2
  exit 1
fi

# 2. Initialize .env if missing (create exclusively so existing files/dirs/symlinks are preserved)
ENV_FILE="$REPO_ROOT/.env"
ENV_EXAMPLE="$REPO_ROOT/.env.example"
if [ -e "$ENV_FILE" ] || [ -L "$ENV_FILE" ]; then
  echo "==> Existing .env path found; leaving it unchanged"
elif [ -f "$ENV_EXAMPLE" ]; then
  if (set -o noclobber; cat "$ENV_EXAMPLE" > "$ENV_FILE") 2>/dev/null; then
    echo "==> Created .env from .env.example (edit it to add your API keys)"
  else
    echo "==> Existing .env path found; leaving it unchanged"
  fi
fi

# 3. Check Docker
if [ "$SKIP_DOCKER" = false ]; then
  if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then
      echo "==> Docker is running. Pulling python:3.12-slim sandbox image..."
      docker pull python:3.12-slim
    else
      echo "==> Warning: Docker is installed but not running. Start Docker before running tasks."
    fi
  else
    echo "==> Warning: Docker not found. Docker is required for sandboxed execution."
  fi
fi

# 4. Verify global command at actual install destination
INSTALLED_BIN="$INSTALL_BIN_DIR/oswald"
if [ ! -x "$INSTALLED_BIN" ]; then
  echo "Error: Expected installed executable at '$INSTALLED_BIN', but it was not found." >&2
  exit 1
fi

echo "==> OSWALD installed at: $INSTALLED_BIN"
PATH_OSWALD="$(command -v oswald 2>/dev/null || true)"
if [ -n "$PATH_OSWALD" ]; then
  RESOLVED_INSTALLED="$(cd "$(dirname "$INSTALLED_BIN")" && pwd -P)/$(basename "$INSTALLED_BIN")"
  RESOLVED_PATH_OSWALD="$(cd "$(dirname "$PATH_OSWALD")" && pwd -P)/$(basename "$PATH_OSWALD")"
  if [ "$RESOLVED_INSTALLED" = "$RESOLVED_PATH_OSWALD" ]; then
    echo "==> Verified 'oswald' on PATH resolves to: $PATH_OSWALD"
    echo "    Run 'oswald' to launch the TUI or 'oswald --help' for CLI options."
  else
    echo "==> Warning: 'oswald' on PATH ($PATH_OSWALD) differs from the newly installed binary ($INSTALLED_BIN)." >&2
    echo "    Prepend \"$INSTALL_BIN_DIR\" to your PATH or run \"$INSTALLED_BIN\" directly." >&2
  fi
else
  echo "==> Note: 'oswald' is not yet in your current PATH."
  echo "    Restart your shell or add \"$INSTALL_BIN_DIR\" to your PATH."
fi
