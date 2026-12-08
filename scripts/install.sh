#!/usr/bin/env bash
set -euo pipefail

# Installs and sets up OSWALD globally on Linux/macOS.
# Usage: ./scripts/install.sh [--editable] [--skip-docker]

EDITABLE=false
SKIP_DOCKER=false

for arg in "$@"; do
  case "$arg" in
    --editable) EDITABLE=true ;;
    --skip-docker) SKIP_DOCKER=true ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--editable] [--skip-docker]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Installing OSWALD globally from $REPO_ROOT"

# 1. Install CLI globally
if command -v uv >/dev/null 2>&1; then
  echo "==> Found uv: $(command -v uv)"
  if [ "$EDITABLE" = true ]; then
    uv tool install --force --editable .
  else
    uv tool install --force .
  fi
elif command -v python3 >/dev/null 2>&1; then
  echo "==> uv not found, falling back to python3 -m pip"
  if [ "$EDITABLE" = true ]; then
    python3 -m pip install --user --upgrade -e .
  else
    python3 -m pip install --user --upgrade .
  fi
else
  echo "Error: Neither 'uv' nor 'python3' was found in PATH." >&2
  exit 1
fi

# 2. Initialize .env if missing
if [ ! -f "$REPO_ROOT/.env" ] && [ -f "$REPO_ROOT/.env.example" ]; then
  cp "$REPO_ROOT/.env.example" "$REPO_ROOT/.env"
  echo "==> Created .env from .env.example (edit it to add your API keys)"
elif [ -f "$REPO_ROOT/.env" ]; then
  echo "==> Existing .env found; leaving it unchanged"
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

# 4. Verify global command
if command -v oswald >/dev/null 2>&1; then
  echo "==> OSWALD installed globally at: $(command -v oswald)"
  echo "    Run 'oswald' to launch the TUI or 'oswald --help' for CLI options."
else
  echo "==> OSWALD installed, but 'oswald' is not yet in your current PATH."
  echo "    Restart your shell or add \"\$HOME/.local/bin\" to your PATH."
fi
