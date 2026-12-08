<#
.SYNOPSIS
    Installs and sets up OSWALD globally on Windows.
.DESCRIPTION
    Checks prerequisites (uv or Python 3.12+, Docker), installs the `oswald` CLI
    globally using `uv tool install` (or `pip install --user` fallback),
    initializes `.env` from `.env.example` if missing, and checks Docker.
#>

[CmdletBinding()]
param(
    [switch]$Editable,
    [switch]$SkipDocker
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "==> Installing OSWALD globally from $RepoRoot" -ForegroundColor Cyan

# 1. Install CLI globally
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    Write-Host "==> Found uv: $($uvCmd.Source)" -ForegroundColor Green
    if ($Editable) {
        uv tool install --force --editable .
    } else {
        uv tool install --force .
    }
    if ($LASTEXITCODE -ne 0) {
        throw "uv tool install failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "==> uv not found, falling back to python -m pip" -ForegroundColor Yellow
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        throw "Neither 'uv' nor 'python' was found in PATH. Install uv (https://docs.astral.sh/uv/) or Python 3.12+."
    }
    if ($Editable) {
        python -m pip install --user --upgrade -e .
    } else {
        python -m pip install --user --upgrade .
    }
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed with exit code $LASTEXITCODE"
    }
}

# 2. Initialize .env if missing
$envFile = Join-Path $RepoRoot ".env"
$envExample = Join-Path $RepoRoot ".env.example"
if (-not (Test-Path $envFile) -and (Test-Path $envExample)) {
    Copy-Item $envExample $envFile
    Write-Host "==> Created .env from .env.example (edit it to add your API keys)" -ForegroundColor Green
} elseif (Test-Path $envFile) {
    Write-Host "==> Existing .env found; leaving it unchanged" -ForegroundColor DarkGray
}

# 3. Check Docker
if (-not $SkipDocker) {
    $dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
    if ($dockerCmd) {
        docker info *> $null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "==> Docker is running. Pulling python:3.12-slim sandbox image..." -ForegroundColor Green
            docker pull python:3.12-slim
        } else {
            Write-Host "==> Warning: Docker is installed but not running. Start Docker Desktop before running tasks." -ForegroundColor Yellow
        }
    } else {
        Write-Host "==> Warning: Docker not found. Docker is required for sandboxed test/code execution." -ForegroundColor Yellow
    }
}

# 4. Verify global command
$oswaldCmd = Get-Command oswald -ErrorAction SilentlyContinue
if ($oswaldCmd) {
    Write-Host "==> OSWALD installed globally at: $($oswaldCmd.Source)" -ForegroundColor Green
    Write-Host "    Run 'oswald' to launch the TUI or 'oswald --help' for CLI options." -ForegroundColor Cyan
} else {
    Write-Host "==> OSWALD installed, but 'oswald' is not yet in your current PATH." -ForegroundColor Yellow
    Write-Host "    Restart your terminal or add '$env:USERPROFILE\.local\bin' to your PATH." -ForegroundColor Yellow
}
