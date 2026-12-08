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
    [switch]$SkipDocker,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "==> Installing OSWALD globally from $RepoRoot" -ForegroundColor Cyan

# 1. Install CLI globally
$installBinDir = $null
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    Write-Host "==> Found uv: $($uvCmd.Source)" -ForegroundColor Green
    $uvArgs = @("tool", "install")
    if ($Force) { $uvArgs += "--force" }
    if ($Editable) { $uvArgs += "--editable" }
    $uvArgs += "."
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & uv @uvArgs
        $uvExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($uvExit -ne 0) {
        throw "uv tool install failed with exit code $uvExit"
    }
    $installBinDir = (& uv tool dir --bin).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($installBinDir)) {
        throw "Failed to determine uv tool bin directory"
    }
} else {
    Write-Host "==> uv not found, falling back to python -m pip" -ForegroundColor Yellow
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        throw "Neither 'uv' nor 'python' was found in PATH. Install uv (https://docs.astral.sh/uv/) or Python 3.12+."
    }
    $pipArgs = @("-m", "pip", "install", "--user")
    if ($Force) { $pipArgs += @("--upgrade", "--force-reinstall") }
    if ($Editable) { $pipArgs += "-e" }
    $pipArgs += "."
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & python @pipArgs
        $pipExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($pipExit -ne 0) {
        throw "pip install failed with exit code $pipExit"
    }
    $installBinDir = (& python -c "import sysconfig; print(sysconfig.get_path('scripts', 'nt_user'))").Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($installBinDir)) {
        throw "Failed to determine Python user scripts directory"
    }
}

# 2. Initialize .env if missing (create exclusively so existing files/dirs/symlinks are preserved)
$envFile = Join-Path $RepoRoot ".env"
$envExample = Join-Path $RepoRoot ".env.example"
$existingEnv = Get-Item -LiteralPath $envFile -Force -ErrorAction SilentlyContinue
if ($null -ne $existingEnv) {
    Write-Host "==> Existing .env path found; leaving it unchanged" -ForegroundColor DarkGray
} elseif (Test-Path -LiteralPath $envExample -PathType Leaf) {
    try {
        [System.IO.File]::Copy($envExample, $envFile, $false)
        Write-Host "==> Created .env from .env.example (edit it to add your API keys)" -ForegroundColor Green
    } catch [System.IO.IOException] {
        Write-Host "==> Existing .env path found; leaving it unchanged" -ForegroundColor DarkGray
    }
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

# 4. Verify global command at actual install destination
$installedBin = Join-Path $installBinDir "oswald.exe"
if (-not (Test-Path -LiteralPath $installedBin -PathType Leaf)) {
    throw "Expected installed executable at '$installedBin', but it was not found."
}

Write-Host "==> OSWALD installed at: $installedBin" -ForegroundColor Green
$oswaldCmd = Get-Command oswald -ErrorAction SilentlyContinue
if ($oswaldCmd) {
    $resolvedInstalled = [System.IO.Path]::GetFullPath($installedBin)
    $resolvedPath = [System.IO.Path]::GetFullPath($oswaldCmd.Source)
    if ($resolvedInstalled.Equals($resolvedPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        Write-Host "==> Verified 'oswald' on PATH resolves to: $($oswaldCmd.Source)" -ForegroundColor Green
        Write-Host "    Run 'oswald' to launch the TUI or 'oswald --help' for CLI options." -ForegroundColor Cyan
    } else {
        Write-Warning "'oswald' on PATH ($($oswaldCmd.Source)) differs from the newly installed binary ($installedBin)."
        Write-Host "    Prepend '$installBinDir' to your PATH or run '$installedBin' directly." -ForegroundColor Yellow
    }
} else {
    Write-Host "==> Note: 'oswald' is not yet in your current PATH." -ForegroundColor Yellow
    Write-Host "    Restart your terminal or add '$installBinDir' to your PATH." -ForegroundColor Yellow
}
