$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $PSScriptRoot
$smokeDir = Join-Path ([System.IO.Path]::GetTempPath()) ("oswald-smoke-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $smokeDir | Out-Null

$origToolDir = $env:UV_TOOL_DIR
$origToolBinDir = $env:UV_TOOL_BIN_DIR
$origPath = $env:PATH

try {
    $repo = Join-Path $smokeDir "repo"
    $isolated = Join-Path $smokeDir "isolated"
    New-Item -ItemType Directory -Path $repo, $isolated | Out-Null

    Copy-Item (Join-Path $projectDir "pyproject.toml"), (Join-Path $projectDir "README.md"), (Join-Path $projectDir ".env.example") -Destination $repo
    Copy-Item (Join-Path $projectDir "src"), (Join-Path $projectDir "scripts") -Destination $repo -Recurse

    # 1. Fresh install with .env as a directory containing a sentinel file
    $envDir = Join-Path $repo ".env"
    New-Item -ItemType Directory -Path $envDir | Out-Null
    Set-Content -Path (Join-Path $envDir "sentinel") -Value "keep"

    $env:UV_TOOL_DIR = Join-Path $smokeDir "uv-tools-1"
    $env:UV_TOOL_BIN_DIR = Join-Path $smokeDir "uv-bin-1"
    New-Item -ItemType Directory -Path $env:UV_TOOL_BIN_DIR | Out-Null
    $env:PATH = "$($env:UV_TOOL_BIN_DIR);$origPath"

    Push-Location $repo
    try {
        & .\scripts\install.ps1 -SkipDocker
        if ($LASTEXITCODE -ne 0) { throw "install.ps1 failed on fresh install" }
    } finally {
        Pop-Location
    }

    if (-not (Test-Path -LiteralPath $envDir -PathType Container)) { throw ".env directory was not preserved" }
    if ((Get-Content (Join-Path $envDir "sentinel") -Raw).Trim() -ne "keep") { throw ".env/sentinel was modified" }
    if (Test-Path -LiteralPath (Join-Path $envDir ".env.example")) { throw ".env/.env.example should not exist" }

    $installedExe1 = Join-Path $env:UV_TOOL_BIN_DIR "oswald.exe"
    if (-not (Test-Path -LiteralPath $installedExe1 -PathType Leaf)) { throw "Expected $installedExe1" }

    Push-Location $isolated
    try {
        $helpOut = (& $installedExe1 --help | Out-String)
        if ($LASTEXITCODE -ne 0 -or $helpOut -notmatch "--approve") {
            throw "oswald --help failed or missing --approve"
        }
    } finally {
        Pop-Location
    }

    # 2. Collision refusal without -Force, and explicit replacement with -Force
    Remove-Item -LiteralPath $envDir -Recurse -Force
    $env:UV_TOOL_DIR = Join-Path $smokeDir "uv-tools-2"
    $env:UV_TOOL_BIN_DIR = Join-Path $smokeDir "uv-bin-2"
    New-Item -ItemType Directory -Path $env:UV_TOOL_BIN_DIR | Out-Null
    $env:PATH = "$($env:UV_TOOL_BIN_DIR);$origPath"

    $dummyExe = Join-Path $env:UV_TOOL_BIN_DIR "oswald.exe"
    Set-Content -Path $dummyExe -Value "dummy-binary"

    $collisionFailed = $false
    Push-Location $repo
    try {
        & .\scripts\install.ps1 -SkipDocker *> $null
        if ($LASTEXITCODE -ne 0) { $collisionFailed = $true }
    } catch {
        $collisionFailed = $true
    } finally {
        Pop-Location
    }
    if (-not $collisionFailed) { throw "Expected install.ps1 without -Force to fail on pre-existing oswald.exe" }
    if ((Get-Content $dummyExe -Raw).Trim() -ne "dummy-binary") { throw "Pre-existing oswald.exe was overwritten without -Force" }

    Push-Location $repo
    try {
        & .\scripts\install.ps1 -SkipDocker -Force
        if ($LASTEXITCODE -ne 0) { throw "install.ps1 -Force failed" }
    } finally {
        Pop-Location
    }
    if (-not (Test-Path -LiteralPath (Join-Path $repo ".env") -PathType Leaf)) { throw "Expected .env to be created from .env.example" }

    Push-Location $isolated
    try {
        $helpOut2 = (& $dummyExe --help | Out-String)
        if ($LASTEXITCODE -ne 0 -or $helpOut2 -notmatch "--approve") {
            throw "Forced oswald --help failed or missing --approve"
        }
    } finally {
        Pop-Location
    }

    # 3. PATH shadowing check reports actual install destination and warns
    $shadowDir = Join-Path $smokeDir "shadow-bin"
    New-Item -ItemType Directory -Path $shadowDir | Out-Null
    Set-Content -Path (Join-Path $shadowDir "oswald.exe") -Value "shadow"

    $env:UV_TOOL_DIR = Join-Path $smokeDir "uv-tools-3"
    $env:UV_TOOL_BIN_DIR = Join-Path $smokeDir "uv-bin-3"
    New-Item -ItemType Directory -Path $env:UV_TOOL_BIN_DIR | Out-Null
    $env:PATH = "$shadowDir;$origPath"

    Push-Location $repo
    try {
        $shadowOutput = (& .\scripts\install.ps1 -SkipDocker *>&1 | Out-String -Width 4096)
        if ($LASTEXITCODE -ne 0) { throw "install.ps1 failed during PATH shadow test" }
    } finally {
        Pop-Location
    }

    $expectedExe3 = Join-Path $env:UV_TOOL_BIN_DIR "oswald.exe"
    if ($shadowOutput -notmatch [regex]::Escape($expectedExe3)) {
        throw "Output did not report actual install destination: $expectedExe3"
    }
    if ($shadowOutput -notmatch "differs from the newly installed binary") {
        throw "Output did not warn about shadowed PATH binary"
    }

    Write-Host "Fresh install smoke test (PowerShell) passed." -ForegroundColor Green
} finally {
    $env:UV_TOOL_DIR = $origToolDir
    $env:UV_TOOL_BIN_DIR = $origToolBinDir
    $env:PATH = $origPath
    if (Test-Path -LiteralPath $smokeDir) {
        Remove-Item -LiteralPath $smokeDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
