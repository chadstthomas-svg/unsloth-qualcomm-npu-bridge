# SPDX-License-Identifier: AGPL-3.0-only
# One-step installer for the Unsloth Studio Qualcomm Hexagon NPU Bridge

$ErrorActionPreference = "Stop"

Write-Host "=== Unsloth Studio - Qualcomm Hexagon NPU Bridge Installer (.pth Shim) ===" -ForegroundColor Cyan

$studioPy = Join-Path $env:USERPROFILE ".unsloth\studio\unsloth_studio\Scripts\python.exe"
if ($env:UNSLOTH_STUDIO_HOME) {
    $studioPy = Join-Path $env:UNSLOTH_STUDIO_HOME "unsloth_studio\Scripts\python.exe"
}
elseif ($env:STUDIO_HOME) {
    $studioPy = Join-Path $env:STUDIO_HOME "unsloth_studio\Scripts\python.exe"
} elseif ($env:UNSLOTH_HOME) {
    $studioPy = Join-Path $env:UNSLOTH_HOME "studio\unsloth_studio\Scripts\python.exe"
}
if (-not (Test-Path -LiteralPath $studioPy)) {
    throw "Unsloth Studio Python environment not found at $studioPy. Install Unsloth Studio first."
}

$geniexCandidates = @(
    $env:UNSLOTH_GENIEX_BIN,
    (Join-Path $env:LOCALAPPDATA "GenieX\geniex.exe"),
    (Get-Command geniex -ErrorAction SilentlyContinue).Source,
    (Join-Path $env:LOCALAPPDATA "GenieX CLI\geniex.exe"),
    (Join-Path $env:LOCALAPPDATA "Programs\GenieX CLI\geniex.exe"),
    (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\geniex.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

$geniexCandidates = @($geniexCandidates)
if (-not $geniexCandidates) {
    Write-Host "[1/2] Installing Qualcomm GenieX CLI via winget..." -ForegroundColor Yellow
    winget install --id Qualcomm.GenieX.CLI --exact --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { throw "GenieX installation failed." }
} else {
    Write-Host "[1/2] Qualcomm GenieX CLI found at $($geniexCandidates[0])" -ForegroundColor Green
}

Write-Host "[2/2] Installing .pth runtime shim..." -ForegroundColor Yellow
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
& $studioPy (Join-Path $scriptDir "apply_patch.py") --apply
if ($LASTEXITCODE -ne 0) { throw "Failed to install the bridge." }
& $studioPy (Join-Path $scriptDir "apply_patch.py") --status
if ($LASTEXITCODE -ne 0) { throw "Bridge verification failed. See the diagnostics above." }

Write-Host "`nDone! Studio files remain 100% stock." -ForegroundColor Green
Write-Host "Restart Unsloth Studio, then find NPU models in:" -ForegroundColor Cyan
Write-Host "  1. Model Hub -> Format dropdown -> NPU" -ForegroundColor White
Write-Host "  2. Chat -> Model Picker -> NPU format filter" -ForegroundColor White
