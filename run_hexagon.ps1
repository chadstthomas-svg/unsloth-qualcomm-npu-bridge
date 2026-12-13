# SPDX-License-Identifier: AGPL-3.0-only
# Use this checkout and an opt-in llama-server for this Studio session only.
[CmdletBinding()]
param(
    [string]$Server = "$env:LOCALAPPDATA\Unsloth\Hexagon\93cf736\build\bin\llama-server.exe",
    [string]$Cache,
    [ValidateSet("Studio", "Check", "Test", "Benchmark")]
    [string]$Mode = "Studio",
    [string]$Checkpoint = "unsloth/Qwen3-0.6B-GGUF:Q4_0",
    [ValidateRange(1, 1000)][int]$Runs = 5,
    [ValidateRange(1024, 65536)][int]$ContextSize = 4096,
    [switch]$Inventory,
    [switch]$KVSweep,
    [switch]$DirectOnly
)
$ErrorActionPreference = "Stop"
$moonBeamServer = "$env:LOCALAPPDATA\Unsloth\Hexagon\93cf736-mb3\build\bin\llama-server.exe"
if (-not $PSBoundParameters.ContainsKey("Server") -and (Test-Path -LiteralPath $moonBeamServer -PathType Leaf)) {
    $Server = $moonBeamServer
}
$studioHome = $env:UNSLOTH_STUDIO_HOME
if (-not $studioHome) { $studioHome = $env:STUDIO_HOME }
if (-not $studioHome -and $env:UNSLOTH_HOME) { $studioHome = Join-Path $env:UNSLOTH_HOME "studio" }
if (-not $studioHome) { $studioHome = "$env:USERPROFILE\.unsloth\studio" }
$scripts = Join-Path $studioHome "unsloth_studio\Scripts"
$python = Join-Path $scripts "python.exe"
$oldBridge = $env:UNSLOTH_QUALCOMM_BRIDGE_HOME
$oldServer = $env:UNSLOTH_HEXAGON_SERVER
$oldCache = $env:GENIEX_DATADIR
try {
    $env:UNSLOTH_QUALCOMM_BRIDGE_HOME = $PSScriptRoot
    $env:UNSLOTH_HEXAGON_SERVER = (Resolve-Path -LiteralPath $Server).Path
    if ($Cache) { $env:GENIEX_DATADIR = (Resolve-Path -LiteralPath $Cache).Path }
    & $python "$PSScriptRoot\apply_patch.py" --status
    if ($LASTEXITCODE) { throw "Bridge status failed. See the diagnostics above." }
    $devices = & $env:UNSLOTH_HEXAGON_SERVER --list-devices
    if ($LASTEXITCODE -or -not ($devices -match "HTP0:")) { throw "Could not enumerate HTP0." }
    Write-Output $devices
    switch ($Mode) {
        "Check" { return }
        "Test" { & $python "$PSScriptRoot\test_bridge.py" }
        "Benchmark" {
            $options = @("--server", $env:UNSLOTH_HEXAGON_SERVER, "--checkpoint", $Checkpoint,
                         "--runs", $Runs, "--ctx", $ContextSize)
            if ($KVSweep) { $options += "--kv-sweep" }
            if ($Inventory) { $options += "--inventory" }
            if ($DirectOnly) { $options += "--direct-only" }
            & $python "$PSScriptRoot\benchmark_hexagon.py" @options
        }
        "Studio" { & "$scripts\unsloth.exe" studio --host 127.0.0.1 }
    }
    if ($LASTEXITCODE) { throw "$Mode exited with code $LASTEXITCODE" }
} finally {
    $env:UNSLOTH_QUALCOMM_BRIDGE_HOME = $oldBridge
    $env:UNSLOTH_HEXAGON_SERVER = $oldServer
    $env:GENIEX_DATADIR = $oldCache
}
