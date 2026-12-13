# SPDX-License-Identifier: AGPL-3.0-only
# Build native Windows ARM64 llama-server and llama-bench against a matched local GenieX backend.
[CmdletBinding()]
param(
    [string]$Output = "$env:LOCALAPPDATA\Unsloth\Hexagon\93cf736-mb3",
    [string]$GenieX = "$env:LOCALAPPDATA\GenieX",
    [string]$LlvmBin = "$env:USERPROFILE\.unsloth\tools\llvm-arm64\LLVM\bin",
    [ValidateRange(1,64)][int]$Jobs = 3
)
$ErrorActionPreference = "Stop"
$revision = "93cf736a8d1d46aa922e27eb64aa712bcd5ebc30"
$hashes = @{
    "ggml-hexagon.dll" = "004F50858862C5C44A94EABF7754D75521ED4457D48024F94A5FC7A2E14F1D96"
    "libggml-htp-v73.so" = "43786E2AA9EBC70CB17A879C1FF821263CB1FC4A673CA08720C7BE25A8AA0DDD"
    "libggml-htp-v75.so" = "D940820955EB4331B252EBB359BC37CE36B31DF7432EB1B72CCDD762AA292033"
    "libggml-htp-v79.so" = "9A4DE6E9FEB52A5B60D90187E276ABA519F0741E58ADE918AFD57DC235750E70"
    "libggml-htp-v81.so" = "A628F42C50788CB6C9AB797EE155C84FA9D1DB32D6AAF59C0BB56C6DDFAAC482"
    "libggml-htp-v85.so" = "9EEA42F6854607C48052B89283A480D70CD454CE6EE6A76B5B5C66B8E9092D9F"
    "libggml-htp.cat" = "CBFF7CBFA391F0A79C78432572EF926BBBC07C9D6889DDD21E2A4E48FFA3A8E9"
}
function Assert-BuildStep([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit $LASTEXITCODE)" }
}

if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne "Arm64") {
    throw "Use Windows on ARM64."
}
if (Test-Path -LiteralPath $Output) { throw "Choose a new -Output directory to keep existing builds intact." }
if (-not $env:VSCMD_VER) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
    if (-not $vs) { throw "Install Visual Studio C++ ARM64 tools, CMake and Ninja." }
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments "-arch=arm64 -host_arch=arm64"
}
if ($env:VSCMD_ARG_TGT_ARCH -ne "arm64") { throw "Use an ARM64 Developer PowerShell." }
if (Test-Path -LiteralPath $LlvmBin) { $env:PATH = "$LlvmBin;$env:PATH" }
Get-Command git,cmake,ninja,clang-cl,llvm-dlltool -ErrorAction Stop | Out-Null
$runtime = Join-Path $GenieX "llama_cpp"
$signature = Get-AuthenticodeSignature -LiteralPath "$runtime\libggml-htp.cat"
if ($signature.Status -ne "Valid") { throw "Invalid HTP catalog signature ($($signature.Status))." }
$root = (New-Item -ItemType Directory -Path $Output).FullName
$sourceDir = Join-Path $root "src"
$build = Join-Path $root "build"
$bin = (New-Item -ItemType Directory -Path "$build\bin").FullName
foreach ($file in $hashes.Keys) {
    Copy-Item -LiteralPath "$runtime\$file" -Destination $bin
    if ((Get-FileHash -LiteralPath "$bin\$file" -Algorithm SHA256).Hash -ne $hashes[$file]) {
        throw "$file does not match the tested GenieX v0.12.0 runtime. Refusing to mix builds."
    }
}
git init -q $sourceDir
Assert-BuildStep "git init"
git -C $sourceDir fetch --depth 1 https://github.com/qualcomm/llama.cpp.git $revision
Assert-BuildStep "fetch pinned source"
git -C $sourceDir checkout --detach $revision
Assert-BuildStep "checkout pinned source"

# Backport upstream Qwen4 pre-tokenization to the pinned host. It shares
# Qwen3.5's regex but takes exact vocabulary matches before BPE merges.
$vocabPath = Join-Path $sourceDir "src\llama-vocab.cpp"
$vocab = [IO.File]::ReadAllText($vocabPath)
$anchor = 'tokenizer_pre == "qwen35") {'
if ($vocab.IndexOf($anchor) -lt 0 -or $vocab.IndexOf($anchor) -ne $vocab.LastIndexOf($anchor)) {
    throw "Unexpected tokenizer source in pinned llama.cpp."
}
$qwen4 = @"
tokenizer_pre == "qwen4") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                ignore_merges = true;
                clean_spaces = false;
            } else if (
                    tokenizer_pre == "qwen35") {
"@
[IO.File]::WriteAllText($vocabPath, $vocab.Replace($anchor, $qwen4))

# Import the matching host backend. No DSP SDK, rebuilt DSP binaries or signing changes.
@'
LIBRARY ggml-hexagon.dll
EXPORTS
    ggml_backend_hexagon_reg
    ggml_backend_is_hexagon
'@ | Set-Content -Encoding ascii "$root\hexagon.def"
llvm-dlltool -m arm64 -d "$root\hexagon.def" -l "$build\ggml-hexagon.lib"
Assert-BuildStep "create ARM64 import library"
@'
add_library(ggml-hexagon SHARED IMPORTED GLOBAL)
set_target_properties(ggml-hexagon PROPERTIES
  IMPORTED_LOCATION "${CMAKE_BINARY_DIR}/bin/ggml-hexagon.dll"
  IMPORTED_IMPLIB "${CMAKE_BINARY_DIR}/ggml-hexagon.lib")
target_link_libraries(ggml PRIVATE ggml-hexagon)
'@ | Set-Content -Encoding ascii "$sourceDir\ggml\src\ggml-hexagon\CMakeLists.txt"

$flags = @(
    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl",
    "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DGGML_HEXAGON=ON", "-DGGML_CCACHE=OFF",
    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_OPENSSL=OFF"
)
cmake -S $sourceDir -B $build -G Ninja @flags
Assert-BuildStep "configure"
cmake --build $build --target llama-bench llama-server --parallel $Jobs
Assert-BuildStep "build"
$devices = & "$bin\llama-server.exe" --list-devices
Assert-BuildStep "device check"
if (-not ($devices -match "HTP0:")) { throw "The server could not enumerate HTP0." }
Write-Output "HTP0 detected. Set UNSLOTH_HEXAGON_SERVER to $bin\llama-server.exe"
