param(
    [Parameter(Mandatory=$true)][string]$WorkspaceDir,
    [string]$Mode = "pre-merge",
    [string]$Tier = "1,2",
    [string]$JsonOut = "e2e_win11_smoke.json"
)

$ErrorActionPreference = "Stop"

$MsysBin = "C:\msys64\ucrt64\bin"
$CmakeExe = if (Test-Path "$MsysBin\cmake.exe") { "$MsysBin\cmake.exe" } else { "cmake" }
$NinjaExe = if (Test-Path "$MsysBin\ninja.exe") { "$MsysBin\ninja.exe" } else { "ninja" }
$ClangC = "$MsysBin\clang.exe"
$ClangCxx = "$MsysBin\clang++.exe"
$PyExe = if (Test-Path "$MsysBin\python.exe") { "$MsysBin\python.exe" } else { "python" }

$LibDir = Join-Path $WorkspaceDir "build-e2e-lib"
$BinDir = Join-Path $WorkspaceDir "build-e2e-tests"

$env:PATH = "$LibDir;$MsysBin;$env:PATH"

Write-Host "[win11] Configuring Moonlab library in $LibDir..."
& $CmakeExe -S $WorkspaceDir -B $LibDir -G Ninja `
    -DCMAKE_MAKE_PROGRAM="$NinjaExe" `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER="$ClangC" `
    -DCMAKE_CXX_COMPILER="$ClangCxx" `
    -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld" `
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" `
    -DQSIM_BUILD_TESTS=OFF `
    -DQSIM_BUILD_EXAMPLES=OFF `
    -DQSIM_BUILD_BENCHMARKS=OFF `
    -DQSIM_ENABLE_FUZZING=OFF `
    -DQSIM_ENABLE_OPENMP=OFF `
    -DQSIM_WERROR=OFF
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[win11] Building quantumsim & hw_rng_probe..."
& $CmakeExe --build $LibDir --target quantumsim hw_rng_probe -j 8
if ($LASTEXITCODE -ne 0) {
    Write-Host "[win11] Shared DLL link failed; falling back to static libquantumsim.a..."
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $LibDir
    & $CmakeExe -S $WorkspaceDir -B $LibDir -G Ninja `
        -DCMAKE_MAKE_PROGRAM="$NinjaExe" `
        -DCMAKE_BUILD_TYPE=Release `
        -DCMAKE_C_COMPILER="$ClangC" `
        -DCMAKE_CXX_COMPILER="$ClangCxx" `
        -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" `
        -DQSIM_BUILD_SHARED=OFF `
        -DQSIM_BUILD_STATIC=ON `
        -DQSIM_BUILD_TESTS=OFF `
        -DQSIM_BUILD_EXAMPLES=OFF `
        -DQSIM_BUILD_BENCHMARKS=OFF `
        -DQSIM_ENABLE_FUZZING=OFF `
        -DQSIM_ENABLE_OPENMP=OFF `
        -DQSIM_WERROR=OFF
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $CmakeExe --build $LibDir --target quantumsim hw_rng_probe -j 8
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[win11] Configuring & building tests/e2e in $BinDir..."
& $CmakeExe -S (Join-Path $WorkspaceDir "tests\e2e") -B $BinDir -G Ninja `
    -DCMAKE_MAKE_PROGRAM="$NinjaExe" `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_C_COMPILER="$ClangC" `
    -DCMAKE_CXX_COMPILER="$ClangCxx" `
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" `
    -DMOONLAB_LIB_DIR="$LibDir"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $CmakeExe --build $BinDir -j 8
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$env:PYTHONDONTWRITEBYTECODE = "1"
Write-Host "[win11] Running E2E suite (mode=$Mode tier=$Tier)..."
& $PyExe -B (Join-Path $WorkspaceDir "tests\e2e\run_e2e.py") `
    --remote local `
    --mode $Mode `
    --tier $Tier `
    --lib-dir $LibDir `
    --bin-dir $BinDir `
    --json-out $JsonOut
exit $LASTEXITCODE
