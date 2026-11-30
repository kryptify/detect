<#
.SYNOPSIS
    Create .venv from the bundled Python and wheels. Works with no internet connection and needs nothing installed.

.DESCRIPTION
    Picks the PyTorch build automatically: the CUDA bundle if an NVIDIA GPU is present, otherwise the CPU bundle.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

.EXAMPLE
    # Force the CPU build even on a PC with an NVIDIA GPU:
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Device cpu
#>
[CmdletBinding()]
param(
    # auto = CUDA bundle if an NVIDIA GPU is found, else CPU bundle.
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Device = "auto",
    # Use this Python instead of the bundled portable one (must match the bundle's Python version).
    [string]$Python = "",
    # Delete and recreate .venv.
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $Root ".venv"
$py = Join-Path $venv "Scripts\python.exe"
$marker = Join-Path $venv "detect-bundle.txt"

# --- choose the wheel bundle ------------------------------------------------------------------
$bundles = @(Get-ChildItem (Join-Path $Root "vendor\wheels") -Directory -Filter "win-*" -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty Name)
if (-not $bundles) { throw "No Windows bundle in vendor\wheels. The project folder is incomplete; copy it again from the source." }
$cpuBundle = $bundles | Where-Object { $_ -like "win-cpu-*" } | Select-Object -First 1
$cudaBundle = $bundles | Where-Object { $_ -notlike "win-cpu-*" } | Sort-Object -Descending | Select-Object -First 1

$gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name)
$nvidia = $gpus | Where-Object { $_ -match "NVIDIA" } | Select-Object -First 1
Write-Host "Graphics: $($gpus -join ', ')"

$target = switch ($Device) {
    "cpu"  { if ($cpuBundle) { $cpuBundle } else { throw "No CPU bundle (win-cpu-*) in vendor\wheels." } }
    "cuda" { if ($cudaBundle) { $cudaBundle } else { throw "No CUDA bundle in vendor\wheels." } }
    default {
        if ($nvidia -and $cudaBundle) { $cudaBundle }
        elseif ($cpuBundle) { $cpuBundle }
        else { $cudaBundle }   # CUDA build also runs on the CPU
    }
}
Write-Host "Bundle:   $target $(if ($target -like 'win-cpu-*') { '(CPU)' } else { '(NVIDIA CUDA)' })"

$wheelDir = Join-Path $Root "vendor\wheels\$target"
$lockFile = Join-Path $Root "requirements\lock\$target.txt"
$needTag = $target.Split("-")[-1].Replace("py", "")          # e.g. 310
$needVersion = $needTag.Substring(0, 1) + "." + $needTag.Substring(1)

# A clone made without Git LFS has small text pointers instead of the wheels and weights.
function Get-LfsPointers([string]$Dir, [string]$Filter) {
    @(Get-ChildItem $Dir -File -Filter $Filter -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -lt 1024 -and (Get-Content $_.FullName -TotalCount 1) -like "version https://git-lfs*" })
}
$pointers = Get-LfsPointers $wheelDir "*.whl"
if ($pointers) {
    throw "$($pointers.Count) wheels in vendor\wheels\$target are Git LFS pointers, not the real files. Run 'git lfs install' and 'git lfs pull' in the project folder (needs internet once), or copy the full folder instead."
}
$weightPointers = Get-LfsPointers (Join-Path $Root "weights") "*.pt"
if ($weightPointers) {
    Write-Warning "Not downloaded (Git LFS pointers, unusable): $(($weightPointers | ForEach-Object Name) -join ', ')"
}

# --- choose Python ----------------------------------------------------------------------------
if (-not $Python) {
    $portable = Get-ChildItem (Join-Path $Root "vendor\python") -Directory -Filter "cpython-$needVersion.*-windows-x86_64-none" -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($portable) { $Python = Join-Path $portable.FullName "python.exe" }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { $Python = "python" }
    else { throw "No bundled Python in vendor\python and no Python on PATH. The project folder is incomplete." }
}
$have = (& $Python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')").Trim()
if ($have -ne $needVersion) {
    throw "Bundle $target needs Python $needVersion but '$Python' is Python $have."
}
Write-Host "Python:   $Python ($have)"

# --- (re)create .venv -------------------------------------------------------------------------
$reason = $null
if ($Recreate) { $reason = "requested" }
elseif (-not (Test-Path $py)) { $reason = "new" }
else {
    $works = $true
    try { & $py -c "import sys" 2>$null; if ($LASTEXITCODE -ne 0) { $works = $false } } catch { $works = $false }
    if (-not $works) { $reason = "existing .venv is broken (folder moved or Python changed)" }
    elseif (-not (Test-Path $marker) -or (Get-Content $marker -Raw).Trim() -ne $target) { $reason = "switching bundle to $target" }
}
if ($reason) {
    if (Test-Path $venv) { Remove-Item -Recurse -Force $venv }
    Write-Host "Creating .venv ($reason)"
    & $Python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}

Write-Host "Installing $target from vendor\wheels (offline)"
& $py -m pip install --no-index --find-links $wheelDir -r $lockFile --disable-pip-version-check --quiet
if ($LASTEXITCODE -ne 0) { throw "Offline install failed" }
[IO.File]::WriteAllText($marker, $target)

Write-Host "`nEnvironment check:"
Push-Location $Root
try { & $py -m detect check } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw "Environment check failed" }
Write-Host "`nReady. Run commands with:  .\detect <command>   (see docs\MANUAL.md)" -ForegroundColor Green
