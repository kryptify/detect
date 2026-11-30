<#
.SYNOPSIS
    Create .venv from the bundled wheels. Works with no internet connection.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Python "C:\Python310\python.exe"
#>
[CmdletBinding()]
param(
    [string]$Python = "python",
    # Delete and recreate .venv.
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$targetFile = Join-Path $Root "vendor\wheels\windows-target.txt"
if (-not (Test-Path $targetFile)) {
    throw "No Windows bundle found. Run scripts\prepare_offline.ps1 on a PC with internet first."
}
$target = (Get-Content $targetFile -Raw).Trim()
$wheelDir = Join-Path $Root "vendor\wheels\$target"
$lockFile = Join-Path $Root "requirements\lock\$target.txt"
$needTag = $target.Split("-")[-1].Replace("py", "")          # e.g. 310
$needVersion = $needTag.Substring(0, 1) + "." + $needTag.Substring(1)

$cmd = Get-Command $Python -ErrorAction SilentlyContinue
if (-not $cmd) {
    $installer = Get-ChildItem (Join-Path $Root "vendor\python") -Filter "python-*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    $hint = if ($installer) { "Install it from $($installer.FullName) (tick 'Add python.exe to PATH')." } else { "" }
    throw "Python $needVersion not found. $hint"
}
$have = (& $Python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')").Trim()
if ($have -ne $needVersion) {
    throw "The bundle was built for Python $needVersion but '$Python' is Python $have. Install Python $needVersion (see vendor\python) or pass -Python <path>."
}

$venv = Join-Path $Root ".venv"
if ($Recreate -and (Test-Path $venv)) { Remove-Item -Recurse -Force $venv }
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    Write-Host "Creating .venv with Python $have"
    & $Python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
$py = Join-Path $venv "Scripts\python.exe"

Write-Host "Installing $target from vendor\wheels (offline)"
& $py -m pip install --no-index --find-links $wheelDir -r $lockFile --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { throw "Offline install failed" }

Write-Host "`nEnvironment check:"
Push-Location $Root
try { & $py -m detect check } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw "Environment check failed" }
Write-Host "`nReady. Run commands with:  .\detect <command>   (see docs\MANUAL.md)" -ForegroundColor Green
