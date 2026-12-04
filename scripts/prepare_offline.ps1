<#
.SYNOPSIS
    MAINTAINERS ONLY: rebuild or update the offline bundle. Needs internet.

.DESCRIPTION
    The project folder already contains a complete bundle, so normal use never needs this script.
    Run it on a Windows PC with internet only to change versions, add packages or add platforms.

    1. Downloads a portable Python for Windows into vendor/python/ (no installation needed on target PCs).
    2. Resolves exact package versions for each target and writes lock files to requirements/lock/.
    3. Downloads every wheel into vendor/wheels/<target>/.
    4. Downloads YOLO26 pretrained weights into weights/ and plotting fonts into vendor/Ultralytics/.
    5. Recreates .venv on this PC from the bundle (proves the bundle installs offline).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1

.EXAMPLE
    # Older NVIDIA GPUs (GTX 10-series) or drivers older than 580, plus the CPU build:
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1 -WindowsBuilds cu126,cpu

.EXAMPLE
    # Only the small weights, only the Pi bundles:
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1 -Targets pi -Weights yolo26n,yolo26s
#>
[CmdletBinding()]
param(
    # Which bundles to build: "windows", "pi", "labeler" (X-AnyLabeling for Windows).
    [ValidateSet("windows", "pi", "labeler")]
    [string[]]$Targets = @("windows", "pi", "labeler"),

    # PyTorch builds for Windows. setup_windows.ps1 picks one per PC:
    # cu130 = NVIDIA GTX 16 / RTX 20-series and newer, driver >= 580; cu126 = also older GPUs (GTX 10-series);
    # cpu = PCs without an NVIDIA GPU (much smaller).
    [ValidateSet("cu130", "cu126", "cpu")]
    [string[]]$WindowsBuilds = @("cu130", "cpu"),

    # Python version bundled for Windows (portable, no installation needed).
    [ValidateSet("3.10", "3.11", "3.12", "3.13")]
    [string]$WindowsPython = "3.10",

    # Python versions on the Raspberry Pi: 3.13 = Raspberry Pi OS Trixie, 3.11 = Bookworm.
    [ValidateSet("3.11", "3.12", "3.13")]
    [string[]]$PiPython = @("3.13", "3.11"),

    # Python version for the labeling tool on Windows (X-AnyLabeling needs 3.11 or newer).
    [ValidateSet("3.11", "3.12", "3.13")]
    [string]$LabelerPython = "3.12",

    # Pretrained weights to bundle (n < s < m < l < x: bigger is more accurate and slower).
    [string[]]$Weights = @("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"),

    # Any Python on this PC, only used to run the download tools.
    [string]$Python = "python",

    # Skip recreating .venv on this PC after downloading.
    [switch]$NoVenv
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar on PowerShell 5

$TorchVersion = "2.14.1"
$TorchvisionVersion = "0.29.1"
$WeightsRelease = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
$FontsRelease = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
$Fonts = @("Arial.ttf", "Arial.Unicode.ttf")
# Latest Visual C++ x64 runtime. Its DLLs are copied next to each portable python.exe, where Windows finds them
# before System32: wheels built with a newer MSVC fail against an older system runtime (torch: WinError 1114, c10.dll).
$VcRedistUrl = "https://aka.ms/vc14/vc_redist.x64.exe"
$VcRuntimeDlls = @("concrt140.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll", "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll")

$Root = Split-Path -Parent $PSScriptRoot
$PrepDir = Join-Path $Root ".prep"
$LockDir = Join-Path $Root "requirements\lock"
$WheelRoot = Join-Path $Root "vendor\wheels"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

function Save-Url {
    param([string]$Url, [string]$OutFile)
    if (Test-Path $OutFile) { Write-Host "  exists  $(Split-Path -Leaf $OutFile)"; return }
    Write-Host "  download $Url"
    $tmp = "$OutFile.part"
    Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
    # Antivirus often holds a freshly downloaded file for a few seconds.
    for ($i = 1; ; $i++) {
        try { Move-Item -Force $tmp $OutFile; break }
        catch { if ($i -ge 30) { throw }; Start-Sleep -Seconds 2 }
    }
}

function Write-Step([string]$Text) { Write-Host "`n=== $Text ===" -ForegroundColor Cyan }

# ---------------------------------------------------------------------------------------------
Write-Step "Tooling"
$prepVenv = Join-Path $PrepDir "venv"
$prepPy = Join-Path $prepVenv "Scripts\python.exe"
if (-not (Test-Path $prepPy)) { Invoke-Checked $Python @("-m", "venv", $prepVenv) }
Invoke-Checked $prepPy @("-m", "pip", "install", "--quiet", "--upgrade", "pip", "uv")
$uv = Join-Path $prepVenv "Scripts\uv.exe"

New-Item -ItemType Directory -Force -Path $LockDir, $WheelRoot | Out-Null

$common = Get-Content (Join-Path $Root "requirements\common.in")
$export = Get-Content (Join-Path $Root "requirements\export.in")

function Build-Target {
    param(
        [string]$Name, [string]$PyVersion, [string]$UvPlatform, [string[]]$PipPlatforms,
        [string[]]$Requirements, [string]$ExtraIndex
    )
    Write-Step "Bundle $Name"
    $inFile = Join-Path $PrepDir "$Name.in"
    $lockFile = Join-Path $LockDir "$Name.txt"
    $wheelDir = Join-Path $WheelRoot $Name
    [IO.File]::WriteAllLines($inFile, [string[]]$Requirements)

    $compileArgs = @("pip", "compile", $inFile, "-o", $lockFile, "--python-version", $PyVersion,
        "--python-platform", $UvPlatform, "--only-binary", ":all:", "--no-header", "--quiet")
    if ($ExtraIndex) { $compileArgs += @("--extra-index-url", $ExtraIndex, "--index-strategy", "unsafe-best-match") }
    Invoke-Checked $uv $compileArgs
    Write-Host "Lock file: requirements\lock\$Name.txt"

    New-Item -ItemType Directory -Force -Path $wheelDir | Out-Null
    $dlArgs = @("-m", "pip", "download", "--no-deps", "--only-binary=:all:")
    foreach ($p in $PipPlatforms) { $dlArgs += @("--platform", $p) }
    $dlArgs += @("--python-version", $PyVersion, "--implementation", "cp", "-r", $lockFile, "-d", $wheelDir,
        "--progress-bar", "on")
    if ($ExtraIndex) { $dlArgs += @("--extra-index-url", $ExtraIndex) }
    Invoke-Checked $prepPy $dlArgs

    # Drop wheels left over from older lock files.
    $keep = @{}
    foreach ($line in Get-Content $lockFile) {
        if ($line -match '^([A-Za-z0-9_.\-]+)==([^\s;]+)') {
            $keep[(($Matches[1] -replace '[-_.]+', '_').ToLower() + '-' + $Matches[2].ToLower())] = $true
        }
    }
    foreach ($whl in Get-ChildItem $wheelDir -Filter *.whl) {
        $parts = $whl.Name.Split('-')
        $key = (($parts[0] -replace '[-_.]+', '_').ToLower() + '-' + $parts[1].Replace('%2B', '+').ToLower())
        if (-not $keep.ContainsKey($key)) { Write-Host "  remove stale $($whl.Name)"; Remove-Item $whl.FullName }
    }

    $size = (Get-ChildItem $wheelDir -File | Measure-Object Length -Sum).Sum / 1GB
    Write-Host ("Wheels: vendor\wheels\{0}  ({1:N2} GB)" -f $Name, $size)
}

function Install-PortablePython([string]$Version) {
    Write-Step "Portable Python $Version for Windows"
    $pyDir = Join-Path $Root "vendor\python"
    Invoke-Checked $uv @("python", "install", $Version, "--install-dir", $pyDir, "--no-bin", "--no-registry")
    Get-ChildItem $pyDir -Filter "*.exe" -File | Remove-Item -Force   # installers from older bundle layouts
    # uv's minor-version junction stores an absolute path that breaks when the folder is copied, and its
    # .gitignore would keep the portable Python out of the repository.
    Get-ChildItem $pyDir -Force | Where-Object { $_.LinkType -or $_.Name -in ".temp", ".lock", ".gitignore" } |
        ForEach-Object { if ($_.LinkType) { $_.Delete() } else { Remove-Item $_.FullName -Recurse -Force } }
    $portable = Get-ChildItem $pyDir -Directory -Filter "cpython-$Version.*-windows-x86_64-none" |
        Sort-Object Name -Descending | Select-Object -First 1
    if (-not $portable) { throw "Portable Python $Version not found in $pyDir" }
    Write-Host "Portable Python: vendor\python\$($portable.Name)"
    $runtime = Get-VcRuntime
    foreach ($dll in $VcRuntimeDlls) { Copy-Item (Join-Path $runtime $dll) $portable.FullName -Force }
    Write-Host "Visual C++ runtime $((Get-Item (Join-Path $runtime 'msvcp140.dll')).VersionInfo.FileVersion) added"
}

$script:VcRuntimeDir = $null
function Get-VcRuntime {
    # Returns a folder with the runtime DLLs, extracted from Microsoft's installer without installing it.
    if ($script:VcRuntimeDir) { return $script:VcRuntimeDir }
    Write-Step "Visual C++ runtime"
    $work = Join-Path $PrepDir "vcredist"
    if (Test-Path $work) { Remove-Item $work -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $work | Out-Null
    $exe = Join-Path $work "vc_redist.x64.exe"
    Save-Url $VcRedistUrl $exe
    $sig = Get-AuthenticodeSignature $exe
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notlike "CN=Microsoft Corporation,*") {
        throw "vc_redist.x64.exe is not validly signed by Microsoft ($($sig.Status))"
    }
    # The installer keeps its files in CAB archives appended to the exe (a WiX Burn bundle): cut them out.
    $carve = Join-Path $work "carve.py"
    Set-Content $carve -Encoding ASCII -Value @'
import struct, sys
from pathlib import Path
data = Path(sys.argv[1]).read_bytes()
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pos = n = 0
while (pos := data.find(b"MSCF\0\0\0\0", pos)) != -1:
    size = struct.unpack_from("<I", data, pos + 8)[0]
    if 0 < size <= len(data) - pos and data[pos + 24:pos + 26] == b"\x03\x01":
        (out / f"cab{n}.cab").write_bytes(data[pos:pos + size]); n += 1; pos += size
    else:
        pos += 4
'@
    Invoke-Checked $prepPy @($carve, $exe, (Join-Path $work "cabs"))
    $files = Join-Path $work "files"
    New-Item -ItemType Directory -Force -Path $files | Out-Null
    foreach ($cab in Get-ChildItem (Join-Path $work "cabs") -Filter *.cab) {
        & expand.exe "-F:*" $cab.FullName $files | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "expand.exe failed on $($cab.Name)" }
    }
    # The bundle manifest ("0") maps the anonymous payload names (a0, a1, ...) to the packaged files.
    [xml]$manifest = Get-Content (Join-Path $files "0") -Raw
    $msiDir = Join-Path $work "msi"
    New-Item -ItemType Directory -Force -Path $msiDir | Out-Null
    foreach ($leaf in "vc_runtimeMinimum_x64.msi", "cab1.cab") {
        $payload = $manifest.BurnManifest.Payload |
            Where-Object { $_.FilePath -like "*\vcRuntimeMinimum_amd64\$leaf" } | Select-Object -First 1
        if (-not $payload) { throw "vc_redist.x64.exe has no vcRuntimeMinimum_amd64\$leaf; its layout changed" }
        Copy-Item (Join-Path $files $payload.SourcePath) (Join-Path $msiDir $leaf)
    }
    # Administrative install: only unpacks the MSI into a folder, nothing is installed on this PC.
    $target = Join-Path $work "runtime"
    $p = Start-Process msiexec.exe -Wait -PassThru -ArgumentList @(
        "/a", "`"$(Join-Path $msiDir 'vc_runtimeMinimum_x64.msi')`"", "/qn", "TARGETDIR=`"$target`"")
    if ($p.ExitCode -ne 0) { throw "msiexec /a failed ($($p.ExitCode))" }
    $script:VcRuntimeDir = Join-Path $target "System64"
    foreach ($dll in $VcRuntimeDlls) {
        if (-not (Test-Path (Join-Path $script:VcRuntimeDir $dll))) { throw "$dll is missing from the Visual C++ runtime" }
    }
    return $script:VcRuntimeDir
}

if ($Targets -contains "windows") {
    Install-PortablePython $WindowsPython
    $tag = $WindowsPython.Replace(".", "")
    foreach ($build in $WindowsBuilds) {
        $torchIndex = "https://download.pytorch.org/whl/$build"
        $req = @($common) + @($export) + @("torch==$TorchVersion+$build", "torchvision==$TorchvisionVersion+$build")
        Build-Target -Name "win-$build-py$tag" -PyVersion $WindowsPython -UvPlatform "x86_64-pc-windows-msvc" `
            -PipPlatforms @("win_amd64") -Requirements $req -ExtraIndex $torchIndex
    }
}

if ($Targets -contains "pi") {
    # glibc 2.36 = Raspberry Pi OS Bookworm (Trixie is newer). pip needs every older manylinux tag listed explicitly.
    $piPlatforms = @(36..17 | ForEach-Object { "manylinux_2_$($_)_aarch64" }) + @("manylinux2014_aarch64")
    # PyPI's aarch64 torch is the CUDA build (~2.5 GB of NVIDIA libraries); the Pi needs the CPU build.
    $req = @($common) + @("torch==$TorchVersion+cpu", "torchvision==$TorchvisionVersion+cpu")
    foreach ($v in $PiPython) {
        # Python 3.11 = Raspberry Pi OS Bookworm, whose system Picamera2 needs numpy 1.x
        $piReq = if ($v -eq "3.11") { $req + @(Get-Content (Join-Path $Root "requirements\pi-bookworm.in")) } else { $req }
        Build-Target -Name "pi-aarch64-py$($v.Replace('.', ''))" -PyVersion $v -UvPlatform "aarch64-manylinux_2_36" `
            -PipPlatforms $piPlatforms -Requirements $piReq -ExtraIndex "https://download.pytorch.org/whl/cpu"
    }
}

if ($Targets -contains "labeler") {
    Install-PortablePython $LabelerPython
    $req = Get-Content (Join-Path $Root "requirements\label.in")
    Build-Target -Name "win-label-py$($LabelerPython.Replace('.', ''))" -PyVersion $LabelerPython `
        -UvPlatform "x86_64-pc-windows-msvc" -PipPlatforms @("win_amd64") -Requirements $req
}

foreach ($old in "windows-target.txt", "pi-target.txt") { Remove-Item (Join-Path $WheelRoot $old) -ErrorAction SilentlyContinue }

# ---------------------------------------------------------------------------------------------
Write-Step "Pretrained weights"
$weightsDir = Join-Path $Root "weights"
New-Item -ItemType Directory -Force -Path $weightsDir | Out-Null
foreach ($w in $Weights) {
    $file = if ($w.EndsWith(".pt")) { $w } else { "$w.pt" }
    Save-Url "$WeightsRelease/$file" (Join-Path $weightsDir $file)
}

Write-Step "Fonts used when drawing labels"
$fontDir = Join-Path $Root "vendor\Ultralytics"   # Ultralytics config dir = $YOLO_CONFIG_DIR\Ultralytics
New-Item -ItemType Directory -Force -Path $fontDir | Out-Null
foreach ($f in $Fonts) { Save-Url "$FontsRelease/$f" (Join-Path $fontDir $f) }

# ---------------------------------------------------------------------------------------------
if (($Targets -contains "windows") -and -not $NoVenv) {
    Write-Step "Recreate .venv on this PC from the bundle (offline install test)"
    & (Join-Path $PSScriptRoot "setup_windows.ps1") -Recreate
    if ($LASTEXITCODE -ne 0) { throw "setup_windows.ps1 failed" }
}

$total = (Get-ChildItem (Join-Path $Root "vendor"), $weightsDir -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Step ("Done. Offline bundle size: {0:N2} GB" -f $total)
Write-Host "The folder '$Root' is complete. Copy it to any offline machine and run:"
Write-Host "  Windows:      powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1"
Write-Host "  Raspberry Pi: bash scripts/setup_pi.sh"
