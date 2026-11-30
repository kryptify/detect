<#
.SYNOPSIS
    Download everything the project needs to run offline. Run once on a Windows PC WITH internet.

.DESCRIPTION
    1. Resolves exact package versions for each target and writes lock files to requirements/lock/.
    2. Downloads every wheel into vendor/wheels/<target>/.
    3. Downloads YOLO26 pretrained weights into weights/ and plotting fonts into vendor/Ultralytics/.
    4. Downloads the matching Python installer into vendor/python/ (for offline Windows PCs).
    5. Creates .venv on this PC from the downloaded wheels (proves the bundle installs offline).

    Afterwards copy the whole project folder to the offline machine(s).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1

.EXAMPLE
    # Older NVIDIA GPU (GTX 10-series) or driver older than 580:
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1 -Cuda cu126

.EXAMPLE
    # Raspberry Pi OS Bookworm (Python 3.11) instead of Trixie (Python 3.13), only small weights:
    powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1 -PiPython 3.11 -Weights yolo26n,yolo26s
#>
[CmdletBinding()]
param(
    # Which bundles to build: "windows", "pi", or both.
    [ValidateSet("windows", "pi")]
    [string[]]$Targets = @("windows", "pi"),

    # PyTorch build for Windows: cu130 (GTX 16 / RTX 20-series and newer, driver >= 580),
    # cu126 (also older GPUs such as GTX 10-series, older drivers), or cpu (no NVIDIA GPU).
    [ValidateSet("cu130", "cu126", "cpu")]
    [string]$Cuda = "cu130",

    # Python version on the Raspberry Pi: 3.13 = Raspberry Pi OS Trixie, 3.11 = Bookworm.
    [ValidateSet("3.11", "3.12", "3.13")]
    [string]$PiPython = "3.13",

    # Pretrained weights to bundle (n < s < m < l < x: bigger is more accurate and slower).
    [string[]]$Weights = @("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"),

    # Python used for the Windows bundle. The offline Windows PC must have the same major.minor version.
    [string]$Python = "python",

    # Skip creating .venv on this PC after downloading.
    [switch]$NoVenv
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar on PowerShell 5

$TorchVersion = "2.14.1"
$TorchvisionVersion = "0.29.1"
$WeightsRelease = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
$FontsRelease = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
$Fonts = @("Arial.ttf", "Arial.Unicode.ttf")
$PythonInstallers = @{ "3.10" = "3.10.11"; "3.11" = "3.11.9"; "3.12" = "3.12.10" }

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
    # Antivirus often holds a freshly downloaded .exe for a few seconds.
    for ($i = 1; ; $i++) {
        try { Move-Item -Force $tmp $OutFile; break }
        catch { if ($i -ge 30) { throw }; Start-Sleep -Seconds 2 }
    }
}

function Write-Step([string]$Text) { Write-Host "`n=== $Text ===" -ForegroundColor Cyan }

# ---------------------------------------------------------------------------------------------
Write-Step "Tooling"
$hostVersion = (& $Python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')").Trim()
if ($LASTEXITCODE -ne 0) { throw "Python not found: $Python" }
$hostTag = $hostVersion.Replace(".", "")
Write-Host "Windows bundle Python: $hostVersion ($Python)"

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

    $size = (Get-ChildItem $wheelDir -File | Measure-Object Length -Sum).Sum / 1GB
    Write-Host ("Wheels: vendor\wheels\{0}  ({1:N2} GB)" -f $Name, $size)
}

if ($Targets -contains "windows") {
    $winName = "win-$Cuda-py$hostTag"
    $torchIndex = "https://download.pytorch.org/whl/$Cuda"
    $req = @($common) + @($export) + @("torch==$TorchVersion+$Cuda", "torchvision==$TorchvisionVersion+$Cuda")
    Build-Target -Name $winName -PyVersion $hostVersion -UvPlatform "x86_64-pc-windows-msvc" `
        -PipPlatforms @("win_amd64") -Requirements $req -ExtraIndex $torchIndex
    [IO.File]::WriteAllText((Join-Path $WheelRoot "windows-target.txt"), $winName)

    Write-Step "Python installer for offline Windows PCs"
    $pyDir = Join-Path $Root "vendor\python"
    New-Item -ItemType Directory -Force -Path $pyDir | Out-Null
    if ($PythonInstallers.ContainsKey($hostVersion)) {
        $v = $PythonInstallers[$hostVersion]
        Save-Url "https://www.python.org/ftp/python/$v/python-$v-amd64.exe" (Join-Path $pyDir "python-$v-amd64.exe")
    } else {
        Write-Warning "No installer mapping for Python $hostVersion; put a matching installer in vendor\python manually."
    }
}

if ($Targets -contains "pi") {
    $piTag = $PiPython.Replace(".", "")
    $piName = "pi-aarch64-py$piTag"
    # glibc 2.36 = Raspberry Pi OS Bookworm (Trixie is newer). pip needs every older manylinux tag listed explicitly.
    $piPlatforms = @(36..17 | ForEach-Object { "manylinux_2_$($_)_aarch64" }) + @("manylinux2014_aarch64")
    # PyPI's aarch64 torch is the CUDA build (~2.5 GB of NVIDIA libraries); the Pi needs the CPU build.
    $req = @($common) + @("torch==$TorchVersion+cpu", "torchvision==$TorchvisionVersion+cpu")
    Build-Target -Name $piName -PyVersion $PiPython -UvPlatform "aarch64-manylinux_2_36" `
        -PipPlatforms $piPlatforms -Requirements $req -ExtraIndex "https://download.pytorch.org/whl/cpu"
    [IO.File]::WriteAllText((Join-Path $WheelRoot "pi-target.txt"), $piName)
}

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
    Write-Step "Create .venv on this PC from the bundle (offline install test)"
    & (Join-Path $PSScriptRoot "setup_windows.ps1") -Python $Python
    if ($LASTEXITCODE -ne 0) { throw "setup_windows.ps1 failed" }
}

$total = (Get-ChildItem (Join-Path $Root "vendor"), $weightsDir -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Step ("Done. Offline bundle size: {0:N2} GB" -f $total)
Write-Host "Copy the whole folder '$Root' to the offline machine, then run:"
Write-Host "  Windows:      powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1"
Write-Host "  Raspberry Pi: bash scripts/setup_pi.sh"
