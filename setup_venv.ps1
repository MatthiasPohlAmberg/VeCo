# -----------------------------------------
# PowerShell setup script for Python 3.11 + venv
# -----------------------------------------

param(
    [switch]$UseGPU
)

$ErrorActionPreference = "Stop"

Write-Host "Checking for Python 3.11 availability..."

# 1) Try direct python.exe for version 3.11
$pythonPath = Get-Command python -ErrorAction SilentlyContinue

if (-not $pythonPath) {
    Write-Host "Python not found in PATH. Trying default installation path..."
    $defaultPython = "C:\Users\$env:USERNAME\AppData\Local\Programs\Python\Python311\python.exe"

    if (Test-Path $defaultPython) {
        $pythonPath = $defaultPython
        Write-Host "Found Python 3.11 at: $pythonPath"
    } else {
        Write-Host "Python 3.11 not found. Please install it or add python.exe to PATH."
        exit 1
    }
} else {
    $pythonPath = $pythonPath.Source
}

# 2) Validate version
$ver = & $pythonPath -c "import sys; print(sys.version)"

if ($LASTEXITCODE -ne 0 -or $ver -notmatch '^3\.11') {
    Write-Host "Installed Python is not 3.11. Found: $ver"
    exit 1
}

Write-Host "Using Python 3.11: $ver"

# 3) Create venv
Write-Host "`nCreating virtual environment (.venv)..."
& $pythonPath -m venv .venv

# 4) Activate venv
Write-Host "`nActivating virtual environment..."
$activate = ".\.venv\Scripts\Activate.ps1"

if (Test-Path $activate) {
    . $activate
} else {
    Write-Host "Activate.ps1 not found."
    exit 1
}

$venvPy = Resolve-Path ".\.venv\Scripts\python.exe"
Write-Host "VENV Python: $venvPy"

# 5) Upgrade pip
Write-Host "`nUpgrading pip..."
& $venvPy -m pip install --upgrade pip

# 6) GPU check
$gpuDetected = $UseGPU -or (Get-Command nvidia-smi -ErrorAction SilentlyContinue)

if ($gpuDetected) {
    Write-Host "`nGPU detected or forced - installing CUDA-enabled PyTorch (CUDA 12.6)..."
} else {
    Write-Host "`nNo GPU detected (or not forced) - installing CPU packages."
}

# 7) Requirements
$req = "requirements.txt"

if (Test-Path $req) {
    $torchIndex = "https://download.pytorch.org/whl/cu126"
    $pipArgs = @()

    if ($gpuDetected) {
        try {
            Write-Host "Installing PyTorch (CUDA 12.6 wheels from $torchIndex)..."
            & $venvPy -m pip install torch torchvision torchaudio --index-url $torchIndex
            Write-Host "PyTorch GPU stack (cu126) installed."
        } catch {
            Write-Host "GPU install failed - falling back to CPU wheels from PyPI."
            $gpuDetected = $false
        }
    }

    if ($gpuDetected) {
        Write-Host "Installing requirements with CUDA 12.6 extra index..."
        $pipArgs = @("--extra-index-url", $torchIndex)
    } else {
        Write-Host "Installing requirements (CPU)..."
    }

    & $venvPy -m pip install @pipArgs -r $req
}

# 8) Confirm
Write-Host "`nEnvironment ready!"
& $venvPy -c "import sys; print('Using:', sys.executable)"
