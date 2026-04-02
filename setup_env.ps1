# setup_env.ps1 — Create virtual environment and install dependencies
# Usage: .\setup_env.ps1

$ErrorActionPreference = "Stop"

$VENV_DIR = ".venv"
$REQUIREMENTS = "requirements.txt"

Write-Host "=== Drug ADR Prediction — Environment Setup ===" -ForegroundColor Cyan

# Step 1: Create virtual environment
if (Test-Path $VENV_DIR) {
    Write-Host "[SKIP] Virtual environment already exists at $VENV_DIR" -ForegroundColor Yellow
} else {
    Write-Host "[1/3] Creating virtual environment..." -ForegroundColor Green
    python -m venv $VENV_DIR
}

# Step 2: Activate and upgrade pip
Write-Host "[2/3] Activating environment and upgrading pip..." -ForegroundColor Green
& "$VENV_DIR\Scripts\Activate.ps1"
python -m pip install --upgrade pip setuptools wheel

# Step 3: Install requirements
Write-Host "[3/3] Installing dependencies from $REQUIREMENTS..." -ForegroundColor Green
pip install -r $REQUIREMENTS

# Create data directories
$dataDirs = @("data\raw", "data\processed", "data\cache")
foreach ($dir in $dataDirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "  Created $dir" -ForegroundColor DarkGray
    }
}

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Cyan
Write-Host "Activate the environment with: .\.venv\Scripts\Activate.ps1" -ForegroundColor White
