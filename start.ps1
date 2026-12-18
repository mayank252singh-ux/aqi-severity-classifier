param(
    [int]$Port = 8501,
    [switch]$Network,
    [switch]$RetrainDemo
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "=== CPCB AQI Severity Classifier ===" -ForegroundColor Cyan

if (-not (Test-Path ".\venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
    & ".\venv\Scripts\python.exe" -m pip install --upgrade pip
    & ".\venv\Scripts\pip.exe" install -r requirements.txt
}

$python = ".\venv\Scripts\python.exe"
$streamlit = ".\venv\Scripts\streamlit.exe"

if (-not (Test-Path ".\artifacts\aqi_model.joblib") -or $RetrainDemo) {
    if (Test-Path ".\data\aqi_raw.csv" -and -not $RetrainDemo) {
        Write-Host "Training model on data\aqi_raw.csv..." -ForegroundColor Yellow
        & $python train.py --csv data\aqi_raw.csv
    } else {
        Write-Host "Training model on synthetic demo data..." -ForegroundColor Yellow
        & $python train.py --demo-data
    }
}

$hostAddr = if ($Network) { "0.0.0.0" } else { "localhost" }
Write-Host ""
Write-Host "Starting Streamlit server on http://$hostAddr`:$Port ..." -ForegroundColor Green
if ($Network) {
    $localIp = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike "127.*" -and $_.PrefixOrigin -ne "WellKnown" } | Select-Object -First 1 -ExpandProperty IPAddress)
    if ($localIp) {
        Write-Host "LAN access URL: http://$localIp`:$Port" -ForegroundColor Green
    }
}
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host ""

& $streamlit run app.py --server.address $hostAddr --server.port $Port
