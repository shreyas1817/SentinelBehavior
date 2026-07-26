Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

Write-Host "Running training pipeline..."
python run.py

Write-Host "Starting Streamlit dashboard..."
streamlit run dashboard/app.py
