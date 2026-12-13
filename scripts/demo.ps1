# One-command CycleLeft demo (F10): checks env/certs, starts stack, runs normal + drift replays, prints URLs.
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:NO_PROXY = "localhost,127.0.0.1"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[demo] Created .env from .env.example — fill in credentials if blank."
}
if (-not (Test-Path "infrastructure/mosquitto/certs/ca.crt")) {
    Write-Host "[demo] Generating local TLS certificates for Mosquitto..."
    bash infrastructure/mosquitto/make_certs.sh
}

Write-Host "[demo] Starting 9-service CycleLeft stack..."
docker compose up -d --build --wait

Write-Host "[demo] Running 10-engine demo replay (includes critical engines 31, 34, 68, 81)..."
& "$PSScriptRoot\demo_replay.ps1"

Write-Host "[demo] Checking FastAPI alerts & maintenance plan..."
.\.venv\Scripts\python.exe -c "import requests; s=requests.Session(); s.trust_env=False; print('Health:', s.get('http://127.0.0.1:8000/health', timeout=10).json()); print('Alerts:', s.get('http://127.0.0.1:8000/alerts', timeout=10).json().get('count'))"

Write-Host "[demo] Running simulated drift replay (+2.5 sigma on 5 sensors)..."
.\.venv\Scripts\python.exe -m simulator.replay_mqtt --dataset test --engines 1 18 25 31 50 --rate 40 --drift --limit 350 --seed 42

Write-Host ""
Write-Host "=== CycleLeft Demo URLs ==="
Write-Host "  CycleLeft 3D Frontend : http://localhost:8000/"
Write-Host "  Grafana Fleet Health  : http://localhost:3000/d/fleet-health"
Write-Host "  MLflow Model Registry : http://localhost:5000/"
Write-Host "  Node-RED Edge Gateway : http://localhost:1881/"
