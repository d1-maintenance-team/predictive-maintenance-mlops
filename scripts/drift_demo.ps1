<#
.SYNOPSIS
    One-command live drift demo (§15.3): injects a drift scenario into the live monitoring window,
    runs the Evidently drift check + retraining gate, or resets back to the clean stable baseline.
.EXAMPLE
    .\scripts\drift_demo.ps1 -Mode offset
    .\scripts\drift_demo.ps1 -Mode gradual
    .\scripts\drift_demo.ps1 -Mode noise
    .\scripts\drift_demo.ps1 -Mode stuck
    .\scripts\drift_demo.ps1 -Reset
#>
param(
    [ValidateSet("offset", "gradual", "noise", "stuck")]
    [string]$Mode = "offset",
    [switch]$Reset
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:NO_PROXY = "localhost,127.0.0.1"

$LiveCsv = Join-Path $RepoRoot "data\live_window.csv"
$BackupCsv = Join-Path $RepoRoot "data\live_window.clean_backup.csv"

if ($Reset) {
    if (Test-Path $BackupCsv) {
        Copy-Item $BackupCsv $LiveCsv -Force
        Write-Host "[ARGUS-X DriftDemo] Restored clean live window from $BackupCsv" -ForegroundColor Green
    } else {
        Write-Host "[ARGUS-X DriftDemo] No backup found; keeping current live_window.csv" -ForegroundColor Yellow
    }
    docker exec d1-pm-drift-monitor python -m monitoring.drift_loop --once --dry-run
    exit $LASTEXITCODE
}

if (!(Test-Path $BackupCsv) -and (Test-Path $LiveCsv)) {
    Copy-Item $LiveCsv $BackupCsv -Force
    Write-Host "[ARGUS-X DriftDemo] Backed up clean live window -> $BackupCsv" -ForegroundColor Cyan
}

Write-Host "[ARGUS-X DriftDemo] Injecting drift scenario '$Mode' into live_window.csv..." -ForegroundColor Cyan
@'
import sys
import numpy as np
import pandas as pd
from pathlib import Path

mode = sys.argv[1]
src = Path("data/live_window.clean_backup.csv")
dst = Path("data/live_window.csv")
df = pd.read_csv(src)
rng = np.random.default_rng(42)
target_sensors = ["s4", "s7", "s11", "s12", "s15", "s20"]

if mode == "offset":
    for s in target_sensors:
        df[s] = df[s] + 2.5 * df[s].std()
elif mode == "gradual":
    ramp = np.linspace(0.0, 3.5, len(df))
    for s in target_sensors:
        df[s] = df[s] + ramp * df[s].std()
elif mode == "noise":
    for s in target_sensors:
        df[s] = df[s] + rng.normal(0.0, 2.8 * df[s].std(), size=len(df))
elif mode == "stuck":
    for s in target_sensors:
        df[s] = float(df[s].quantile(0.99)) + 2.0 * df[s].std()

df.to_csv(dst, index=False)
print(f"[ARGUS-X DriftDemo] Wrote {len(df)} drifted rows (mode={mode}) -> {dst}")
'@ | .\.venv\Scripts\python.exe - $Mode

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[ARGUS-X DriftDemo] Running Evidently drift check + retraining gate..." -ForegroundColor Cyan
docker exec d1-pm-drift-monitor python -m monitoring.drift_loop --once --dry-run
exit $LASTEXITCODE
