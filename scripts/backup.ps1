# Local backup of MLflow store & InfluxDB bucket metadata into backups/ (gitignored) (F10).
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$dest = Join-Path $RepoRoot "backups\$stamp"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

docker cp d1-pm-mlflow:/mlflow "$dest\mlflow"
docker exec d1-pm-influxdb influx backup /tmp/influx_backup
docker cp d1-pm-influxdb:/tmp/influx_backup "$dest\influxdb"
docker exec d1-pm-influxdb rm -rf /tmp/influx_backup
Write-Host "[backup] Saved MLflow + InfluxDB backup to $dest"
