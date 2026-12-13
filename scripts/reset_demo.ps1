# Clear only InfluxDB demo data via delete API (F10). Never runs `docker compose down -v`.
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:NO_PROXY = "localhost,127.0.0.1"

@'
from pathlib import Path
from influxdb_client import InfluxDBClient

env = dict(line.split("=", 1) for line in Path(".env").read_text(encoding="utf-8").splitlines() if "=" in line and not line.startswith("#"))
with InfluxDBClient(url="http://127.0.0.1:8086", token=env["INFLUX_TOKEN"], org=env["INFLUX_ORG"]) as c:
    dapi = c.delete_api()
    for pred in ('_measurement="engine_health"', '_measurement="drift"'):
        dapi.delete("1970-01-01T00:00:00Z", "2100-01-01T00:00:00Z", predicate=pred, bucket=env["INFLUX_BUCKET"], org=env["INFLUX_ORG"])
print("[reset_demo] Cleared engine_health and drift points via InfluxDB delete API.")
'@ | .\.venv\Scripts\python.exe -
