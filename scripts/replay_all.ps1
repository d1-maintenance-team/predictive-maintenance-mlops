<#
.SYNOPSIS
    Replay all 100 FD001 engines (test or train) through the real MQTT -> Node-RED -> Kafka -> Consumer -> FastAPI -> InfluxDB pipeline (B7).
#>
param(
    [ValidateSet("test", "train")]
    [string]$Dataset = "test",
    [double]$Rate = 60,
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"
$env:NO_PROXY = "localhost,127.0.0.1"
$env:no_proxy = "localhost,127.0.0.1"

Write-Host "[CycleLeft ReplayAll] Replaying all 100 $Dataset engines at rate=$Rate msg/s through MQTT TLS..."
$argsList = @(
    "-m", "simulator.replay_mqtt",
    "--dataset", $Dataset,
    "--engines", "all",
    "--rate", "$Rate"
)
if ($Limit -gt 0) {
    $argsList += @("--limit", "$Limit")
}
& .\.venv\Scripts\python.exe @argsList
