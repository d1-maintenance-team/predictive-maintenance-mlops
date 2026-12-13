<#
.SYNOPSIS
    Replay 10 representative FD001 test engines (including 4 critical engines) with moderate fault injection (B6).
#>
param(
    [double]$Rate = 10,
    [int]$Seed = 42,
    [string]$Dataset = "test"
)

$ErrorActionPreference = "Stop"
$env:NO_PROXY = "localhost,127.0.0.1"
$env:no_proxy = "localhost,127.0.0.1"

# Selected from data/RUL_FD001.txt:
# Critical (<20): 31 (RUL=8), 34 (RUL=7), 68 (RUL=8), 81 (RUL=8)
# Warning (20-50): 18 (RUL=28), 32 (RUL=48), 58 (RUL=37)
# Healthy (>50): 1 (RUL=112), 25 (RUL=145), 50 (RUL=79)
$Engines = "1,18,25,31,32,34,50,58,68,81"

Write-Host "[CycleLeft Demo] Replaying 10 $Dataset engines ($Engines) at rate=$Rate msg/s with moderate fault injection..."
& .\.venv\Scripts\python.exe -m simulator.replay_mqtt `
    --dataset $Dataset `
    --engines $Engines `
    --rate $Rate `
    --seed $Seed `
    --shuffle-window 3 `
    --delay-prob 0.05 `
    --delay-cycles 4 `
    --duplicate-prob 0.05 `
    --outlier-prob 0.02
