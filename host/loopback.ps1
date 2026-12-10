# Кабельный loopback одной командой.
#
#   .\host\loopback.ps1                        # 26 -> 27, 10 секунд
#   .\host\loopback.ps1 -Out 29 -In 27 -Seconds 20
#   .\host\loopback.ps1 -SimulateMs 100         # self-test без кабеля
#
# Устройства смотреть так:  python -m host.app list --all
param(
    [string]$Out = "26",
    [string]$In = "27",
    [double]$Seconds = 10,
    [double]$SimulateMs = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$py = $env:MRT3_PY
if (-not $py) {
    $py = Join-Path (Split-Path -Parent $root) "mrt3-probe-cu130\.venv\Scripts\python.exe"
}
if (-not (Test-Path $py)) {
    Write-Host "python not found: $py" -ForegroundColor Red
    Write-Host "set MRT3_PY to the venv python, e.g. `$env:MRT3_PY='C:\...\mrt3-probe-cu130\.venv\Scripts\python.exe'"
    exit 1
}

$env:PYTHONPATH = $root
$cmd = @("-m", "host.app", "latency", "--out", "$Out", "--in", "$In",
         "--seconds", "$Seconds")
if ($SimulateMs -gt 0) { $cmd += @("--simulate-ms", "$SimulateMs") }

Push-Location $root
try {
    & $py @cmd
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}

if ($code -eq 0) {
    Write-Host ""
    Write-Host "JSON: results\results_host_loopback.json" -ForegroundColor Green
}
exit $code
