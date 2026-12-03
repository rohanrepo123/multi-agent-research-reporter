param([switch]$RetrievalOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
$env:HF_HOME = Join-Path $PSScriptRoot '.model-cache'
$env:TEMP = Join-Path $PSScriptRoot '.install-temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
if (-not (Test-Path '.venv\Scripts\python.exe')) { throw 'Run .\Setup-Evaluation.ps1 first.' }
$benchmarkArgs = @('-m', 'evaluation.provider_benchmark')
if ($RetrievalOnly) { $benchmarkArgs += '--retrieval-only' }
& '.\.venv\Scripts\python.exe' @benchmarkArgs
exit $LASTEXITCODE
