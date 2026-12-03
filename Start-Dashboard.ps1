$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
if (-not (Test-Path '.venv\Scripts\python.exe')) { throw 'Run .\Setup-Evaluation.ps1 first.' }
& '.\.venv\Scripts\python.exe' dashboard.py
exit $LASTEXITCODE
