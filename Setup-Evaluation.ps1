param([switch]$Full, [switch]$Quality)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.pip-cache'
$env:TEMP = Join-Path $PSScriptRoot '.install-temp'
$env:TMP = $env:TEMP
$env:HF_HOME = Join-Path $PSScriptRoot '.model-cache'
$env:DEEPEVAL_TELEMETRY_OPT_OUT = 'YES'
New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR,$env:TEMP,$env:HF_HOME | Out-Null
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    py -3.13 -m venv (Join-Path $PSScriptRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python 3.13 environment on D:.' }
}
$requirements = if ($Full) { 'requirements-evaluation.txt' } elseif ($Quality) { 'requirements-quality.txt' } else { 'requirements-dashboard.txt' }
if ($Full) {
    Write-Host 'Installing CUDA-enabled PyTorch for Windows (CUDA 13.0 wheels)...'
    & $python -m pip install --only-binary=:all: --retries 5 --timeout 60 torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed. Check network access and rerun .\Setup-Evaluation.ps1 -Full.' }
}
& $python -m pip install --only-binary=:all: --retries 5 --timeout 60 -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Installation interrupted. Rerun this command to reuse installed packages and the D: download cache.' }
$checkArgs = @('check_environment.py')
if ($Full) { $checkArgs += '--full' } elseif ($Quality) { $checkArgs += '--quality' }
& $python @checkArgs
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed. See the module and repair command above.' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflicts detected; see pip check output above.' }
Write-Host 'Selected features are ready. Launch .\Start-Evaluation.ps1.'
