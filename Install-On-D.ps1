param([string]$Destination = 'D:\Multi-Agent-Research-Report-Generator')
$ErrorActionPreference = 'Stop'

# Run this locally from the extracted project folder. No administrator rights
# are requested; the current user must have write access to the chosen drive.
$sourcePath = [System.IO.Path]::GetFullPath($PSScriptRoot)
$targetPath = [System.IO.Path]::GetFullPath($Destination)
if ($sourcePath.TrimEnd('\') -eq $targetPath.TrimEnd('\')) {
    throw 'Source and destination must differ.'
}
if (Test-Path -LiteralPath $targetPath) {
    if (Get-ChildItem -LiteralPath $targetPath -Force | Select-Object -First 1) {
        throw "Destination is not empty; choose a new folder to protect existing files: $targetPath"
    }
} else {
    New-Item -ItemType Directory -Path $targetPath | Out-Null
}
Get-ChildItem -LiteralPath $sourcePath -Force | Where-Object {
    $_.Name -notin @('.venv', '__pycache__', '.pytest_cache', '.ruff_cache', '.env')
} | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $targetPath -Recurse
}
Write-Host "Project copied to $targetPath"
Write-Host 'Next: create a Python 3.11-3.13 virtual environment, install requirements-dev.txt, and run pytest plus evaluation.run.'
