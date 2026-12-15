$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& '.\.venv-2d\Scripts\python.exe' -u scripts/automatic_2d.py --output output/automatic_2d
if ($LASTEXITCODE -ne 0) { throw '2D batch inference failed. See error above.' }
