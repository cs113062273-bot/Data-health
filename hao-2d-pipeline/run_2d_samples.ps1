$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& '.\.venv-2d\Scripts\python.exe' -u scripts/automatic_2d.py --samples 01-1 01-1a 02-1 05-1 99-1 201-1 202-1 --output output/automatic_2d_samples
if ($LASTEXITCODE -ne 0) { throw '2D sample inference failed. See error above.' }
