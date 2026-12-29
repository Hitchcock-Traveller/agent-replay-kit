$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
& python scripts/reproduce.py @args
exit $LASTEXITCODE
