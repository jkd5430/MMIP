param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TaskArguments)
$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $env:USERPROFILE 'anaconda3\envs\mmip_w7\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'mmip_w7 python.exe not found. Run setup_env.ps1 first (or conda activate mmip_w7; python main.py).'
}
$env:PYTHONIOENCODING = 'utf-8'
& $pythonPath (Join-Path $PSScriptRoot 'main.py') @TaskArguments
exit $LASTEXITCODE
