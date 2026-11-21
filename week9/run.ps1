param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TaskArguments)
$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $env:USERPROFILE 'anaconda3\envs\mmip_week9\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'mmip_week9 python.exe not found. Create it first (see README), or: conda activate mmip_week9; python main.py ...'
}
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
# Python warnings go to stderr; with 'Stop' PowerShell 5.1 would abort on them when output is redirected.
$ErrorActionPreference = 'Continue'
& $pythonPath (Join-Path $PSScriptRoot 'main.py') @TaskArguments
exit $LASTEXITCODE
