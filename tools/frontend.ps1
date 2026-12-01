# 使用兼容的 Node 运行前端命令，不修改系统安装与全局 PATH。
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$NpmArgs = @('run', 'build'))
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$npm = (Get-Command npm.cmd -ErrorAction Stop).Source
$npmCli = Join-Path (Split-Path -Parent $npm) 'node_modules/npm/bin/npm-cli.js'
$candidates = @(
    $env:APAP_NODE,
    (Get-Command node.exe -ErrorAction SilentlyContinue).Source
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique
$node = $null
foreach ($candidate in $candidates) {
    $version = [version]((& $candidate --version).TrimStart('v'))
    if (($version.Major -eq 22 -and $version -ge [version]'22.13.0') -or $version.Major -ge 24) { $node = $candidate; break }
}
if (-not $node) { throw '请安装 Node 22.13+ 或 Node 24 LTS，然后重试。' }
$oldPath = $env:Path
Push-Location (Join-Path $project 'frontend')
try {
    $env:Path = (Split-Path -Parent $node) + ';' + $env:Path
    & $node $npmCli @NpmArgs
    exit $LASTEXITCODE
} finally { $env:Path = $oldPath; Pop-Location }
