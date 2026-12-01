[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$DataRoot,
    [Parameter(Mandatory = $true)][string]$OcrModelDir,
    [ValidateRange(1024, 65535)][int]$Port = 23996,
    [switch]$Real,
    [switch]$ElevatedAttempt
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$Launcher = Join-Path $ProjectRoot 'app_desktop.py'
foreach ($PathToCheck in @($Python, $Launcher, $DataRoot, $OcrModelDir)) {
    if (-not (Test-Path -LiteralPath $PathToCheck)) {
        throw "Required local path does not exist: $PathToCheck"
    }
    if ($PathToCheck.IndexOfAny([char[]]@('"', "`r", "`n")) -ge 0) {
        throw 'Paths containing quotes or line breaks are not supported.'
    }
}
$DataRoot = (Resolve-Path -LiteralPath $DataRoot).Path
$OcrModelDir = (Resolve-Path -LiteralPath $OcrModelDir).Path
$IsAdministrator = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)

# 标准 UAC 提权；取消或失败即退出，不修改系统策略或绕过安全桌面。
if (-not $IsAdministrator) {
    if ($ElevatedAttempt) { throw 'Administrator approval was not granted.' }
    $PowerShell = Join-Path $PSHOME 'powershell.exe'
    $Arguments = @('-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        ('"' + $PSCommandPath + '"'), '-DataRoot', ('"' + $DataRoot.TrimEnd('\') + '"'),
        '-OcrModelDir', ('"' + $OcrModelDir.TrimEnd('\') + '"'), '-Port', [string]$Port,
        '-ElevatedAttempt')
    if ($Real) { $Arguments += '-Real' }
    $Child = Start-Process -FilePath $PowerShell -Verb RunAs -ArgumentList $Arguments -PassThru -Wait
    exit $Child.ExitCode
}

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use. Stop the existing UI explicitly or choose another port."
}

# 自检只读；本脚本不启动巡航。真实任务必须在受令牌保护的界面显式开始。
& $Python -B $Launcher --data-root $DataRoot --ocr-model-dir $OcrModelDir --preflight
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$AppArguments = @('-B', $Launcher, '--data-root', $DataRoot, '--ocr-model-dir', $OcrModelDir,
    '--serve-only', '--port', [string]$Port)
if ($Real) { $AppArguments += '--real' }
Write-Output 'Starting a fresh UI session. Use its printed URL; no existing token file is read.'
Write-Output 'The server does not start patrol automatically. Keep this console open; Ctrl+C stops this server.'
& $Python @AppArguments
exit $LASTEXITCODE
