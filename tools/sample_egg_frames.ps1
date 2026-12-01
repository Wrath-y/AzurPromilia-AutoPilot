# 奇波蛋单批采样启动器；默认 Mock，仅 -Real 只读查询并捕获游戏窗口。
[CmdletBinding()]
param(
    [switch]$Real,
    [ValidateSet('wgc', 'gdi')][string]$Backend = 'wgc',
    [ValidateSet('existing', 'shadow', 'eggtrial')][string]$Recognize,
    [string]$DataRoot,
    [string]$MapId,
    [string]$ModelRef,
    [string]$ResultRoot,
    [string]$ReplaySource,
    [switch]$View,
    [ValidateSet('north_up', 'camera_up')][string]$MinimapMode,
    [ValidateSet('stationary_turn', 'icon_dense_turn', 'moving_turn')][string]$SampleScenario
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

try {
    $sampleProject = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
    $samplePython = Join-Path $sampleProject '.venv\Scripts\python.exe'
    $sampleScript = Join-Path $sampleProject 'tools\sample_egg_frames.py'
    if (-not (Test-Path -LiteralPath $samplePython -PathType Leaf)) {
        throw "找不到项目 Python：$samplePython。请先准备项目虚拟环境。"
    }
    if (-not (Test-Path -LiteralPath $sampleScript -PathType Leaf)) {
        throw "找不到采样脚本：$sampleScript"
    }

    $sampleStamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $sampleSuffix = [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $sampleOutput = Join-Path $sampleProject "out\egg-frame-samples\$sampleStamp-$sampleSuffix"
    $sampleArguments = @('-I', '-B', $sampleScript, '--seconds', '6', '--fps', '4', '--backend', $Backend)
    if ($ReplaySource) {
        if ($Real -or -not $Recognize) { throw '-ReplaySource 需要 -Recognize，不能与 -Real 同用。' }
        $sampleArguments += @('--offline', [IO.Path]::GetFullPath($ReplaySource), '--replay-only')
    } else {
        $sampleArguments += @('--output', $sampleOutput)
    }
    if ($MinimapMode) { $sampleArguments += @('--minimap-mode', $MinimapMode) }
    if ($MapId) { $sampleArguments += @('--map-id', $MapId) }
    if ($SampleScenario) { $sampleArguments += @('--sample-scenario', $SampleScenario) }
    if ($Recognize) {
        if ($MinimapMode -eq 'camera_up') {
            throw '旧 -Recognize 链仅支持 north_up/unknown；camera_up 请使用独立实验回放工具。'
        }
        if (-not $DataRoot -or -not $MapId) { throw '-Recognize 必须显式指定 -DataRoot 和 -MapId。' }
        if ($Recognize -ne 'existing' -and -not $ModelRef) { throw 'shadow/eggtrial 必须指定 -ModelRef。' }
        if ($Recognize -eq 'existing' -and $ModelRef) { throw 'existing 不接受 -ModelRef。' }
        $sampleResultRoot = if ($ResultRoot) { [IO.Path]::GetFullPath($ResultRoot) } else {
            Join-Path $sampleProject "out\egg-discoveries\$sampleStamp-$sampleSuffix"
        }
        $sampleArguments += @('--recognize', $Recognize, '--data-root', [IO.Path]::GetFullPath($DataRoot),
                              '--result-root', $sampleResultRoot)
        if ($ModelRef) { $sampleArguments += @('--model-ref', $ModelRef) }
        Write-Host "采集关闭后执行 $Recognize 非实时回放；单核、低优先级、数值线程1。"
        Write-Host "独占结果根：$sampleResultRoot；6秒仅限采集窗口，推理和落盘另计。"
    } elseif ($DataRoot -or $ModelRef -or $ResultRoot -or $View) {
        throw '识别/查看参数必须与 -Recognize 同用。'
    }

    if ($Real) {
        # 仅显式真实模式枚举窗口；不激活、置顶、还原窗口或发送输入。
        $sampleProcesses = @(Get-Process -ErrorAction Stop | Where-Object { $_.ProcessName -eq 'AzurPromilia' })
        if ($sampleProcesses.Count -eq 0) {
            throw '没有找到 AzurPromilia 进程。请用户手动打开游戏并保持窗口可见后重试。'
        }
        if (-not ('SpecialKiboEggFrameSampler.WindowQuery' -as [type])) {
            Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

namespace SpecialKiboEggFrameSampler {
    public sealed class WindowInfo {
        public long Hwnd;
        public int ProcessId;
        public string Title;
        public string ClassName;
        public bool Minimized;
    }

    public static class WindowQuery {
        private delegate bool WindowCallback(IntPtr hwnd, IntPtr context);

        [DllImport("user32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool EnumWindows(WindowCallback callback, IntPtr context);
        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool IsWindowVisible(IntPtr hwnd);
        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool IsIconic(IntPtr hwnd);
        [DllImport("user32.dll")]
        private static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint processId);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern int GetWindowText(IntPtr hwnd, StringBuilder text, int maxCount);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern int GetClassName(IntPtr hwnd, StringBuilder text, int maxCount);

        public static WindowInfo[] Find(int[] processIds) {
            var owners = new HashSet<int>(processIds);
            var windows = new List<WindowInfo>();
            WindowCallback callback = delegate(IntPtr hwnd, IntPtr context) {
                uint owner;
                if (GetWindowThreadProcessId(hwnd, out owner) == 0 ||
                    !owners.Contains((int)owner) || !IsWindowVisible(hwnd)) return true;
                var title = new StringBuilder(512);
                var className = new StringBuilder(256);
                GetWindowText(hwnd, title, title.Capacity);
                GetClassName(hwnd, className, className.Capacity);
                windows.Add(new WindowInfo {
                    Hwnd = hwnd.ToInt64(), ProcessId = (int)owner,
                    Title = title.ToString(), ClassName = className.ToString(),
                    Minimized = IsIconic(hwnd)
                });
                return true;
            };
            if (!EnumWindows(callback, IntPtr.Zero))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            return windows.ToArray();
        }
    }
}
'@
        }
        $sampleProcessIds = [int[]]@($sampleProcesses | ForEach-Object { $_.Id })
        $sampleWindows = @([SpecialKiboEggFrameSampler.WindowQuery]::Find($sampleProcessIds))
        if ($sampleWindows.Count -gt 1) {
            Write-Host '检测到多个 AzurPromilia 可见顶层窗口，未启动采样。请手动关闭额外窗口后重试。'
            $sampleWindows | Select-Object ProcessId, Hwnd, ClassName, Minimized, Title |
                Format-Table -AutoSize -Wrap | Out-Host
            throw '无法唯一绑定游戏窗口；不会按前台窗口、窗口大小或列表顺序自动选择。'
        }
        if ($sampleWindows.Count -eq 0) {
            throw '没有找到 AzurPromilia 的可见顶层窗口，未启动采样。'
        }
        $sampleWindow = $sampleWindows[0]
        if ($sampleWindow.ClassName -ne 'UnityWndClass' -or $sampleWindow.Minimized) {
            $sampleWindows | Select-Object ProcessId, Hwnd, ClassName, Minimized, Title |
                Format-Table -AutoSize -Wrap | Out-Host
            throw '唯一窗口不是可采集的 Unity 游戏窗口，或已最小化。请用户手动调整后重试。'
        }
        Write-Host "真实只读采样：PID $($sampleWindow.ProcessId)，固定 HWND $($sampleWindow.Hwnd)；单批 6 秒 / 4fps。"
        $sampleArguments += @('--real', '--hwnd', $sampleWindow.Hwnd.ToString([Globalization.CultureInfo]::InvariantCulture))
    } elseif ($ReplaySource) {
        Write-Host "只读回放旧采样：$ReplaySource；不重新采集、不改写旧源。"
    } else {
        Write-Host 'Mock 合成采样：单批 6 秒 / 4fps；不查询或读取游戏窗口。'
    }

    if (-not $ReplaySource) { Write-Host "采样目录：$sampleOutput" }
    # 采集保留原资源合同；Python 只在关闭捕获后的后处理内限资源并恢复。
    & $samplePython @sampleArguments
    $sampleExitCode = $LASTEXITCODE
    if ($sampleExitCode -ne 0) {
        Write-Host "采样/识别未全部完成（退出码 $sampleExitCode）；启动校验拒绝时不生成输出，已开始的批次请查看 summary.json。"
    } elseif ($Recognize) {
        Write-Host '只读采样/非实时回放完成；采集、提交、处理完成、确认观测和正式条目数分别见报告。'
    } else {
        Write-Host '本批采样完成。请将整个输出目录交给主代理核验。'
    }
    if ($Recognize) {
        Write-Host "查看命令：& '$samplePython' -B '$sampleProject\app_desktop.py' --data-root '$sampleResultRoot'"
        Write-Host '在现有桌面的“发现”页选择本次地图；底图未复制，无位姿的条目保持未定位。'
        if ($View -and (Test-Path -LiteralPath (Join-Path $sampleResultRoot 'assets\map') -PathType Container)) {
            # 另起现有默认 Mock 桌面，不传 --real、不继承后处理子进程的单核设置。
            & $samplePython -B (Join-Path $sampleProject 'app_desktop.py') --data-root $sampleResultRoot
            if ($LASTEXITCODE -ne 0 -and $sampleExitCode -eq 0) { $sampleExitCode = $LASTEXITCODE }
        }
    }
    exit $sampleExitCode
} catch {
    [Console]::Error.WriteLine("采样启动失败：$($_.Exception.Message)")
    exit 2
}
