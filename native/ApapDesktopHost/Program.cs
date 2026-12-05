using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace ApapNativeDesktop
{
    internal static class Program
    {
        private const int WM_NCCALCSIZE = 0x0083;
        private const int WM_NCHITTEST = 0x0084;
        private const int WM_NCLBUTTONDOWN = 0x00A1;
        private const int HTCAPTION = 2;
        private const int HTLEFT = 10;
        private const int HTRIGHT = 11;
        private const int HTTOP = 12;
        private const int HTTOPLEFT = 13;
        private const int HTTOPRIGHT = 14;
        private const int HTBOTTOM = 15;
        private const int HTBOTTOMLEFT = 16;
        private const int HTBOTTOMRIGHT = 17;
        private const int WS_THICKFRAME = 0x00040000;
        private const int WS_MINIMIZEBOX = 0x00020000;
        private const int WS_MAXIMIZEBOX = 0x00010000;
        private const int WS_SYSMENU = 0x00080000;
        private const int DWMWA_USE_IMMERSIVE_DARK_MODE = 20;
        private const int DWMWA_WINDOW_CORNER_PREFERENCE = 33;
        private const int DWMWCP_ROUND = 2;
        private const uint SWP_NOSIZE = 0x0001;
        private const uint SWP_NOMOVE = 0x0002;
        private const uint SWP_NOZORDER = 0x0004;
        private const uint SWP_NOACTIVATE = 0x0010;
        private const uint SWP_FRAMECHANGED = 0x0020;

        [StructLayout(LayoutKind.Sequential)]
        private struct MARGINS { public int Left, Right, Top, Bottom; }

        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

        [DllImport("dwmapi.dll")]
        private static extern int DwmExtendFrameIntoClientArea(IntPtr hWnd, ref MARGINS pMarInset);

        [DllImport("user32.dll")]
        private static extern bool ReleaseCapture();

        [DllImport("user32.dll")]
        private static extern bool PostMessageW(IntPtr hWnd, int msg, IntPtr wParam, IntPtr lParam);

        [DllImport("user32.dll")]
        private static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);

        [STAThread]
        private static int Main(string[] args)
        {
            string url = "";
            string storage = "";
            string title = "AzurPromilia-AutoPilot · APAP";
            string iconPath = "";
            int parentPid = 0;
            bool debug = false;

            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                string Next() => (i + 1 < args.Length) ? args[++i] : "";
                switch (a)
                {
                    case "--url": url = Next(); break;
                    case "--storage": storage = Next(); break;
                    case "--title": title = Next(); break;
                    case "--icon": iconPath = Next(); break;
                    case "--parent-pid": int.TryParse(Next(), out parentPid); break;
                    case "--debug": debug = true; break;
                }
            }

            if (string.IsNullOrWhiteSpace(url))
            {
                MessageBox.Show("Missing --url parameter.", "APAP Desktop Host", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 2;
            }

            ApplicationConfiguration.Initialize();
            using var form = new MainForm(url, storage, title, iconPath, parentPid, debug);
            Application.Run(form);
            return 0;
        }

        private sealed class MainForm : Form
        {
            private readonly string _url;
            private readonly string _storage;
            private readonly int _parentPid;
            private readonly bool _debug;
            private readonly WebView2 _webView;
            private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMilliseconds(900) };
            private bool _confirmedClose;
            private bool _hwndAnnounced;
            private bool _revealed;

            private void RevealOnce()
            {
                if (_revealed || IsDisposed) return;
                _revealed = true;
                try
                {
                    Opacity = 1.0;
                    Activate();
                }
                catch { }
            }

            protected override CreateParams CreateParams
            {
                get
                {
                    var cp = base.CreateParams;
                    cp.Style |= WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU;
                    return cp;
                }
            }

            public MainForm(string url, string storage, string title, string iconPath, int parentPid, bool debug)
            {
                _url = url;
                _storage = storage;
                _parentPid = parentPid;
                _debug = debug;

                Text = title;
                FormBorderStyle = FormBorderStyle.None;
                Width = 1440;
                Height = 900;
                MinimumSize = new Size(1100, 700);
                StartPosition = FormStartPosition.CenterScreen;
                BackColor = Color.FromArgb(0x0b, 0x0f, 0x14);
                Padding = new Padding(0);
                // 启动首帧先保持全透明，待无边框 DWM 属性与 WebView2 首屏渲染就绪后再显示，
                // 避免闪现经典 Win7/Win10 默认窗口边框或黑屏。
                Opacity = 0.0;

                if (!string.IsNullOrWhiteSpace(iconPath) && File.Exists(iconPath))
                {
                    try { Icon = new Icon(iconPath); } catch { }
                }

                _webView = new WebView2
                {
                    Dock = DockStyle.Fill,
                    DefaultBackgroundColor = Color.FromArgb(0x0b, 0x0f, 0x14)
                };
                Controls.Add(_webView);

                HandleCreated += (_, _) =>
                {
                    try
                    {
                        int dark = 1;
                        DwmSetWindowAttribute(Handle, DWMWA_USE_IMMERSIVE_DARK_MODE, ref dark, sizeof(int));
                        int round = DWMWCP_ROUND;
                        DwmSetWindowAttribute(Handle, DWMWA_WINDOW_CORNER_PREFERENCE, ref round, sizeof(int));
                        var margins = new MARGINS { Left = 0, Right = 0, Top = 0, Bottom = 1 };
                        DwmExtendFrameIntoClientArea(Handle, ref margins);
                        SetWindowPos(Handle, IntPtr.Zero, 0, 0, 0, 0,
                            SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
                    }
                    catch { }
                    if (!_hwndAnnounced)
                    {
                        _hwndAnnounced = true;
                        try
                        {
                            Console.Out.WriteLine($"HWND:{Handle.ToInt64()}");
                            Console.Out.Flush();
                        }
                        catch { }
                    }
                };

                Shown += async (_, _) => await InitWebViewAsync();
                FormClosing += OnFormClosing;
                StartCommandLoop();
                if (_parentPid > 0)
                    StartParentWatcher(_parentPid);
            }

            protected override void WndProc(ref Message m)
            {
                if (m.Msg == WM_NCCALCSIZE && m.WParam != IntPtr.Zero)
                {
                    // 去掉系统标题栏，保持无边框；最大化时避免内容溢出屏幕工作区
                    if (WindowState == FormWindowState.Maximized)
                    {
                        Padding = new Padding(8);
                    }
                    else
                    {
                        Padding = new Padding(0);
                    }
                    m.Result = IntPtr.Zero;
                    return;
                }
                if (m.Msg == WM_NCHITTEST && WindowState == FormWindowState.Normal)
                {
                    base.WndProc(ref m);
                    var pt = PointToClient(new Point((int)(m.LParam.ToInt64() & 0xFFFF), (int)((m.LParam.ToInt64() >> 16) & 0xFFFF)));
                    const int grip = 6;
                    bool left = pt.X <= grip;
                    bool right = pt.X >= ClientSize.Width - grip;
                    bool top = pt.Y <= grip;
                    bool bottom = pt.Y >= ClientSize.Height - grip;
                    if (top && left) { m.Result = (IntPtr)HTTOPLEFT; return; }
                    if (top && right) { m.Result = (IntPtr)HTTOPRIGHT; return; }
                    if (bottom && left) { m.Result = (IntPtr)HTBOTTOMLEFT; return; }
                    if (bottom && right) { m.Result = (IntPtr)HTBOTTOMRIGHT; return; }
                    if (left) { m.Result = (IntPtr)HTLEFT; return; }
                    if (right) { m.Result = (IntPtr)HTRIGHT; return; }
                    if (top) { m.Result = (IntPtr)HTTOP; return; }
                    if (bottom) { m.Result = (IntPtr)HTBOTTOM; return; }
                    return;
                }
                base.WndProc(ref m);
            }

            private void StartCommandLoop()
            {
                var thread = new Thread(() =>
                {
                    try
                    {
                        while (Console.ReadLine() is string raw)
                        {
                            string cmd = raw.Trim().ToUpperInvariant();
                            if (string.IsNullOrEmpty(cmd)) continue;
                            if (IsDisposed || !IsHandleCreated) break;
                            try
                            {
                                BeginInvoke(new Action(() => HandleWindowCommand(cmd)));
                            }
                            catch { break; }
                        }
                    }
                    catch { }
                }) { IsBackground = true };
                thread.Start();
            }

            private void HandleWindowCommand(string cmd)
            {
                switch (cmd)
                {
                    case "DRAG":
                        ReleaseCapture();
                        PostMessageW(Handle, WM_NCLBUTTONDOWN, (IntPtr)HTCAPTION, IntPtr.Zero);
                        break;
                    case "MINIMIZE":
                        WindowState = FormWindowState.Minimized;
                        break;
                    case "MAXIMIZE":
                        WindowState = WindowState == FormWindowState.Maximized
                            ? FormWindowState.Normal
                            : FormWindowState.Maximized;
                        break;
                    case "CLOSE":
                        Close();
                        break;
                }
            }

            private void StartParentWatcher(int pid)
            {
                var thread = new Thread(() =>
                {
                    try
                    {
                        using var proc = Process.GetProcessById(pid);
                        proc.WaitForExit();
                    }
                    catch { }
                    try
                    {
                        if (!IsDisposed && IsHandleCreated)
                        {
                            BeginInvoke(new Action(() =>
                            {
                                _confirmedClose = true;
                                Close();
                            }));
                        }
                    }
                    catch { }
                }) { IsBackground = true };
                thread.Start();
            }

            private async Task InitWebViewAsync()
            {
                try
                {
                    string? userData = string.IsNullOrWhiteSpace(_storage) ? null : _storage;
                    if (!string.IsNullOrWhiteSpace(userData))
                        Directory.CreateDirectory(userData);
                    var env = await CoreWebView2Environment.CreateAsync(null, userData);
                    await _webView.EnsureCoreWebView2Async(env);
                    var settings = _webView.CoreWebView2.Settings;
                    settings.AreDevToolsEnabled = _debug;
                    settings.AreDefaultContextMenusEnabled = _debug;
                    settings.IsStatusBarEnabled = false;
                    settings.IsZoomControlEnabled = false;

                    _webView.CoreWebView2.NewWindowRequested += (_, e) =>
                    {
                        if (!string.IsNullOrWhiteSpace(e.Uri) &&
                            (e.Uri.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                             e.Uri.StartsWith("https://", StringComparison.OrdinalIgnoreCase)))
                        {
                            e.Handled = true;
                            try { Process.Start(new ProcessStartInfo(e.Uri) { UseShellExecute = true }); } catch { }
                        }
                    };

                    _webView.CoreWebView2.NavigationCompleted += async (_, _) =>
                    {
                        await Task.Delay(60);
                        if (!IsDisposed) RevealOnce();
                    };

                    _webView.Source = new Uri(_url);
                    _ = Task.Run(async () =>
                    {
                        await Task.Delay(2200);
                        try
                        {
                            if (!IsDisposed && IsHandleCreated && !_revealed)
                                BeginInvoke(new Action(RevealOnce));
                        }
                        catch { }
                    });
                }
                catch (Exception ex)
                {
                    RevealOnce();
                    MessageBox.Show(
                        $"WebView2 初始化失败：{ex.Message}\n请确认已安装 Microsoft Edge WebView2 Runtime。",
                        "APAP Desktop Host", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    _confirmedClose = true;
                    Close();
                }
            }

            private bool IsPatrolRunning()
            {
                try
                {
                    var uri = new Uri(_url);
                    string stateUrl = $"{uri.Scheme}://{uri.Authority}/api/state";
                    using var req = new HttpRequestMessage(HttpMethod.Get, stateUrl);
                    var query = uri.Query;
                    int idx = query.IndexOf("t=", StringComparison.Ordinal);
                    if (idx >= 0)
                    {
                        string tok = query[(idx + 2)..];
                        int amp = tok.IndexOf('&');
                        if (amp >= 0) tok = tok[..amp];
                        if (!string.IsNullOrEmpty(tok))
                            req.Headers.Add("X-Kibo-Token", Uri.UnescapeDataString(tok));
                    }
                    using var resp = _http.Send(req);
                    if (!resp.IsSuccessStatusCode) return false;
                    using var stream = resp.Content.ReadAsStream();
                    using var doc = JsonDocument.Parse(stream);
                    var root = doc.RootElement;
                    bool running = root.TryGetProperty("running", out var r) && r.ValueKind == JsonValueKind.True;
                    bool enabled = root.TryGetProperty("enabled", out var en) && en.ValueKind == JsonValueKind.True;
                    bool paused = root.TryGetProperty("paused", out var pa) && pa.ValueKind == JsonValueKind.True;
                    return running || enabled || paused;
                }
                catch
                {
                    return false;
                }
            }

            private void OnFormClosing(object? sender, FormClosingEventArgs e)
            {
                if (_confirmedClose || e.CloseReason == CloseReason.WindowsShutDown)
                    return;
                if (IsPatrolRunning())
                {
                    var res = MessageBox.Show(
                        "当前巡航任务仍在运行中，确定要停止任务并关闭窗口吗？",
                        "确认关闭 APAP",
                        MessageBoxButtons.YesNo,
                        MessageBoxIcon.Warning,
                        MessageBoxDefaultButton.Button2);
                    if (res != DialogResult.Yes)
                    {
                        e.Cancel = true;
                        return;
                    }
                }
                _confirmedClose = true;
            }
        }
    }
}
