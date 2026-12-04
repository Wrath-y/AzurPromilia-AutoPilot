using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace ApapNativeInput
{
    internal static class Program
    {
        private const int WM_INPUT = 0x00FF;
        private const uint RID_INPUT = 0x10000003;
        private const uint RIM_TYPEMOUSE = 0;
        private const uint RIDEV_INPUTSINK = 0x00000100;
        private const uint RIDEV_REMOVE = 0x00000001;
        private const uint PM_REMOVE = 0x0001;
        private const int INPUT_MOUSE = 0;
        private const int INPUT_KEYBOARD = 1;
        private const uint MOUSEEVENTF_MOVE = 0x0001;
        private const uint KEYEVENTF_KEYUP = 0x0002;
        private const uint KEYEVENTF_SCANCODE = 0x0008;

        [StructLayout(LayoutKind.Sequential)]
        private struct RAWINPUTDEVICE
        {
            public ushort usUsagePage;
            public ushort usUsage;
            public uint dwFlags;
            public IntPtr hwndTarget;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct RAWINPUTHEADER
        {
            public uint dwType;
            public uint dwSize;
            public IntPtr hDevice;
            public IntPtr wParam;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct RAWMOUSE
        {
            public ushort usFlags;
            public uint ulButtons;
            public uint ulRawButtons;
            public int lLastX;
            public int lLastY;
            public uint ulExtraInformation;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct RAWINPUT
        {
            public RAWINPUTHEADER header;
            public RAWMOUSE mouse;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct MSG
        {
            public IntPtr hwnd;
            public uint message;
            public IntPtr wParam;
            public IntPtr lParam;
            public uint time;
            public int ptX;
            public int ptY;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct MOUSEINPUT
        {
            public int dx;
            public int dy;
            public uint mouseData;
            public uint dwFlags;
            public uint time;
            public UIntPtr dwExtraInfo;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct KEYBDINPUT
        {
            public ushort wVk;
            public ushort wScan;
            public uint dwFlags;
            public uint time;
            public UIntPtr dwExtraInfo;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct HARDWAREINPUT
        {
            public uint uMsg;
            public ushort wParamL;
            public ushort wParamH;
        }

        [StructLayout(LayoutKind.Explicit)]
        private struct INPUTUNION
        {
            [FieldOffset(0)] public MOUSEINPUT mi;
            [FieldOffset(0)] public KEYBDINPUT ki;
            [FieldOffset(0)] public HARDWAREINPUT hi;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct INPUT
        {
            public int type;
            public INPUTUNION u;
        }

        [DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr CreateWindowExW(
            uint dwExStyle, string lpClassName, string lpWindowName, uint dwStyle,
            int x, int y, int nWidth, int nHeight, IntPtr hWndParent,
            IntPtr hMenu, IntPtr hInstance, IntPtr lpParam);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool DestroyWindow(IntPtr hWnd);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool RegisterRawInputDevices(
            RAWINPUTDEVICE[] pRawInputDevices, uint uiNumDevices, uint cbSize);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern uint GetRawInputData(
            IntPtr hRawInput, uint uiCommand, IntPtr pData, ref uint pcbSize, uint cbSizeHeader);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern bool PeekMessageW(
            out MSG lpMsg, IntPtr hWnd, uint wMsgFilterMin, uint wMsgFilterMax, uint wRemoveMsg);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        private static extern IntPtr DefWindowProcW(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);

        [DllImport("user32.dll")]
        private static extern IntPtr GetForegroundWindow();

        [DllImport("user32.dll")]
        private static extern short GetAsyncKeyState(int vKey);

        [DllImport("user32.dll")]
        private static extern uint MapVirtualKeyW(uint uCode, uint uMapType);

        [DllImport("user32.dll", SetLastError = true)]
        private static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

        [DllImport("winmm.dll")]
        private static extern uint timeBeginPeriod(uint uPeriod);

        [DllImport("winmm.dll")]
        private static extern uint timeEndPeriod(uint uPeriod);

        private static readonly Tuple<string, int>[] TrackedKeys = new[]
        {
            Tuple.Create("W", 0x57), Tuple.Create("A", 0x41), Tuple.Create("S", 0x53),
            Tuple.Create("D", 0x44), Tuple.Create("Space", 0x20), Tuple.Create("Ctrl", 0x11),
            Tuple.Create("Shift", 0x10), Tuple.Create("T", 0x54), Tuple.Create("F", 0x46),
        };

        private static readonly Dictionary<string, int> KeyToVk = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase)
        {
            { "W", 0x57 }, { "A", 0x41 }, { "S", 0x53 }, { "D", 0x44 },
            { "Space", 0x20 }, { "Ctrl", 0x11 }, { "Shift", 0x10 },
            { "T", 0x54 }, { "F", 0x46 },
        };

        private static volatile bool _stopRequested = false;

        private static void StartStdinStopWatcher()
        {
            Thread t = new Thread(() =>
            {
                try
                {
                    string line;
                    while ((line = Console.ReadLine()) != null)
                    {
                        if (line.Trim().Equals("STOP", StringComparison.OrdinalIgnoreCase))
                        {
                            _stopRequested = true;
                            break;
                        }
                    }
                    _stopRequested = true;
                }
                catch { _stopRequested = true; }
            });
            t.IsBackground = true;
            t.Start();
        }

        private static void SendKey(int vk, bool down)
        {
            uint scan = MapVirtualKeyW((uint)vk, 0);
            uint flags = KEYEVENTF_SCANCODE | (down ? 0u : KEYEVENTF_KEYUP);
            INPUT[] inp = new INPUT[1];
            inp[0].type = INPUT_KEYBOARD;
            inp[0].u.ki = new KEYBDINPUT { wVk = 0, wScan = (ushort)scan, dwFlags = flags, time = 0, dwExtraInfo = UIntPtr.Zero };
            SendInput(1, inp, Marshal.SizeOf(typeof(INPUT)));
        }

        private static void SendWholeMouse(int dx, int dy, IntPtr targetHwnd)
        {
            if (_stopRequested || GetForegroundWindow() != targetHwnd) return;
            INPUT[] inp = new INPUT[1];
            inp[0].type = INPUT_MOUSE;
            inp[0].u.mi = new MOUSEINPUT
            {
                dx = dx, dy = dy,
                mouseData = 0, dwFlags = MOUSEEVENTF_MOVE, time = 0, dwExtraInfo = UIntPtr.Zero
            };
            SendInput(1, inp, Marshal.SizeOf(typeof(INPUT)));
        }

        private static void SendLinearMouse(int dx, int dy, IntPtr targetHwnd)
        {
            const int stepCap = 4;
            int n = Math.Max(1, (Math.Max(Math.Abs(dx), Math.Abs(dy)) + stepCap - 1) / stepCap);
            var chunks = new List<Tuple<int, int>>(n);
            int px = 0, py = 0;
            for (int i = 1; i <= n; i++)
            {
                int tx = (int)Math.Round((double)dx * i / n);
                int ty = (int)Math.Round((double)dy * i / n);
                int sx = tx - px, sy = ty - py;
                px = tx; py = ty;
                if (sx != 0 || sy != 0) chunks.Add(Tuple.Create(sx, sy));
            }
            int sz = Marshal.SizeOf(typeof(INPUT));
            for (int offset = 0; offset < chunks.Count; offset += 24)
            {
                if (_stopRequested || GetForegroundWindow() != targetHwnd) return;
                int cnt = Math.Min(24, chunks.Count - offset);
                INPUT[] batch = new INPUT[cnt];
                for (int j = 0; j < cnt; j++)
                {
                    batch[j].type = INPUT_MOUSE;
                    batch[j].u.mi = new MOUSEINPUT
                    {
                        dx = chunks[offset + j].Item1, dy = chunks[offset + j].Item2,
                        mouseData = 0, dwFlags = MOUSEEVENTF_MOVE, time = 0, dwExtraInfo = UIntPtr.Zero
                    };
                }
                SendInput((uint)cnt, batch, sz);
            }
        }

        private static int RunCapture(IntPtr targetHwnd)
        {
            Console.OutputEncoding = Encoding.UTF8;
            StartStdinStopWatcher();
            IntPtr msgHwnd = CreateWindowExW(0, "STATIC", null, 0, 0, 0, 0, 0, new IntPtr(-3), IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
            if (msgHwnd == IntPtr.Zero) { Console.Error.WriteLine("ERR CreateWindowExW"); return 2; }
            var rid = new RAWINPUTDEVICE[] { new RAWINPUTDEVICE { usUsagePage = 1, usUsage = 2, dwFlags = RIDEV_INPUTSINK, hwndTarget = msgHwnd } };
            if (!RegisterRawInputDevices(rid, 1, (uint)Marshal.SizeOf(typeof(RAWINPUTDEVICE))))
            {
                DestroyWindow(msgHwnd);
                Console.Error.WriteLine("ERR RegisterRawInputDevices");
                return 3;
            }

            uint headerSize = (uint)Marshal.SizeOf(typeof(RAWINPUTHEADER));
            uint bufCap = 128;
            IntPtr buf = Marshal.AllocHGlobal((int)bufCap);
            var sw = Stopwatch.StartNew();
            string prevKeys = "";
            bool prevFg = false;
            int accumDx = 0, accumDy = 0;
            double lastFlush = 0.0;

            Console.WriteLine("READY");
            Console.Out.Flush();

            try
            {
                while (!_stopRequested)
                {
                    bool fg = (GetForegroundWindow() == targetHwnd);
                    double now = sw.Elapsed.TotalSeconds;
                    MSG msg;
                    while (PeekMessageW(out msg, msgHwnd, 0, 0, PM_REMOVE))
                    {
                        if (msg.message == WM_INPUT && fg)
                        {
                            uint size = 0;
                            GetRawInputData(msg.lParam, RID_INPUT, IntPtr.Zero, ref size, headerSize);
                            if (size > 0)
                            {
                                if (size > bufCap)
                                {
                                    Marshal.FreeHGlobal(buf);
                                    bufCap = Math.Max(size, bufCap * 2);
                                    buf = Marshal.AllocHGlobal((int)bufCap);
                                }
                                if (GetRawInputData(msg.lParam, RID_INPUT, buf, ref size, headerSize) == size)
                                {
                                    RAWINPUT raw = (RAWINPUT)Marshal.PtrToStructure(buf, typeof(RAWINPUT));
                                    if (raw.header.dwType == RIM_TYPEMOUSE && (raw.mouse.usFlags & 1) == 0)
                                    {
                                        accumDx += raw.mouse.lLastX;
                                        accumDy += raw.mouse.lLastY;
                                    }
                                }
                            }
                        }
                        else { DefWindowProcW(msg.hwnd, msg.message, msg.wParam, msg.lParam); }
                    }

                    if (fg != prevFg)
                    {
                        prevFg = fg;
                        if (!fg) { accumDx = 0; accumDy = 0; prevKeys = ""; }
                        Console.WriteLine("F\t" + now.ToString("F6", CultureInfo.InvariantCulture) + "\t" + (fg ? "1" : "0"));
                        Console.Out.Flush();
                    }
                    if (fg)
                    {
                        var sb = new StringBuilder();
                        for (int i = 0; i < TrackedKeys.Length; i++)
                        {
                            if ((GetAsyncKeyState(TrackedKeys[i].Item2) & 0x8000) != 0)
                            {
                                if (sb.Length > 0) sb.Append(',');
                                sb.Append(TrackedKeys[i].Item1);
                            }
                        }
                        string curKeys = sb.ToString();
                        if (curKeys != prevKeys)
                        {
                            prevKeys = curKeys;
                            Console.WriteLine("K\t" + now.ToString("F6", CultureInfo.InvariantCulture) + "\t" + curKeys);
                            Console.Out.Flush();
                        }
                        if ((accumDx != 0 || accumDy != 0) && (now - lastFlush >= 0.008))
                        {
                            Console.WriteLine("M\t" + now.ToString("F6", CultureInfo.InvariantCulture) + "\t" + accumDx + "\t" + accumDy);
                            Console.Out.Flush();
                            accumDx = 0; accumDy = 0; lastFlush = now;
                        }
                    }
                    Thread.Sleep(2);
                }
            }
            finally
            {
                Marshal.FreeHGlobal(buf);
                var unreg = new RAWINPUTDEVICE[] { new RAWINPUTDEVICE { usUsagePage = 1, usUsage = 2, dwFlags = RIDEV_REMOVE, hwndTarget = IntPtr.Zero } };
                RegisterRawInputDevices(unreg, 1, (uint)Marshal.SizeOf(typeof(RAWINPUTDEVICE)));
                DestroyWindow(msgHwnd);
            }
            return 0;
        }

        private struct MacroEvent { public double T; public char Kind; public int A; public int B; public double Extra; public string Text; }

        private static int RunPlay(IntPtr targetHwnd, string tsvPath, bool split)
        {
            Console.OutputEncoding = Encoding.UTF8;
            StartStdinStopWatcher();
            var events = new List<MacroEvent>(2048);
            foreach (string rawLine in File.ReadAllLines(tsvPath, Encoding.UTF8))
            {
                if (string.IsNullOrWhiteSpace(rawLine)) continue;
                string[] parts = rawLine.Split('\t');
                if (parts.Length < 3) continue;
                double t = double.Parse(parts[0], CultureInfo.InvariantCulture);
                char kind = parts[1][0];
                var ev = new MacroEvent { T = t, Kind = kind, Text = "" };
                if (kind == 'D' || kind == 'U')
                {
                    int vk;
                    if (!KeyToVk.TryGetValue(parts[2], out vk)) continue;
                    ev.A = vk;
                    if (parts.Length >= 4) ev.Text = parts[3];
                }
                else if (kind == 'M')
                {
                    if (parts.Length < 4) continue;
                    ev.A = int.Parse(parts[2], CultureInfo.InvariantCulture);
                    ev.B = int.Parse(parts[3], CultureInfo.InvariantCulture);
                }
                else if (kind == 'G')
                {
                    ev.Extra = double.Parse(parts[2], CultureInfo.InvariantCulture);
                    if (parts.Length >= 4) ev.Text = parts[3];
                }
                events.Add(ev);
            }

            if (GetForegroundWindow() != targetHwnd)
            {
                Console.WriteLine("ABORT\tnot_foreground");
                Console.Out.Flush();
                return 4;
            }

            var held = new HashSet<int>();
            int executed = 0, fPresses = 0;
            double fDownAt = -1.0;
            var sw = Stopwatch.StartNew();

            try
            {
                for (int i = 0; i < events.Count; i++)
                {
                    MacroEvent ev = events[i];
                    while (true)
                    {
                        if (_stopRequested || GetForegroundWindow() != targetHwnd)
                        {
                            Console.WriteLine("ABORT\tfocus_or_stop\t" + executed + "\t" + sw.Elapsed.TotalSeconds.ToString("F3", CultureInfo.InvariantCulture));
                            Console.Out.Flush();
                            return 1;
                        }
                        double rem = ev.T - sw.Elapsed.TotalSeconds;
                        if (rem <= 0.0) break;
                        if (rem > 0.004) Thread.Sleep(1);
                        else Thread.SpinWait(80);
                    }
                    if (_stopRequested || GetForegroundWindow() != targetHwnd)
                    {
                        Console.WriteLine("ABORT\tfocus_or_stop\t" + executed + "\t" + sw.Elapsed.TotalSeconds.ToString("F3", CultureInfo.InvariantCulture));
                        Console.Out.Flush();
                        return 1;
                    }
                    if (ev.Kind == 'D')
                    {
                        if (held.Add(ev.A)) { SendKey(ev.A, true); if (ev.A == 0x46) fDownAt = ev.T; executed++; }
                    }
                    else if (ev.Kind == 'U')
                    {
                        if (held.Remove(ev.A))
                        {
                            SendKey(ev.A, false); executed++;
                            if (ev.A == 0x46)
                            {
                                fPresses++;
                                double dur = fDownAt >= 0 ? Math.Max(0.1, ev.T - fDownAt) : 0.5;
                                fDownAt = -1.0;
                                Console.WriteLine("LOOT\t" + fPresses + "\t" + dur.ToString("F3", CultureInfo.InvariantCulture) + "\t" + ev.Text);
                                Console.Out.Flush();
                            }
                        }
                    }
                    else if (ev.Kind == 'M')
                    {
                        int dx = ev.A;
                        int dy = ev.B;
                        if (dx != 0 || dy != 0)
                        {
                            int span = Math.Max(Math.Abs(dx), Math.Abs(dy));
                            int parts = Math.Max(1, (span + 359) / 360);
                            int px = 0, py = 0;
                            for (int p = 1; p <= parts; p++)
                            {
                                int tx = (int)Math.Round((double)dx * p / parts);
                                int ty = (int)Math.Round((double)dy * p / parts);
                                int sx = tx - px, sy = ty - py;
                                px = tx; py = ty;
                                if (sx == 0 && sy == 0) continue;
                                if (split) SendLinearMouse(sx, sy, targetHwnd);
                                else SendWholeMouse(sx, sy, targetHwnd);
                            }
                            executed++;
                        }
                    }
                    else if (ev.Kind == 'G')
                    {
                        double dur = Math.Max(0.1, Math.Min(3.0, ev.Extra));
                        SendKey(0x46, true); held.Add(0x46);
                        Thread.Sleep((int)(Math.Min(0.15, dur) * 1000));
                        SendKey(0x46, false); held.Remove(0x46);
                        fPresses++; executed++;
                        Console.WriteLine("LOOT\t" + fPresses + "\t" + dur.ToString("F3", CultureInfo.InvariantCulture) + "\t" + ev.Text);
                        Console.Out.Flush();
                    }
                }
            }
            finally
            {
                foreach (int vk in held) { try { SendKey(vk, false); } catch { } }
                held.Clear();
            }

            Console.WriteLine("DONE\t" + executed + "\t" + fPresses + "\t" + sw.Elapsed.TotalSeconds.ToString("F3", CultureInfo.InvariantCulture));
            Console.Out.Flush();
            return 0;
        }

        public static int Main(string[] args)
        {
            if (args.Length < 2) { Console.Error.WriteLine("Usage: apap_input_host.exe capture <hwnd> | play <hwnd> <tsv> [split]"); return 1; }
            string mode = args[0].ToLowerInvariant();
            IntPtr hwnd = new IntPtr(long.Parse(args[1], CultureInfo.InvariantCulture));
            try { Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.High; } catch { }
            try { Thread.CurrentThread.Priority = ThreadPriority.Highest; } catch { }
            bool timerSet = (timeBeginPeriod(1) == 0);
            try
            {
                if (mode == "capture") return RunCapture(hwnd);
                if (mode == "play" && args.Length >= 3)
                {
                    bool split = !(args.Length >= 4 && args[3] == "0");
                    return RunPlay(hwnd, args[2], split);
                }
                return 1;
            }
            finally { if (timerSet) timeEndPeriod(1); }
        }
    }
}
