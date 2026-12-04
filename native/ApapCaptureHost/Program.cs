using System;
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Threading;
using Windows.Graphics;
using Windows.Graphics.Capture;
using Windows.Graphics.DirectX;
using Windows.Graphics.DirectX.Direct3D11;
using WinRT;

namespace ApapNativeCapture
{
    internal static unsafe class Program
    {
        private const int HeaderSize = 64;
        private const int StatusStarting = 0;
        private const int StatusRunning = 1;
        private const int StatusGeometryChanged = 2;
        private const int StatusClosed = 3;
        private const int StatusError = 4;

        private const uint D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20;
        private const uint D3D11_SDK_VERSION = 7;
        private const int D3D_DRIVER_TYPE_HARDWARE = 1;
        private const uint D3D11_USAGE_STAGING = 3;
        private const uint D3D11_CPU_ACCESS_READ = 0x20000;
        private const uint D3D11_MAP_READ = 1;
        private const uint DXGI_FORMAT_B8G8R8A8_UNORM = 87;

        private static readonly Guid IID_IDXGIDevice = new("54ec77fa-1377-44e6-8c32-88fd5f44c84c");
        private static readonly Guid IID_ID3D11Texture2D = new("6f15aaf2-d208-4e89-9ab4-489535d34f9c");
        private static readonly Guid IID_IDirect3DDxgiInterfaceAccess = new("A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1");
        private static readonly Guid IID_GraphicsCaptureItem = new("79C3F95B-31F7-4EC2-A464-632EF5D30760");

        [ComImport]
        [Guid("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IGraphicsCaptureItemInterop
        {
            IntPtr CreateForWindow(IntPtr window, ref Guid iid);
            IntPtr CreateForMonitor(IntPtr monitor, ref Guid iid);
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct D3D11_TEXTURE2D_DESC
        {
            public uint Width;
            public uint Height;
            public uint MipLevels;
            public uint ArraySize;
            public uint Format;
            public uint SampleCount;
            public uint SampleQuality;
            public uint Usage;
            public uint BindFlags;
            public uint CPUAccessFlags;
            public uint MiscFlags;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct D3D11_MAPPED_SUBRESOURCE
        {
            public IntPtr pData;
            public uint RowPitch;
            public uint DepthPitch;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct D3D11_BOX
        {
            public uint left, top, front, right, bottom, back;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct RECT
        {
            public int Left, Top, Right, Bottom;
        }

        [DllImport("d3d11.dll")]
        private static extern int D3D11CreateDevice(
            IntPtr pAdapter, int DriverType, IntPtr Software, uint Flags,
            IntPtr pFeatureLevels, uint FeatureLevels, uint SDKVersion,
            out IntPtr ppDevice, out int pFeatureLevel, out IntPtr ppImmediateContext);

        [DllImport("d3d11.dll")]
        private static extern int CreateDirect3D11DeviceFromDXGIDevice(IntPtr dxgiDevice, out IntPtr graphicsDevice);

        [DllImport("user32.dll")]
        private static extern bool IsWindow(IntPtr hWnd);

        [DllImport("user32.dll")]
        private static extern bool IsIconic(IntPtr hWnd);

        [DllImport("user32.dll")]
        private static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);

        [DllImport("user32.dll")]
        private static extern IntPtr SetThreadDpiAwarenessContext(IntPtr dpiContext);

        [DllImport("kernel32.dll")]
        private static extern bool QueryPerformanceCounter(out long lpPerformanceCount);

        [DllImport("kernel32.dll")]
        private static extern bool QueryPerformanceFrequency(out long lpFrequency);

        // D3D11 COM vtable delegates
        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate int CreateTexture2DDelegate(IntPtr device, ref D3D11_TEXTURE2D_DESC desc, IntPtr initialData, out IntPtr texture);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate void GetDescDelegate(IntPtr texture, out D3D11_TEXTURE2D_DESC desc);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate void CopySubresourceRegionDelegate(
            IntPtr ctx, IntPtr dst, uint dstSub, uint dstX, uint dstY, uint dstZ,
            IntPtr src, uint srcSub, ref D3D11_BOX srcBox);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate int MapDelegate(IntPtr ctx, IntPtr res, uint sub, uint mapType, uint mapFlags, out D3D11_MAPPED_SUBRESOURCE mapped);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate void UnmapDelegate(IntPtr ctx, IntPtr res, uint sub);

        [UnmanagedFunctionPointer(CallingConvention.StdCall)]
        private delegate int GetDxgiInterfaceDelegate(IntPtr access, ref Guid iid, out IntPtr iface);

        private static T GetVtbl<T>(IntPtr comObj, int index) where T : Delegate
        {
            IntPtr vtbl = Marshal.ReadIntPtr(comObj);
            IntPtr fn = Marshal.ReadIntPtr(vtbl, index * IntPtr.Size);
            return Marshal.GetDelegateForFunctionPointer<T>(fn);
        }

        private static int Main(string[] args)
        {
            if (args.Length < 10)
            {
                Console.Error.WriteLine("usage: apap_capture_host <hwnd> <shm_name> <evt_name> <width> <height> <crop_x> <crop_y> <surf_w> <surf_h> <screen_left> <screen_top>");
                return 2;
            }

            IntPtr hwnd = new(long.Parse(args[0]));
            string shmName = args[1];
            string evtName = args[2];
            int width = int.Parse(args[3]);
            int height = int.Parse(args[4]);
            int cropX = int.Parse(args[5]);
            int cropY = int.Parse(args[6]);
            int surfW = int.Parse(args[7]);
            int surfH = int.Parse(args[8]);
            int screenLeft = int.Parse(args[9]);
            int screenTop = args.Length > 10 ? int.Parse(args[10]) : 0;

            long frameBytes = (long)width * height * 3;
            long totalBytes = HeaderSize + frameBytes * 2;
            QueryPerformanceFrequency(out long qpcFreq);

            using var mmf = MemoryMappedFile.CreateOrOpen(shmName, totalBytes, MemoryMappedFileAccess.ReadWrite);
            using var view = mmf.CreateViewAccessor(0, totalBytes, MemoryMappedFileAccess.ReadWrite);
            using var frameEvent = new EventWaitHandle(false, EventResetMode.AutoReset, evtName);
            using var exitEvent = new ManualResetEventSlim(false);

            byte* basePtr = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref basePtr);
            IntPtr d3dDevice = IntPtr.Zero;
            IntPtr d3dCtx = IntPtr.Zero;
            IntPtr stagingTex = IntPtr.Zero;
            Direct3D11CaptureFramePool? pool = null;
            GraphicsCaptureSession? session = null;

            void WriteStatus(int status)
            {
                *(int*)(basePtr + 28) = status;
                Thread.MemoryBarrier();
                frameEvent.Set();
            }

            try
            {
                *(ulong*)(basePtr + 0) = 0;
                *(long*)(basePtr + 8) = 0;
                *(int*)(basePtr + 16) = 0;
                *(int*)(basePtr + 20) = width;
                *(int*)(basePtr + 24) = height;
                *(int*)(basePtr + 28) = StatusStarting;
                *(long*)(basePtr + 32) = qpcFreq;
                *(ulong*)(basePtr + 40) = 0;
                Thread.MemoryBarrier();

                int hr = D3D11CreateDevice(
                    IntPtr.Zero, D3D_DRIVER_TYPE_HARDWARE, IntPtr.Zero,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT, IntPtr.Zero, 0, D3D11_SDK_VERSION,
                    out d3dDevice, out _, out d3dCtx);
                if (hr < 0 || d3dDevice == IntPtr.Zero)
                    throw new COMException($"D3D11CreateDevice failed: 0x{hr:X8}", hr);

                Guid dxgiGuid = IID_IDXGIDevice;
                hr = Marshal.QueryInterface(d3dDevice, ref dxgiGuid, out IntPtr dxgiDevice);
                if (hr < 0) throw new COMException($"QI IDXGIDevice failed: 0x{hr:X8}", hr);
                IntPtr winrtDevPtr;
                try
                {
                    hr = CreateDirect3D11DeviceFromDXGIDevice(dxgiDevice, out winrtDevPtr);
                    if (hr < 0) throw new COMException($"CreateDirect3D11DeviceFromDXGIDevice failed: 0x{hr:X8}", hr);
                }
                finally
                {
                    Marshal.Release(dxgiDevice);
                }
                IDirect3DDevice winrtDevice = MarshalInterface<IDirect3DDevice>.FromAbi(winrtDevPtr);
                Marshal.Release(winrtDevPtr);

                var interop = GraphicsCaptureItem.As<IGraphicsCaptureItemInterop>();
                Guid itemGuid = IID_GraphicsCaptureItem;
                IntPtr itemPtr = interop.CreateForWindow(hwnd, ref itemGuid);
                if (itemPtr == IntPtr.Zero) throw new InvalidOperationException("CreateForWindow returned null");
                GraphicsCaptureItem item = MarshalInspectable<GraphicsCaptureItem>.FromAbi(itemPtr);
                Marshal.Release(itemPtr);

                var desc = new D3D11_TEXTURE2D_DESC
                {
                    Width = (uint)width,
                    Height = (uint)height,
                    MipLevels = 1,
                    ArraySize = 1,
                    Format = DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleCount = 1,
                    SampleQuality = 0,
                    Usage = D3D11_USAGE_STAGING,
                    BindFlags = 0,
                    CPUAccessFlags = D3D11_CPU_ACCESS_READ,
                    MiscFlags = 0
                };
                var createTex2D = GetVtbl<CreateTexture2DDelegate>(d3dDevice, 5);
                hr = createTex2D(d3dDevice, ref desc, IntPtr.Zero, out stagingTex);
                if (hr < 0) throw new COMException($"CreateTexture2D staging failed: 0x{hr:X8}", hr);

                var copySubresource = GetVtbl<CopySubresourceRegionDelegate>(d3dCtx, 46);
                var mapFn = GetVtbl<MapDelegate>(d3dCtx, 14);
                var unmapFn = GetVtbl<UnmapDelegate>(d3dCtx, 15);

                SizeInt32 poolSize = item.Size;
                pool = Direct3D11CaptureFramePool.CreateFreeThreaded(
                    winrtDevice, DirectXPixelFormat.B8G8R8A8UIntNormalized, 2, poolSize);
                session = pool.CreateCaptureSession(item);
                session.IsCursorCaptureEnabled = false;

                object frameLock = new();
                ulong seq = 0;
                int nextSlot = 0;

                item.Closed += (_, _) =>
                {
                    WriteStatus(StatusClosed);
                    exitEvent.Set();
                };

                pool.FrameArrived += (sender, _) =>
                {
                    if (exitEvent.IsSet) return;
                    lock (frameLock)
                    {
                        if (exitEvent.IsSet) return;
                        using var frame = sender.TryGetNextFrame();
                        if (frame == null) return;
                        try
                        {
                            if (!IsWindow(hwnd) || IsIconic(hwnd))
                            {
                                WriteStatus(StatusClosed);
                                exitEvent.Set();
                                return;
                            }
                            var contentSize = frame.ContentSize;
                            if (contentSize.Width != poolSize.Width || contentSize.Height != poolSize.Height)
                            {
                                poolSize = contentSize;
                                sender.Recreate(winrtDevice, DirectXPixelFormat.B8G8R8A8UIntNormalized, 2, poolSize);
                            }

                            IntPtr surfAbi = MarshalInterface<IDirect3DSurface>.FromManaged(frame.Surface);
                            IntPtr accessPtr = IntPtr.Zero;
                            IntPtr srcTex = IntPtr.Zero;
                            try
                            {
                                Guid accessGuid = IID_IDirect3DDxgiInterfaceAccess;
                                int qhr = Marshal.QueryInterface(surfAbi, ref accessGuid, out accessPtr);
                                if (qhr < 0) return;
                                var getIface = GetVtbl<GetDxgiInterfaceDelegate>(accessPtr, 3);
                                Guid texGuid = IID_ID3D11Texture2D;
                                qhr = getIface(accessPtr, ref texGuid, out srcTex);
                                if (qhr < 0 || srcTex == IntPtr.Zero) return;

                                var getDesc = GetVtbl<GetDescDelegate>(srcTex, 10);
                                getDesc(srcTex, out D3D11_TEXTURE2D_DESC srcDesc);
                                int fw = (int)srcDesc.Width;
                                int fh = (int)srcDesc.Height;

                                int cx, cy;
                                if (fw == surfW && fh == surfH)
                                {
                                    cx = cropX;
                                    cy = cropY;
                                }
                                else if (fw == width && fh == height)
                                {
                                    cx = 0;
                                    cy = 0;
                                }
                                else if (fw >= width && fh >= height)
                                {
                                    IntPtr prevDpi = SetThreadDpiAwarenessContext(new IntPtr(-4));
                                    RECT wr;
                                    bool okRect = GetWindowRect(hwnd, out wr);
                                    if (prevDpi != IntPtr.Zero) SetThreadDpiAwarenessContext(prevDpi);
                                    if (okRect && (wr.Right - wr.Left) == fw && (wr.Bottom - wr.Top) == fh)
                                    {
                                        cx = screenLeft - wr.Left;
                                        cy = screenTop - wr.Top;
                                    }
                                    else
                                    {
                                        cx = Math.Max(0, (fw - width) / 2);
                                        cy = Math.Max(0, Math.Min(fh - height, cropY));
                                    }
                                }
                                else
                                {
                                    WriteStatus(StatusGeometryChanged);
                                    exitEvent.Set();
                                    return;
                                }

                                if (cx < 0 || cy < 0 || cx + width > fw || cy + height > fh)
                                {
                                    WriteStatus(StatusGeometryChanged);
                                    exitEvent.Set();
                                    return;
                                }

                                var box = new D3D11_BOX
                                {
                                    left = (uint)cx,
                                    top = (uint)cy,
                                    front = 0,
                                    right = (uint)(cx + width),
                                    bottom = (uint)(cy + height),
                                    back = 1
                                };
                                copySubresource(d3dCtx, stagingTex, 0, 0, 0, 0, srcTex, 0, ref box);

                                int mhr = mapFn(d3dCtx, stagingTex, 0, D3D11_MAP_READ, 0, out D3D11_MAPPED_SUBRESOURCE mapped);
                                if (mhr < 0) return;
                                try
                                {
                                    byte* dstSlot = basePtr + HeaderSize + nextSlot * frameBytes;
                                    int rowPitch = (int)mapped.RowPitch;
                                    int dstStride = width * 3;
                                    byte* srcBase = (byte*)mapped.pData;
                                    for (int y = 0; y < height; y++)
                                    {
                                        byte* s = srcBase + y * rowPitch;
                                        byte* d = dstSlot + y * dstStride;
                                        int x = 0;
                                        int limit4 = width - 3;
                                        for (; x < limit4; x += 4)
                                        {
                                            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
                                            d[3] = s[4]; d[4] = s[5]; d[5] = s[6];
                                            d[6] = s[8]; d[7] = s[9]; d[8] = s[10];
                                            d[9] = s[12]; d[10] = s[13]; d[11] = s[14];
                                            s += 16;
                                            d += 12;
                                        }
                                        for (; x < width; x++)
                                        {
                                            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
                                            s += 4;
                                            d += 3;
                                        }
                                    }
                                }
                                finally
                                {
                                    unmapFn(d3dCtx, stagingTex, 0);
                                }

                                QueryPerformanceCounter(out long qpcNow);
                                *(long*)(basePtr + 8) = qpcNow;
                                *(int*)(basePtr + 16) = nextSlot;
                                *(int*)(basePtr + 28) = StatusRunning;
                                seq++;
                                *(ulong*)(basePtr + 40) = seq;
                                Thread.MemoryBarrier();
                                *(ulong*)(basePtr + 0) = seq;
                                Thread.MemoryBarrier();
                                nextSlot ^= 1;
                                frameEvent.Set();
                            }
                            finally
                            {
                                if (srcTex != IntPtr.Zero) Marshal.Release(srcTex);
                                if (accessPtr != IntPtr.Zero) Marshal.Release(accessPtr);
                                if (surfAbi != IntPtr.Zero) Marshal.Release(surfAbi);
                            }
                        }
                        catch
                        {
                            WriteStatus(StatusError);
                            exitEvent.Set();
                        }
                    }
                };

                // Watch stdin EOF so parent exit always terminates host immediately
                var stdinWatcher = new Thread(() =>
                {
                    try
                    {
                        while (Console.ReadLine() is string line)
                        {
                            if (line.Trim().Equals("STOP", StringComparison.OrdinalIgnoreCase))
                                break;
                        }
                    }
                    catch { }
                    exitEvent.Set();
                }) { IsBackground = true };
                stdinWatcher.Start();

                session.StartCapture();
                Console.Out.WriteLine("READY");
                Console.Out.Flush();

                exitEvent.Wait();
                return 0;
            }
            catch (Exception ex)
            {
                WriteStatus(StatusError);
                Console.Error.WriteLine("ERR:" + ex.ToString());
                Console.Error.Flush();
                return 1;
            }
            finally
            {
                try { session?.Dispose(); } catch { }
                try { pool?.Dispose(); } catch { }
                if (stagingTex != IntPtr.Zero) Marshal.Release(stagingTex);
                if (d3dCtx != IntPtr.Zero) Marshal.Release(d3dCtx);
                if (d3dDevice != IntPtr.Zero) Marshal.Release(d3dDevice);
                if (basePtr != null) view.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }
    }
}
