"""截图契约：仅合成像素/替身Win32和WGC，不打开窗口、不发送输入。"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.core.capture import ScreenCapture
from src.core.wgc_capture import (ClientGeometry, WgcCapture, WgcUnavailable,
                                  GeometryChanged, WindowUnavailable, client_geometry)
from src.core.task_engine import BaseTask, TaskRunner


def geometry(hwnd=42, **changes):
    values=dict(hwnd=hwnd, process_id=7, surface_width=8, surface_height=6,
                left=2, top=1, width=4, height=3)
    values.update(changes)
    return ClientGeometry(**values)


class NativeStub:
    def __init__(self, **options):
        self.options=options
        self.control=Mock()
        self.frame_handler=None
        self.closed_handler=None

    def start_free_threaded(self):
        return self.control

    def emit(self, ticks=1_000_000_000, image=None, width=8, height=6):
        if image is None:image=np.arange(6*8*4,dtype=np.uint8).reshape(6,8,4)
        control=Mock()
        self.frame_handler(SimpleNamespace(timespan=ticks,frame_buffer=image,width=width,height=height),control)
        return image,control


class WgcContracts(unittest.TestCase):
    def setUp(self):
        self.now=[100.0]
        self.native=None
        def factory(**options):
            self.native=NativeStub(**options)
            return self.native
        self.factory=factory
        self.geometry=geometry()
        self.reader=Mock(side_effect=lambda hwnd:self.geometry)
        self.layer=WgcCapture(self.geometry,factory=factory,geometry_reader=self.reader,clock=lambda:self.now[0])
        self.addCleanup(self.layer.close)

    def test_exact_hwnd_not_name_or_desktop(self):
        self.assertEqual(self.native.options['window_hwnd'],42)
        self.assertIsNone(self.native.options['window_name'])
        self.assertIsNone(self.native.options['monitor_index'])
        self.assertIs(self.native.options['cursor_capture'],False)

    def test_client_crop_is_independent_contiguous_bgr_and_source_time(self):
        image,_=self.native.emit()
        expected=image[1:4,2:6,:3].copy()
        frame,timestamp=self.layer.read(0)
        self.assertEqual(frame.shape,(3,4,3))
        self.assertTrue(frame.flags.c_contiguous)
        self.assertTrue(frame.flags.owndata)
        self.assertEqual(timestamp,100.0)
        image[:]=0
        np.testing.assert_array_equal(frame,expected)

    def test_mailbox_keeps_only_latest_and_never_restamps_consumed_frame(self):
        self.native.emit()
        self.now[0]=100.02
        self.native.emit(1_000_100_000)
        self.native.emit(1_000_200_000)
        self.assertEqual(self.layer.read(0)[1],100.02)
        self.assertIsNone(self.layer.read(0)[0])
        self.assertIsNone(self.layer._latest)

    def test_duplicate_and_regressing_source_stamps_are_rejected(self):
        self.native.emit()
        self.layer.read(0)
        for ticks in (1_000_000_000,999_900_000):
            self.native.emit(ticks)
            self.assertIsNone(self.layer.read(0)[0])

    def test_invalid_source_time_does_not_become_callback_time(self):
        for ticks in (None,True,0,-1,1.1,2_000_000_000,990_000_000):
            self.native.emit(ticks)
            self.assertIsNone(self.layer.read(0)[0])
        self.native.emit()
        self.assertEqual(self.layer.read(0)[1],100.0)

    def test_unread_frame_becoming_stale_is_dropped(self):
        self.native.emit()
        self.now[0]=101
        self.assertIsNone(self.layer.read(0)[0])

    def test_copy_that_exceeds_age_budget_is_dropped(self):
        values=iter((100.0,101.0,101.0))
        self.layer._clock=lambda:next(values)
        self.native.emit()
        self.assertIsNone(self.layer.read(0)[0])

    def test_resize_and_surface_mismatch_require_rebuild(self):
        self.geometry=geometry(width=3)
        _,control=self.native.emit()
        with self.assertRaises(GeometryChanged):self.layer.read(0)
        control.stop.assert_called_once()

    def test_geometry_change_during_copy_is_rejected(self):
        self.reader.side_effect=[geometry(),geometry(screen_left=1)]
        self.native.emit()
        with self.assertRaises(GeometryChanged):self.layer.read(0)

    def test_invalid_native_buffer_stops_instead_of_publishing(self):
        self.native.emit(image=np.zeros((6,8,3),dtype=np.uint8))
        with self.assertRaises(WgcUnavailable):self.layer.read(0)

    def test_close_wakes_waiter_and_ignores_late_frame(self):
        waiting=threading.Event();result=[]
        def read():
            waiting.set()
            try:self.layer.read(5)
            except WgcUnavailable:result.append('closed')
        thread=threading.Thread(target=read);thread.start();waiting.wait(1)
        self.assertTrue(self.layer.close())
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result,['closed'])
        _,control=self.native.emit()
        control.stop.assert_called_once()
        self.assertIsNone(self.layer._latest)
        self.assertTrue(self.layer.close())
        self.native.control.stop.assert_called_once()

    def test_native_close_failure_is_not_reported_as_clean(self):
        self.native.control.stop.side_effect=RuntimeError('synthetic device failure')
        self.assertFalse(self.layer.close())
        self.assertFalse(self.layer.closed_cleanly)

    def test_native_close_wait_is_bounded_and_does_not_spawn_repeated_threads(self):
        release=threading.Event()
        self.addCleanup(release.set)
        self.native.control.stop.side_effect=lambda:release.wait(1)
        started=time.monotonic()
        self.assertFalse(self.layer.close(.01))
        self.assertLess(time.monotonic()-started,.3)
        worker=self.layer._stop_thread
        self.assertFalse(self.layer.close(0))
        self.assertIs(self.layer._stop_thread,worker)
        release.set()
        self.assertTrue(self.layer.close(.5))

    def test_read_timeout_is_bounded_without_gdi_or_stale_success(self):
        started=time.monotonic()
        self.assertIsNone(self.layer.read(.02)[0])
        self.assertLess(time.monotonic()-started,.3)
        self.assertGreaterEqual(time.monotonic()-started,.015)

    def test_native_session_closed_is_visible(self):
        self.native.closed_handler()
        with self.assertRaisesRegex(WgcUnavailable,'会话已结束'):self.layer.read(0)

    def test_bad_geometry_is_rejected_before_native_factory(self):
        factory=Mock()
        with self.assertRaises(GeometryChanged):WgcCapture(geometry(left=-1),factory=factory)
        factory.assert_not_called()


class FacadeContracts(unittest.TestCase):
    def setUp(self):
        self.iconic=patch('src.core.capture.win32gui.IsIconic',return_value=False)
        self.iconic.start();self.addCleanup(self.iconic.stop)
        self.geometry=geometry()
        self.sessions=[]
        def factory(value):
            session=Mock(closing=False)
            session.read.side_effect=lambda:(np.zeros((3,4,3),dtype=np.uint8),time.perf_counter()-.01)
            session.close.return_value=True
            self.sessions.append(session)
            return session
        self.factory=Mock(side_effect=factory)
        self.capture=ScreenCapture(42,wgc_factory=self.factory,geometry_reader=lambda hwnd:self.geometry,backend='auto')
        self.capture.ensure_hwnd=Mock(side_effect=lambda:self.capture.hwnd)
        self.addCleanup(self.capture.close)
        def gdi():
            self.capture.backend_name='GDI/PrintWindow'
            return np.zeros((3,4,3),dtype=np.uint8),time.perf_counter()
        self.gdi=patch.object(self.capture,'_capture_gdi_frame',side_effect=gdi)
        self.gdi_mock=self.gdi.start();self.addCleanup(self.gdi.stop)

    def test_explicit_auto_starts_wgc_lazily_and_preserves_metadata(self):
        self.factory.assert_not_called()
        frame,timestamp=self.capture.capture_frame()
        self.assertEqual(self.capture.backend_name,'WGC')
        self.assertEqual(self.capture.timestamp_for_frame(frame),timestamp)
        self.capture.capture_frame()
        self.assertEqual(self.factory.call_count,1)
        self.gdi_mock.assert_not_called()

    def test_auto_fallback_is_visible_and_not_retried_each_poll(self):
        self.factory.side_effect=ImportError('synthetic unavailable')
        self.capture.capture_frame();self.capture.capture_frame()
        self.assertEqual(self.factory.call_count,1)
        self.assertEqual(self.gdi_mock.call_count,2)
        status=self.capture.status()
        self.assertEqual(status['active'],'GDI/PrintWindow')
        self.assertIn('synthetic unavailable',status['last_error'])

    def test_strict_wgc_does_not_silently_fallback(self):
        self.capture.requested_backend='wgc'
        self.factory.side_effect=RuntimeError('synthetic failure')
        self.assertIsNone(self.capture.capture_frame()[0])
        self.assertIsNone(self.capture.capture_frame()[0])
        self.gdi_mock.assert_not_called()
        self.assertEqual(self.factory.call_count,1)

    def test_explicit_gdi_never_initializes_wgc(self):
        self.capture.requested_backend='gdi'
        self.capture.capture_frame()
        self.factory.assert_not_called()
        self.gdi_mock.assert_called_once()

    def test_no_window_or_minimized_does_not_fallback_to_desktop(self):
        for hwnd,iconic in ((0,False),(42,True)):
            self.capture.hwnd=hwnd
            with patch('src.core.capture.win32gui.IsIconic',return_value=iconic):
                self.assertIsNone(self.capture.capture_frame()[0])
        self.factory.assert_not_called();self.gdi_mock.assert_not_called()

    def test_geometry_change_releases_previous_session(self):
        self.capture.capture_frame()
        old=self.sessions[0]
        self.geometry=geometry(width=3)
        self.capture.capture_frame()
        old.close.assert_called_once()
        self.assertEqual(self.factory.call_count,2)

    def test_hwnd_change_rebinds_only_after_close(self):
        self.capture.capture_frame();old=self.sessions[0]
        self.capture.hwnd=84;self.geometry=geometry(84)
        self.capture.capture_frame()
        old.close.assert_called_once()
        self.assertEqual(self.factory.call_args.args[0].hwnd,84)

    def test_process_reusing_hwnd_cannot_continue_capture(self):
        self.capture.capture_frame()
        self.geometry=geometry(process_id=8)
        self.assertIsNone(self.capture.capture_frame()[0])
        self.assertEqual(self.capture.hwnd,0)
        self.assertEqual(self.factory.call_count,1)
        self.gdi_mock.assert_not_called()

    def test_no_frame_is_not_a_reason_to_fallback_or_return_last(self):
        self.capture.capture_frame()
        self.sessions[0].read.return_value=(None,100)
        self.sessions[0].read.side_effect=None
        self.assertIsNone(self.capture.capture_frame()[0])
        self.gdi_mock.assert_not_called()

    def test_geometry_or_window_transient_error_does_not_trigger_gdi(self):
        for error in (GeometryChanged('resize'),WindowUnavailable('minimized')):
            self.capture._geometry_reader=Mock(side_effect=error)
            self.assertIsNone(self.capture.capture_frame()[0])
        self.gdi_mock.assert_not_called()

    def test_close_failure_prevents_duplicate_session_or_fallback(self):
        self.capture.capture_frame();session=self.sessions[0]
        session.close.return_value=False;session.closing=True
        self.assertFalse(self.capture.close())
        self.assertIsNone(self.capture.capture_frame()[0])
        self.assertEqual(self.factory.call_count,1)
        self.gdi_mock.assert_not_called()
        session.close.return_value=True
        self.assertTrue(self.capture.close())

    def test_client_change_while_waiting_cannot_publish_old_viewport(self):
        self.capture.capture_frame()
        def read():
            self.geometry=geometry(width=3)
            return np.zeros((3,4,3),dtype=np.uint8),time.perf_counter()
        self.sessions[0].read.side_effect=read
        self.assertIsNone(self.capture.capture_frame()[0])
        self.gdi_mock.assert_not_called()

    def test_close_resets_retry_state_for_next_run(self):
        self.factory.side_effect=ImportError('unavailable')
        self.capture.capture_frame();self.capture.close()
        self.capture.capture_frame()
        self.assertEqual(self.factory.call_count,2)

    def test_invalid_backend_is_explicit_and_environment_is_supported(self):
        for invalid in ('desktop', '', True, 1, [], {}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ScreenCapture(backend=invalid)
        for backend in ('auto', 'wgc', 'gdi', 'bitblt'):
            with patch.dict(os.environ, {'SKIBO_CAPTURE_BACKEND': backend.upper()}):
                self.assertEqual(ScreenCapture().requested_backend, backend)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ScreenCapture().requested_backend, 'bitblt')
        with patch.dict(os.environ, {'SKIBO_CAPTURE_BACKEND': 'bitblt'}):
            for backend in ('auto', 'wgc', 'gdi'):
                self.assertEqual(ScreenCapture(backend=backend).requested_backend, backend)

    def test_default_bitblt_never_uses_wgc(self):
        with patch.dict(os.environ, {}, clear=True):
            capture = ScreenCapture(42, wgc_factory=self.factory)
        with patch.object(capture, 'ensure_hwnd', return_value=42), \
             patch.object(capture, '_capture_gdi_frame') as gdi:
            capture.capture_frame()
        self.factory.assert_not_called()
        gdi.assert_called_once()

    def test_sampler_accepts_explicit_bitblt_without_changing_default(self):
        from tools.sample_egg_frames import parser
        arguments=parser()
        args=arguments.parse_args(['--real','--auto-window','--backend','bitblt'])
        self.assertEqual(args.backend,'bitblt')
        self.assertTrue(args.real);self.assertTrue(args.auto_window)
        self.assertEqual(arguments.parse_args([]).backend,'wgc')


class PhysicalGeometryContracts(unittest.TestCase):
    def test_physical_client_crop_and_dpi_context_restored(self):
        awareness=Mock(side_effect=[1234,5678])
        def bounds(hwnd,kind,pointer,size):
            value=ctypes.cast(pointer,ctypes.POINTER(ctypes.wintypes.RECT)).contents
            value.left=100;value.top=200;value.right=108;value.bottom=206
            return 0
        dll=SimpleNamespace(user32=SimpleNamespace(SetThreadDpiAwarenessContext=awareness),
                            dwmapi=SimpleNamespace(DwmGetWindowAttribute=Mock(side_effect=bounds)))
        with patch('ctypes.windll',dll), patch('win32gui.IsWindow',return_value=True), \
             patch('win32gui.IsIconic',return_value=False),patch('win32gui.GetClientRect',return_value=(0,0,4,3)), \
             patch('win32gui.ClientToScreen',return_value=(102,201)), \
             patch('win32process.GetWindowThreadProcessId',return_value=(1,7)):
            self.assertEqual(client_geometry(42),geometry(screen_left=102,screen_top=201))
            self.assertEqual(awareness.call_args.args,(1234,))

    def test_dwm_failure_still_restores_thread_context(self):
        awareness=Mock(return_value=1234)
        dll=SimpleNamespace(user32=SimpleNamespace(SetThreadDpiAwarenessContext=awareness),
                            dwmapi=SimpleNamespace(DwmGetWindowAttribute=Mock(return_value=-1)))
        with patch('ctypes.windll',dll), patch('win32gui.IsWindow',return_value=True), \
             patch('win32gui.IsIconic',return_value=False):
            with self.assertRaises(WgcUnavailable):client_geometry(42)
        self.assertEqual(awareness.call_args.args,(1234,))


class CaptureLifetimeContracts(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.capture=Mock()
        self.capture.close.return_value=True
        self.task=BaseTask(data_root=Path(directory.name),capture=self.capture)
        self.runner=TaskRunner(self.task)
        self.addCleanup(self.runner.stop)

    def test_natural_task_finish_closes_capture_without_creating_input(self):
        self.task.run=lambda:None
        self.assertTrue(self.runner.start())
        self.runner.thread.join(1)
        self.capture.close.assert_called_once()
        self.assertIsNone(self.task._interaction)

    def test_idle_stop_does_not_initialize_missing_capture(self):
        self.task._capture=None
        with patch('src.core.task_engine.get_screen_capture',side_effect=AssertionError('must remain lazy')):
            self.assertTrue(self.runner.stop())
        self.assertIsNone(self.task._capture)

    def test_cleanup_failure_blocks_restart_until_confirmed(self):
        self.capture.close.return_value=False
        self.assertFalse(self.runner.stop())
        self.assertFalse(self.runner.start())
        self.capture.close.return_value=True
        self.task.run=lambda:None
        self.assertTrue(self.runner.start())
        self.runner.thread.join(1)

    def test_stop_closes_under_lifecycle_lock_before_a_new_start(self):
        owned = []
        self.capture.close.side_effect = lambda: owned.append(self.runner._lock._is_owned()) or True
        self.assertTrue(self.runner.stop())
        self.assertEqual(owned, [True])
        self.capture.close.side_effect = None

    def test_late_stop_does_not_close_another_runs_capture(self):
        previous = Mock()
        previous.is_alive.return_value = False
        replacement = Mock()
        replacement.is_alive.return_value = False
        self.runner.thread = previous
        # 模拟旧stop锁外释放输入时，另一轮已获得生命周期锁。
        def newer_run():
            self.runner.thread = replacement
            return True
        with patch.object(self.runner, '_release_inputs', side_effect=newer_run):
            self.assertFalse(self.runner.stop())
        self.assertIs(self.runner.thread, replacement)
        self.capture.close.assert_not_called()
        self.runner.thread = None

    def test_frame_diagnostics_flow_through_existing_task_info(self):
        self.capture.capture_frame.return_value=(np.zeros((3,4,3),np.uint8),100.0)
        self.capture.status.return_value={'active':'WGC','read_ms':1.2,'last_error':''}
        frame=self.task.next_frame()
        self.assertEqual(frame.shape,(3,4,3))
        self.assertEqual(self.task.info['截图后端'],'WGC')
        self.assertEqual(self.task.info['截图等待(ms)'],1.2)
        self.assertEqual(self.task.info['截图回退原因'],'无')


class TaskCaptureSelectionContracts(unittest.TestCase):
    def setUp(self):
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.task = SpecialKiboScanTask(metadata_only=True, data_root=Path(directory))
        self.task.metadata_only = False
        self.task.config = {}
        self.sessions = []

        def factory(*, backend):
            capture = SimpleNamespace(requested_backend=backend, close=Mock(return_value=True),
                capture_frame=Mock(side_effect=lambda: (np.zeros((3, 4, 3), np.uint8), time.perf_counter())))
            self.sessions.append(capture)
            return capture

        self.factory = self.enterContext(patch(
            'src.tasks.onetime.special_kibo_scan_task.ScreenCapture', side_effect=factory))
        self.global_factory = self.enterContext(patch(
            'src.core.task_engine.get_screen_capture', side_effect=AssertionError('不得修改全局截图单例')))
        self.enterContext(patch('src.core.task_engine.NativeInteraction',
                                side_effect=AssertionError('不得创建真实输入')))
        self.runner = TaskRunner(self.task)
        self.addCleanup(self.runner.stop)
        self.task.run = lambda: (self.task.next_frame(), self.task.next_frame())

    def run_once(self):
        self.assertTrue(self.runner.start(), self.runner.cleanup_error)
        self.runner.thread.join(1)
        self.assertFalse(self.runner.thread.is_alive())

    def test_metadata_schema_merges_missing_key_and_preserves_saved_value_without_writes(self):
        from skibo.server.api import Api
        from skibo.server.mock_runtime import MockRuntime
        from src.autopilot import BACKGROUND_CONFIG_KEY
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        path = self.task.data_root / 'configs' / 'SpecialKiboScanTask.json'
        path.parent.mkdir(parents=True)
        runtime = MockRuntime(self.task.data_root)
        self.addCleanup(runtime.shutdown)
        for saved, expected in (({}, 'bitblt'), ({'截图后端': 'wgc'}, 'wgc')):
            path.write_text(json.dumps(saved), encoding='utf-8')
            before = (path.read_bytes(), path.stat().st_mtime_ns)
            task = SpecialKiboScanTask(metadata_only=True, data_root=self.task.data_root)
            task.after_init()
            api = Api(runtime, self.task.data_root, readonly=True)
            api._meta_task = task
            api._meta_ready.set()
            items = {item['key']: item for category in api.config_schema()['categories']
                     for item in category['items']}
            item = items['截图后端']
            self.assertEqual((item['type'], item['default'], item['value']), ('drop_down', 'bitblt', expected))
            self.assertEqual(item['options'], ['bitblt', 'wgc'])
            self.assertEqual(item['option_labels'], {'bitblt': 'BitBlt（默认）', 'wgc': 'WGC'})
            self.assertIn('停止后修改', item['desc'])
            self.assertIn('后台运行固定使用WGC', item['desc'])
            self.assertIn('固定镜头', items[BACKGROUND_CONFIG_KEY]['desc'])
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
            self.assertIsNone(task._capture)
            self.assertIsNone(task._interaction)
            self.factory.assert_not_called()

    def test_default_is_task_owned_lazy_and_created_once_per_run(self):
        self.task.prepare_capture()
        self.factory.assert_not_called()
        self.run_once()
        self.assertEqual([item.requested_backend for item in self.sessions], ['bitblt'])
        self.assertEqual(self.sessions[0].capture_frame.call_count, 2)
        self.assertIs(self.task._capture, self.sessions[0])
        self.sessions[0].close.assert_called_once_with()
        self.global_factory.assert_not_called()
        self.assertIsNone(self.task._interaction)

    def test_stop_switch_and_next_run_rebuild_only_after_confirmed_close(self):
        self.run_once()
        old = self.task._capture
        self.assertTrue(self.runner.stop())
        self.task.config['截图后端'] = 'wgc'
        self.assertIs(self.task._capture, old)
        self.run_once()
        self.assertEqual([item.requested_backend for item in self.sessions], ['bitblt', 'wgc'])
        self.assertGreaterEqual(old.close.call_count, 2)
        self.assertIsNot(self.task._capture, old)
        self.assertEqual(self.task._capture.capture_frame.call_count, 2)

    def test_environment_overrides_config_and_is_frozen_before_first_frame(self):
        self.task.config['截图后端'] = 'bitblt'
        with patch.dict(os.environ, {'SKIBO_CAPTURE_BACKEND': 'WGC'}):
            self.task.prepare_capture()
        self.task.config['截图后端'] = 'invalid-late-edit'
        self.assertEqual(self.task.capture.requested_backend, 'wgc')
        self.task.next_frame()
        self.assertEqual(self.factory.call_count, 1)
        # 清除环境覆盖后，下一轮读取保存设置。
        self.task.config['截图后端'] = 'bitblt'
        self.run_once()
        self.assertEqual([item.requested_backend for item in self.sessions], ['wgc', 'bitblt'])
        for value in ('auto', 'gdi'):
            with patch.dict(os.environ, {'SKIBO_CAPTURE_BACKEND': value}):
                self.run_once()
            self.assertEqual(self.task._capture.requested_backend, value)

    def test_invalid_config_or_environment_cannot_create_capture_or_start_worker(self):
        run = self.task.run = Mock()
        for value in (None, True, 0, [], {}, '', 'auto', 'gdi', 'WGC', ' wgc'):
            with self.subTest(value=value):
                self.task.config['截图后端'] = value
                self.assertFalse(self.runner.start())
                self.assertIn('截图后端', self.runner.cleanup_error)
        self.task.config['截图后端'] = 'wgc'
        with patch.dict(os.environ, {'SKIBO_CAPTURE_BACKEND': 'invalid'}):
            self.assertFalse(self.runner.start())
        self.factory.assert_not_called()
        run.assert_not_called()
        self.assertFalse(self.task.enabled)
        self.assertIsNone(self.runner.thread)

    def test_injected_capture_is_preserved_for_constructor_and_setter(self):
        injected = SimpleNamespace(close=Mock(return_value=True),
            capture_frame=Mock(side_effect=lambda: (np.zeros((3, 4, 3), np.uint8), time.perf_counter())))
        self.task.capture = injected
        self.task.config['截图后端'] = 'wgc'
        self.run_once()
        self.assertIs(self.task.capture, injected)
        self.assertEqual(injected.capture_frame.call_count, 2)
        self.factory.assert_not_called()
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        task = SpecialKiboScanTask(metadata_only=True, data_root=self.task.data_root, capture=injected)
        task.metadata_only = False
        task.prepare_capture()
        self.assertIs(task.capture, injected)
        self.factory.assert_not_called()

    def test_no_reconfiguration_during_running_pause_or_resume(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def run():
            self.task.next_frame()
            entered.set()
            release.wait(2)
        self.task.run = run
        try:
            self.assertTrue(self.runner.start())
            self.assertTrue(entered.wait(1))
            original = self.task.capture
            self.task.config['截图后端'] = 'wgc'
            self.assertFalse(self.runner.start())
            with self.assertRaisesRegex(RuntimeError, '运行或暂停'):
                self.task.prepare_capture()
            self.assertTrue(self.runner.pause())
            with self.assertRaisesRegex(RuntimeError, '运行或暂停'):
                self.task.prepare_capture()
            self.assertTrue(self.runner.start())  # 已暂停的启动请求只恢复原运行。
            self.assertIs(self.task.capture, original)
            self.assertEqual(original.requested_backend, 'bitblt')
            original.close.assert_not_called()
            self.assertEqual(self.factory.call_count, 1)
        finally:
            release.set()
            self.runner.thread.join(1)
        self.run_once()
        self.assertEqual(self.task.capture.requested_backend, 'wgc')

    def test_failed_or_exceptional_close_retains_instance_and_blocks_rebuild(self):
        self.run_once()
        old = self.task.capture
        self.task.config['截图后端'] = 'wgc'
        for failure in (False, RuntimeError('模拟关闭失败')):
            with self.subTest(failure=failure):
                old.close.side_effect = failure if isinstance(failure, Exception) else None
                old.close.return_value = False
                self.assertFalse(self.runner.start())
                self.assertIs(self.task._capture, old)
                self.assertIs(self.task._foreground_capture, old)
                self.assertEqual(self.factory.call_count, 1)
        # 停止时的未确认关闭也不能绕过执行器的重试门。
        old.close.side_effect = None
        self.assertFalse(self.runner.stop())
        self.assertFalse(self.runner.start())
        self.assertEqual(self.factory.call_count, 1)
        old.close.return_value = True
        self.run_once()
        self.assertEqual(self.task.capture.requested_backend, 'wgc')

    def test_background_ignores_selection_and_environment_then_restores_foreground(self):
        from src.autopilot import BACKGROUND_CONFIG_KEY
        from src.interaction.background_runtime import BoundBackgroundCapture, install_background, close_background
        self.run_once()
        original = self.task.capture
        self.task.config.update({BACKGROUND_CONFIG_KEY: True, '截图后端': 'bitblt'})
        interaction = SimpleNamespace(hwnd=42, release_all=Mock(return_value=True),
                                      status=Mock(return_value={}))
        with patch.dict(os.environ, {'SKIBO_CAPTURE_BACKEND': 'invalid-for-foreground'}), \
             patch('src.interaction.background_runtime.BackgroundInteraction', return_value=interaction), \
             patch.object(self.task, 'get_game_hwnd', return_value=42):
            self.task.prepare_capture()
            self.assertEqual(self.task._capture_backend_snapshot, 'wgc')
            install_background(self.task)
            bound = self.task.capture
            self.assertIsInstance(bound, BoundBackgroundCapture)
            self.assertEqual(bound.requested_backend, 'wgc')
            self.assertTrue(close_background(self.task))
        self.assertIs(self.task.capture, original)
        self.task.config[BACKGROUND_CONFIG_KEY] = False
        self.run_once()
        self.assertEqual(self.task.capture.requested_backend, 'bitblt')
        self.assertIsNot(self.task.capture, original)

    def test_unconfirmed_background_cleanup_blocks_foreground_restart(self):
        from src.interaction.background_runtime import close_background
        self.task._background_interaction = object()
        with patch('src.interaction.background_runtime.close_background', return_value=False) as cleanup:
            self.assertFalse(self.runner.start())
            cleanup.assert_called_once_with(self.task)
        self.factory.assert_not_called()
        self.assertIn('后台输入或截图清理未确认', self.runner.cleanup_error)
        self.task._background_interaction = None


class GdiCompatibilityContracts(unittest.TestCase):
    def test_printwindow_and_bitblt_paths_keep_bgr_metadata_and_release_resources(self):
        for backend,success in (('gdi',True),('gdi',False),('bitblt',True)):
            with self.subTest(backend=backend,printwindow=success):
                factory=Mock();reader=Mock()
                capture=ScreenCapture(42,backend=backend,wgc_factory=factory,geometry_reader=reader)
                capture.ensure_hwnd=Mock(return_value=42)
                mfc=Mock();memory=Mock();bitmap=Mock()
                mfc.CreateCompatibleDC.return_value=memory
                bitmap.GetBitmapBits.return_value=bytes(range(4*3*4))
                api=SimpleNamespace(user32=SimpleNamespace(PrintWindow=Mock(return_value=int(success))))
                with patch('src.core.capture.win32gui.IsIconic',return_value=False), \
                     patch('src.core.capture.win32gui.GetClientRect',return_value=(0,0,4,3)), \
                     patch('src.core.capture.win32gui.GetDC',return_value=123), \
                     patch('src.core.capture.win32ui.CreateDCFromHandle',return_value=mfc), \
                     patch('src.core.capture.win32ui.CreateBitmap',return_value=bitmap), \
                     patch('src.core.capture.win32gui.DeleteObject') as delete, \
                     patch('src.core.capture.win32gui.ReleaseDC') as release,patch('ctypes.windll',api):
                    frame,timestamp=capture.capture_frame()
                self.assertEqual(frame.shape,(3,4,3))
                self.assertEqual(capture.timestamp_for_frame(frame),timestamp)
                np.testing.assert_array_equal(frame[0,0],[0,1,2])
                uses_printwindow=backend=='gdi' and success
                self.assertEqual(capture.status()['active'],'GDI/PrintWindow' if uses_printwindow else 'GDI/BitBlt')
                self.assertEqual(capture.status()['requested'],backend)
                self.assertEqual(memory.BitBlt.call_count,0 if uses_printwindow else 1)
                self.assertEqual(api.user32.PrintWindow.call_count,0 if backend=='bitblt' else 1)
                factory.assert_not_called();reader.assert_not_called()
                memory.DeleteDC.assert_called_once();mfc.DeleteDC.assert_called_once()
                delete.assert_called_once();release.assert_called_once_with(42,123)
                self.assertTrue(capture.close())
                self.assertEqual(capture.get_last_frame(),(None,0.0))
                self.assertEqual(capture.status()['active'],'未启动')

    def test_failed_gdi_copy_does_not_leak_handles_or_publish(self):
        for backend,failed_operation in (('gdi','GetBitmapBits'),('bitblt','GetBitmapBits'),('bitblt','BitBlt')):
            with self.subTest(backend=backend,failed_operation=failed_operation):
                factory=Mock();reader=Mock()
                capture=ScreenCapture(42,backend=backend,wgc_factory=factory,geometry_reader=reader)
                capture.ensure_hwnd=Mock(return_value=42)
                mfc=Mock();memory=Mock();bitmap=Mock();mfc.CreateCompatibleDC.return_value=memory
                target=memory if failed_operation=='BitBlt' else bitmap
                getattr(target,failed_operation).side_effect=RuntimeError('synthetic read failure')
                api=SimpleNamespace(user32=SimpleNamespace(PrintWindow=Mock(return_value=1)))
                with patch('src.core.capture.win32gui.IsIconic',return_value=False), \
                     patch('src.core.capture.win32gui.GetClientRect',return_value=(0,0,4,3)), \
                     patch('src.core.capture.win32gui.GetDC',return_value=123), \
                     patch('src.core.capture.win32ui.CreateDCFromHandle',return_value=mfc), \
                     patch('src.core.capture.win32ui.CreateBitmap',return_value=bitmap), \
                     patch('src.core.capture.win32gui.DeleteObject') as delete, \
                     patch('src.core.capture.win32gui.ReleaseDC') as release,patch('ctypes.windll',api):
                    self.assertIsNone(capture.capture_frame()[0])
                self.assertEqual(capture.get_last_frame(),(None,0.0))
                self.assertEqual(capture.status()['active'],'GDI/BitBlt' if backend=='bitblt' else 'GDI/PrintWindow')
                self.assertEqual(api.user32.PrintWindow.call_count,0 if backend=='bitblt' else 1)
                if failed_operation=='BitBlt':bitmap.GetBitmapBits.assert_not_called()
                factory.assert_not_called();reader.assert_not_called()
                memory.DeleteDC.assert_called_once();mfc.DeleteDC.assert_called_once()
                delete.assert_called_once();release.assert_called_once_with(42,123)


class CapturePackagingContracts(unittest.TestCase):
    def test_exact_wheel_api_and_license_are_inspected_without_importing_native_module(self):
        from importlib import metadata
        import ast
        distribution=metadata.distribution('windows-capture')
        self.assertEqual(distribution.version,'2.0.1')
        self.assertEqual(distribution.metadata['License-Expression'],'MIT')
        license=distribution.read_text('licenses/LICENCE')
        self.assertIn('MIT License',license)
        path=distribution.locate_file('windows_capture/__init__.py')
        tree=ast.parse(path.read_text(encoding='utf-8'))
        capture=next(item for item in tree.body if isinstance(item,ast.ClassDef) and item.name=='WindowsCapture')
        constructor=next(item for item in capture.body if isinstance(item,ast.FunctionDef) and item.name=='__init__')
        self.assertIn('window_hwnd',[item.arg for item in constructor.args.args])
        self.assertTrue(any(isinstance(item,ast.FunctionDef) and item.name=='start_free_threaded' for item in capture.body))

    def test_frozen_spec_collects_native_extension_and_dependencies_remain_exact(self):
        root=Path(__file__).resolve().parents[1]
        spec=(root/'packaging/desktop.spec').read_text(encoding='utf-8')
        self.assertIn("'windows_capture.windows_capture'",spec)
        self.assertIn('windows-capture==2.0.1',(root/'pyproject.toml').read_text(encoding='utf-8'))
        self.assertIn('windows-capture==2.0.1',(root/'requirements.txt').read_text(encoding='utf-8'))
