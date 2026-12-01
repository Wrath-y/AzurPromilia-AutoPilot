"""拆出的窗口前台控制、发现记录与报告落盘：离线替身，不连游戏、不发真实输入。"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.interaction import foreground
from src.map import patrol_report
from src.map.discovery_journal import DiscoveryJournal
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class ForegroundTests(unittest.TestCase):
    def fake_window(self, succeed_after):
        """模拟前台锁：第 ``succeed_after`` 次 SetForegroundWindow 起才生效。"""
        state = SimpleNamespace(foreground=1, calls=0)

        def set_foreground(hwnd):
            state.calls += 1
            if state.calls >= succeed_after:
                state.foreground = hwnd
        return state, set_foreground

    def run_force(self, succeed_after, bring=None):
        state, set_foreground = self.fake_window(succeed_after)
        sleeps = []
        with patch.object(foreground.win32gui, 'GetForegroundWindow', lambda: state.foreground), \
             patch.object(foreground.win32gui, 'SetForegroundWindow', set_foreground), \
             patch.object(foreground.win32gui, 'BringWindowToTop', lambda hwnd: None), \
             patch.object(foreground.win32gui, 'SetWindowPos', lambda *a: setattr(state, 'foreground', a[0])), \
             patch.object(foreground.win32api, 'keybd_event') as keys, \
             patch.object(foreground.win32process, 'GetWindowThreadProcessId', lambda hwnd: (0, 0)):
            result = foreground.force_foreground(42, bring_to_front=bring, sleep=sleeps.append)
        return result, state, sleeps, keys

    def test_already_foreground_sends_nothing(self):
        with patch.object(foreground.win32gui, 'GetForegroundWindow', lambda: 42), \
             patch.object(foreground.win32api, 'keybd_event') as keys:
            self.assertTrue(foreground.force_foreground(42, sleep=Mock()))
        keys.assert_not_called()

    def test_alt_unlock_step_succeeds_and_stops_escalating(self):
        result, state, sleeps, keys = self.run_force(succeed_after=1)
        self.assertTrue(result)
        self.assertEqual(keys.call_count, 2)  # ALT 按下 + 抬起
        self.assertEqual(sleeps, [foreground.SETTLE_SECONDS])

    def test_falls_through_to_topmost_flip(self):
        bring = Mock()
        result, state, sleeps, _keys = self.run_force(succeed_after=99, bring=bring)
        self.assertTrue(result)
        bring.assert_called_once_with()
        self.assertEqual(len(sleeps), 4)  # 框架拉前、ALT、AttachThreadInput、TOPMOST 各验一次

    def test_task_wrapper_passes_framework_bring_and_task_sleep(self):
        bring, sleep = Mock(), Mock()
        task = SimpleNamespace(config={}, executor=SimpleNamespace(device_manager=SimpleNamespace(
            hwnd_window=SimpleNamespace(bring_to_front=bring))), sleep=sleep)
        with patch('src.interaction.foreground.force_foreground', return_value=True) as force:
            self.assertTrue(SpecialKiboScanTask._force_foreground(task, 42))
        force.assert_called_once_with(42, bring_to_front=bring, sleep=sleep)
        # 自研 TaskRunner 没有 device_manager：不报错，直接走后续绕法。
        with patch('src.interaction.foreground.force_foreground', return_value=False) as force:
            SpecialKiboScanTask._force_foreground(SimpleNamespace(config={}, executor=object(), sleep=sleep), 42)
        force.assert_called_once_with(42, bring_to_front=None, sleep=sleep)


class Icon(SimpleNamespace):
    pass


class FakeSightings:
    def __init__(self, path):
        self.path = path
        self.records = []
        self.flushes = 0

    def observe(self, icons, frame, **kwargs):
        record = dict(id=f'r{len(self.records)}', last_seen=kwargs['timestamp'], coordinate_anchor=None,
                      pose_verified=kwargs['pose_verified'])
        self.records.append(record)
        return [record['id']]

    def flush(self):
        self.flushes += 1


class DiscoveryJournalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = [100.]
        self.clock = SimpleNamespace(perf_counter=lambda: self.now[0], time=lambda: 1000.+self.now[0])
        self.log, self.ocr, self.show = Mock(), Mock(return_value=[]), Mock()
        self.report = {}
        self.journal = DiscoveryJournal(
            detector=SimpleNamespace(detect=lambda *_a, **_kw: []),
            sightings=FakeSightings(self.root / 'special_icons/sightings.json'),
            egg_path=self.root / 'eggs.json', map_id='felis', units_per_meter=3.275, radius_m=60.,
            report=self.report, log=self.log, ocr=self.ocr, show_count=self.show, clock=self.clock)
        self.frame = np.zeros((1080, 1920, 3), np.uint8)

    def detectors(self, specials=(), eggs=(), world=()):
        return [patch('src.image.minimap_special_icon.detect_special_minimap', return_value=list(specials)),
                patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=list(eggs)),
                patch('src.image.minimap_special_icon.can_exclude_special_minimap', return_value=False),
                patch('src.image.minimap_special_icon.detect_world_marker', return_value=list(world)),
                patch('src.image.minimap_special_icon.detect_egg_world', return_value=[])]

    def capture(self, specials=(), eggs=(), world=(), **kwargs):
        patches = self.detectors(specials, eggs, world)
        for item in patches:
            item.start()
        try:
            self.journal.capture(self.frame, **kwargs)
        finally:
            for item in patches:
                item.stop()

    def test_throttles_unforced_capture_and_rejects_non_color_frames(self):
        self.capture(force=True)
        self.capture()  # 0.35 秒内的非 force 调用不识别
        self.assertEqual(self.report['recognition_timing']['frames'], 1)
        self.journal.capture(np.zeros((4, 4), np.uint8), force=True)
        self.assertEqual(self.report['recognition_timing']['frames'], 1)

    def test_pose_is_anchor_only_when_frame_is_fresh(self):
        icon = Icon(center=(100., 100.))
        self.capture([icon], force=True, pose=(1., 2.), pose_verified=True, frame_stamp=99.9)
        self.capture([icon], force=True, pose=(1., 2.), pose_verified=True, frame_stamp=99.)
        self.assertEqual([r['pose_verified'] for r in self.journal.sightings.records], [True, False])

    def test_duplicate_icons_within_six_pixels_are_merged(self):
        self.journal.detector = SimpleNamespace(detect=lambda *_a, **_kw: [Icon(center=(103., 100.))])
        self.capture([Icon(center=(100., 100.))], force=True)
        self.assertEqual(len(self.journal._pending[0][0]), 1)

    def test_flush_notifies_writes_and_updates_count_once(self):
        icon = Icon(center=(100., 100.))
        self.capture([icon], world=[object()], force=True)
        self.assertTrue(self.report['world_marker_confirmed'])
        self.journal.flush()
        self.journal.flush()
        messages = [call.args[0] for call in self.log.call_args_list]
        self.assertEqual(sum('特殊奇波图标发现 [r0]' in m for m in messages), 1)
        self.assertEqual(sum('3D 浮标确认' in m for m in messages), 1)
        self.show.assert_called_once_with(1, self.journal.sightings.path)
        self.assertIs(self.report['special_discoveries'], self.journal.sightings.records)
        self.ocr.assert_called_once()  # 单个新图标才跑一次 OCR 距离复核

    def test_eggs_are_written_atomically_with_evidence(self):
        record = {'image': 'egg_evidence/e0.png', 'coordinate_anchor': None}
        with patch('src.map.special_kibo_sightings.observe_egg_sightings',
                   side_effect=lambda store, *a, **k: (store.append(record), [record])[1]):
            self.capture(eggs=[Icon(center=(5., 5.))], force=True)
        self.journal.flush_eggs()
        saved = json.loads((self.root / 'eggs.json').read_text(encoding='utf-8'))
        self.assertEqual((saved['map_id'], saved['eggs']), ('felis', [record]))
        self.assertTrue((self.root / 'egg_evidence/e0.png').is_file())
        self.assertFalse((self.root / 'eggs.tmp').exists())
        self.assertEqual(self.journal._egg_pending_evidence, [])

    def test_failed_egg_write_is_deferred_not_raised(self):
        self.journal._egg_dirty = True
        self.journal._egg_pending_evidence = [('egg_evidence/e0.png', self.frame)]
        with patch('src.map.discovery_journal.cv2.imwrite', return_value=False):
            self.journal.flush_eggs()
        self.assertTrue(self.journal._egg_dirty)
        self.assertIn('egg store write deferred', self.log.call_args.args[0])


class TaskDiscoveryWrapperTests(unittest.TestCase):
    def test_capture_without_pose_uses_estimate_but_never_as_anchor(self):
        journal = Mock()
        task = SimpleNamespace(_discoveries=journal, _special_pose=(7., 8.), _special_pose_error=12.)
        SpecialKiboScanTask._special_capture(task, 'frame', force=True, pose_verified=True, frame_stamp=1.)
        journal.capture.assert_called_once_with('frame', force=True, pose=(7., 8.), pose_error=12.,
                                                pose_verified=False, frame_stamp=1.)

    def test_flush_is_skipped_while_movement_keys_are_held(self):
        journal = Mock()
        task = SimpleNamespace(_discoveries=journal, _flight=SimpleNamespace(_held_keys={'w'}))
        SpecialKiboScanTask._special_flush(task)
        journal.flush.assert_not_called()
        task._flight._held_keys = set()
        SpecialKiboScanTask._special_flush(task)
        journal.flush.assert_called_once_with()
        # 巡航开始前没有发现记录：两者都不报错。
        idle = SimpleNamespace(_discoveries=None, _flight=SimpleNamespace(_held_keys=set()))
        SpecialKiboScanTask._special_capture(idle, 'frame')
        SpecialKiboScanTask._special_flush(idle)


class PatrolReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_summary_is_compact_and_atomic(self):
        log = Mock()
        self.assertTrue(patrol_report.write_summary(self.root, {'status': '巡航中', 'n': [1]}, log=log))
        text = (self.root / 'summary.json').read_text(encoding='utf-8')
        self.assertEqual(text, '{"status":"巡航中","n":[1]}')
        self.assertFalse((self.root / 'summary.tmp').exists())
        log.assert_not_called()

    def test_summary_retries_while_viewer_holds_file_then_gives_up_quietly(self):
        real_replace, attempts = Path.replace, []

        def busy(self, target):
            attempts.append(target)
            if len(attempts) < 3:
                raise PermissionError(5, '拒绝访问')
            return real_replace(self, target)
        sleeps, log = [], Mock()
        with patch.object(Path, 'replace', busy):
            self.assertTrue(patrol_report.write_summary(self.root, {'a': 1}, log=log, sleep=sleeps.append))
        self.assertEqual(sleeps, [.05, .1])
        with patch.object(Path, 'replace', side_effect=PermissionError(5, '拒绝访问')):
            self.assertFalse(patrol_report.write_summary(self.root, {'a': 2}, log=log, sleep=sleeps.append))
        self.assertIn('checkpoint write skipped', log.call_args.args[0])
        self.assertEqual(json.loads((self.root / 'summary.json').read_text(encoding='utf-8')), {'a': 1})

    def test_motion_checkpoint_never_waits_for_viewer_file_lock(self):
        task = SimpleNamespace(_flight=SimpleNamespace(_held_keys={'w'}), _first_report={},
                               _first_out=self.root, _patrol_started=time.perf_counter(), log_info=Mock())
        (self.root/'summary.json').write_text('{"status":"previous"}', encoding='utf-8')
        with patch.object(Path, 'replace', side_effect=PermissionError(5, '拒绝访问')) as replace, \
                patch('src.tasks.onetime.special_kibo_scan_task.time.sleep') as sleep:
            self.assertFalse(SpecialKiboScanTask._patrol_checkpoint(task, 'flying', force=True))
        replace.assert_called_once()
        sleep.assert_not_called()
        task.log_info.assert_not_called()
        self.assertEqual(json.loads((self.root/'summary.json').read_text(encoding='utf-8'))['status'], 'previous')
        self.assertFalse(task._first_report['checkpoint_io']['last_retry_enabled'])
        self.assertEqual(task._first_report['checkpoint_io']['deferred'], 1)
        task._flight._held_keys.clear()
        self.assertTrue(SpecialKiboScanTask._patrol_checkpoint(task, 'stopped', force=True))
        saved = json.loads((self.root/'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['status'], 'stopped')
        self.assertEqual(saved['checkpoint_io']['deferred'], 1)
        self.assertFalse((self.root/'summary.tmp').exists())

    def test_summary_without_retry_preserves_old_file_and_never_sleeps(self):
        sleep, log = Mock(), Mock()
        with patch.object(Path, 'replace', side_effect=PermissionError(5, '拒绝访问')) as replace:
            self.assertFalse(patrol_report.write_summary(self.root, {'a': 1},
                                                        log=log, sleep=sleep, retry=False))
        replace.assert_called_once()
        sleep.assert_not_called()
        log.assert_not_called()
        self.assertFalse((self.root/'summary.json').exists())
        self.assertEqual(json.loads((self.root/'summary.tmp').read_text(encoding='utf-8')), {'a': 1})

    def test_interruption_snapshot(self):
        patrol_report.write_interruption(self.root, {'status': 'paused/stopped'})
        self.assertEqual(json.loads((self.root / 'interruption.json').read_text(encoding='utf-8')),
                         {'status': 'paused/stopped'})

    def test_checkpoint_writes_summary_through_report_module(self):
        task = SimpleNamespace(_flight=SimpleNamespace(_held_keys=set()), _first_report={}, _first_out=self.root,
                               _patrol_started=time.perf_counter(), log_info=Mock())
        SpecialKiboScanTask._patrol_checkpoint(task, 'patrol running: test')
        saved = json.loads((self.root / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['status'], 'patrol running: test')
        # 按键期间非 force 检查点不写盘。
        task._flight._held_keys = {'w'}
        SpecialKiboScanTask._patrol_checkpoint(task, 'held')
        self.assertEqual(json.loads((self.root / 'summary.json').read_text(encoding='utf-8'))['status'],
                         'patrol running: test')


if __name__ == '__main__':
    unittest.main()
