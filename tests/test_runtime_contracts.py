"""Runtime contracts: only fake input, synthetic frames and temporary data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import win32con
from pynput.keyboard import Key, KeyCode

from src.core.capture import FrameRegistry, ScreenCapture
from src.core.config import Config
from src.core.exceptions import TaskDisabledException
from src.core.file_util import atomic_write_json, read_json_file, write_json_file
from src.core.geometry import Box
from src.core.interaction import NativeInteraction
from src.core.task_engine import BaseTask, TaskRunner
from src.core.base_game_task import BaseGameTask
from src.core.template_matcher import TemplateMatcher
from src.interaction.flight import FlightController
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from src.map.wasd_navigation import NavigationError
from skibo.engine import EngineRuntime


class FakeKeyboard:
    def __init__(self, failures=0):
        self.failures = failures
        self.presses = []
        self.releases = []

    def press(self, key):
        self.presses.append(key)

    def release(self, key):
        self.releases.append(key)
        if self.failures:
            self.failures -= 1
            raise OSError("synthetic release failure")


class QueueCapture:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.calls = 0

    def capture_frame(self):
        self.calls += 1
        return next(self.frames)


class RuntimeTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # All BaseTask construction/migration paths stay in this temporary CWD.
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.old_cwd)
        self.controller = patch("src.core.interaction.Controller", side_effect=AssertionError("real input forbidden"))
        self.controller.start()
        self.addCleanup(self.controller.stop)
        self.capture_factory = patch("src.core.task_engine.get_screen_capture", side_effect=AssertionError("real capture forbidden"))
        self.capture_factory.start()
        self.addCleanup(self.capture_factory.stop)
        self.os_post = patch("src.core.interaction.win32gui.PostMessage", side_effect=AssertionError("real PostMessage forbidden"))
        self.os_post.start()
        self.addCleanup(self.os_post.stop)
        self.os_activate = patch("src.core.interaction.NativeInteraction.activate", side_effect=AssertionError("activation forbidden"))
        self.os_activate.start()
        self.addCleanup(self.os_activate.stop)

    def task(self, klass=BaseTask, **kwargs):
        return klass(**kwargs)

    def test_lazy_dependencies_and_metadata_complete_constructor(self):
        task = SpecialKiboScanTask(metadata_only=True, data_root=self.root)
        task.after_init()
        self.assertIsInstance(task, SpecialKiboScanTask)
        self.assertTrue(task.metadata_only)
        self.assertIsNone(task._interaction)
        self.assertIsNone(task._capture)
        self.assertIsNone(task._template_matcher)
        self.assertIsNone(task._ocr_engine)
        self.assertTrue(task.default_config)
        self.assertEqual(task._first_report, {})
        self.assertIsNone(task._patrol_deadline)
        self.assertFalse((self.root / 'configs').exists())
        with self.assertRaisesRegex(RuntimeError, '离线元数据任务'):
            task.next_frame()
        self.assertFalse(TaskRunner(task).start())
        self.assertIsNone(task.icon)

    def test_metadata_load_does_not_rewrite_legacy_configuration(self):
        path = self.root / 'configs' / 'SpecialKiboScanTask.json'
        atomic_write_json(path, {'运行模式': '短程全流程巡航', '_巡航航线选择': ['r1']})
        original = path.read_bytes()
        task = SpecialKiboScanTask(metadata_only=True, data_root=self.root)
        task.after_init()
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(task.config.get('运行模式'), '录制模式')

    def test_frame_identity_sequence_tuple_contract_and_native_method(self):
        image = np.zeros((10, 20, 3), np.uint8)
        second = np.ones_like(image)
        task = self.task(capture=QueueCapture([(image, 10.0), (second, 11.0)]))
        runner = TaskRunner(task)
        task.executor = runner
        self.assertIs(task.next_frame(), image)
        self.assertEqual(task.frame_timestamp, 10.0)
        self.assertEqual(task.frame_sequence, 1)
        self.assertEqual(runner.method.timestamp_for_frame(image), 10.0)
        self.assertIsNone(runner.method.timestamp_for_frame(image.copy()))
        self.assertIsNone(task.timestamp_for_frame(image[:]))
        self.assertIs(task.next_frame(), second)
        self.assertEqual(task.frame_sequence, 2)
        self.assertEqual(task.timestamp_for_frame(image), 10.0)
        self.assertEqual(task.timestamp_for_frame(second), 11.0)

    def test_empty_invalid_duplicate_and_reused_capture_are_denied(self):
        image = np.zeros((8, 8, 3), np.uint8)
        cases = [(None, 1.), (np.empty((0, 0, 3), np.uint8), 2.),
                 (image, True), (image, float('nan'))]
        task = self.task(capture=QueueCapture(cases + [(image, 3.), (image.copy(), 3.),
                                                    (image, 4.), (image, 5.)]))
        for _ in cases:
            self.assertIsNone(task.next_frame())
            self.assertEqual(task.frame_sequence, 0)
        self.assertIs(task.next_frame(), image)
        self.assertIsNone(task.next_frame())
        self.assertIsNone(task.next_frame())
        self.assertIsNone(task.timestamp_for_frame(image))
        self.assertIsNone(task.next_frame())

    def test_registry_is_bounded_and_unknown_identity_never_fabricated(self):
        registry = FrameRegistry(capacity=2)
        frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(3)]
        for i, frame in enumerate(frames):
            registry.record(frame, i + 1.)
        self.assertIsNone(registry.timestamp_for_frame(frames[0]))
        self.assertEqual(registry.metadata_for_frame(frames[2]).sequence, 3)
        capture = ScreenCapture(hwnd=0)
        self.assertIsNone(capture.timestamp_for_frame(frames[2]))

    def test_first_capture_uses_actual_next_frame_chain(self):
        image = np.zeros((10, 10, 3), np.uint8)
        task = self.task(SpecialKiboScanTask, capture=QueueCapture([(image, 100.)]))
        task.executor = TaskRunner(task)
        with patch.object(SpecialKiboScanTask, '_first_check_input'), patch('time.perf_counter', return_value=100.2):
            self.assertEqual(task._first_capture(task.next_frame()), 100.)
            with self.assertRaisesRegex(NavigationError, '没有截图时间戳'):
                task._first_capture(image.copy())
            with self.assertRaisesRegex(NavigationError, '重复或未递增'):
                task._first_capture(image, previous=100.)
        with patch.object(SpecialKiboScanTask, '_first_check_input'), patch('time.perf_counter', return_value=102.):
            with self.assertRaisesRegex(NavigationError, '截图时间戳过旧'):
                task._first_capture(image)
        with patch.object(SpecialKiboScanTask, '_first_check_input'), patch('time.perf_counter', return_value=99.):
            with self.assertRaisesRegex(NavigationError, '在未来'):
                task._first_capture(image)

    def test_blocked_capture_cannot_publish_frame_after_stop(self):
        entered, release = threading.Event(), threading.Event()
        class BlockingCapture:
            def capture_frame(self):
                entered.set()
                release.wait(2)
                return np.zeros((10, 10, 3), np.uint8), 1.
        task = self.task(capture=BlockingCapture())
        errors = []
        def worker():
            try:
                task.next_frame()
            except Exception as exc:
                errors.append(exc)
        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(entered.wait(1))
        task.disable()
        release.set()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], TaskDisabledException)
        self.assertIsNone(task.frame)
        self.assertEqual(task.frame_timestamp, 0.)

    def test_pause_clock_monotonic_zero_origin_once_and_repeated_cycles(self):
        task = self.task(BaseGameTask)
        runner = TaskRunner(task)
        task.executor = runner
        task.enabled = True
        now = [0.]
        with patch('time.monotonic', side_effect=lambda: now[0]), patch('time.time', side_effect=AssertionError('wall clock forbidden')), patch.object(task, 'log_info'):
            self.assertEqual(task.active_time(), 0.)
            runner.pause()
            now[0] = 30.
            self.assertEqual(task.active_time(), 0.)
            runner.pause()  # idempotent, must not move the pause origin
            runner.resume()
            now[0] = 32.
            self.assertEqual(task.active_time(), 2.)
            runner.pause()
            now[0] = 70.
            self.assertEqual(task.active_time(), 2.)
            runner.resume()
            now[0] = 73.
            self.assertEqual(task.active_time(), 5.)
            self.assertEqual(task._paused_total, 68.)

    def test_sleep_zero_and_next_frame_stop_propagate(self):
        task = self.task(BaseGameTask, capture=QueueCapture([]))
        task.disable()
        for operation in (lambda: task.sleep(0), lambda: task.sleep(10), task.next_frame):
            with self.assertRaises(TaskDisabledException):
                operation()
        self.assertEqual(task.capture.calls, 0)

    def test_paused_sleep_and_no_frame_loop_respond_to_stop(self):
        for mode in ('sleep', 'loop'):
            task = self.task(BaseGameTask)
            task.enabled = True
            task.pause()
            errors = []
            def worker():
                try:
                    if mode == 'sleep':
                        task.sleep(100)
                    else:
                        next(task.loop(100, yield_frame=False))
                except Exception as exc:
                    errors.append(exc)
            thread = threading.Thread(target=worker)
            thread.start()
            task.disable()
            thread.join(.5)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(errors[0], TaskDisabledException)

    def test_stop_preserves_blocked_thread_and_denies_restart(self):
        entered, release = threading.Event(), threading.Event()
        class BlockingTask(BaseTask):
            calls = 0
            def run(self):
                self.calls += 1
                entered.set()
                release.wait(3)
        task = self.task(BlockingTask)
        runner = TaskRunner(task)
        try:
            self.assertTrue(runner.start())
            self.assertTrue(entered.wait(1))
            thread = runner.thread
            self.assertFalse(runner.stop(timeout=.01))
            self.assertIs(runner.thread, thread)
            self.assertIs(runner.current_task, task)
            self.assertTrue(runner.stopping)
            self.assertFalse(runner.start())
            self.assertEqual(task.calls, 1)
        finally:
            release.set()
            thread.join(1)
        self.assertTrue(runner.stop())
        self.assertIsNone(runner.thread)

    def test_runner_finally_releases_failed_input_and_start_retries(self):
        keyboard = FakeKeyboard(failures=2)
        interaction = NativeInteraction(keyboard=keyboard)
        class TinyTask(BaseTask):
            def run(self):
                self.interaction.send_key_down('w', activate=False)
        task = self.task(TinyTask, interaction=interaction)
        runner = TaskRunner(task)
        self.assertTrue(runner.start())
        runner.thread.join(1)
        self.assertIsNotNone(runner.cleanup_error)
        self.assertFalse(runner.start())
        self.assertIn('w', interaction._pressed_keys)
        self.assertTrue(runner.stop())
        self.assertFalse(interaction._pressed_keys)

    def test_native_release_failure_retry_and_alias_key_objects(self):
        keyboard = FakeKeyboard(failures=1)
        interaction = NativeInteraction(keyboard=keyboard)
        self.assertTrue(interaction.send_key_down('escape', activate=False))
        self.assertFalse(interaction.send_key_up(Key.esc))
        self.assertEqual(sum(interaction._pressed_keys.values()), 1)
        self.assertTrue(interaction.send_key_up('esc'))
        self.assertFalse(interaction._pressed_keys)
        self.assertEqual(len(keyboard.releases), 2)
        self.assertTrue(interaction.send_key_down(KeyCode.from_char('w'), activate=False))
        self.assertTrue(interaction.send_key_up('w'))
        for key in ('lctrl', 'shift_l', 'space'):
            interaction.send_key_down(key, activate=False)
        self.assertTrue(interaction.release_all())
        self.assertFalse(interaction._pressed_keys)

    def test_middle_mouse_mapping_unknown_button_and_retry_cleanup(self):
        interaction = NativeInteraction(keyboard=FakeKeyboard())
        interaction.post = Mock(side_effect=[True, False, True])
        self.assertTrue(interaction.mouse_down(10, 20, 'middle'))
        self.assertFalse(interaction.mouse_up(10, 20, 'middle'))
        self.assertIn('middle', interaction._pressed_buttons)
        self.assertTrue(interaction.release_all())
        self.assertFalse(interaction._pressed_buttons)
        self.assertEqual(interaction.post.call_args_list[0].args[0], win32con.WM_MBUTTONDOWN)
        self.assertEqual(interaction.post.call_args_list[0].args[1], win32con.MK_MBUTTON)
        self.assertEqual(interaction.post.call_args_list[1].args[0], win32con.WM_MBUTTONUP)
        with self.assertRaises(ValueError):
            interaction.mouse_down(1, 2, 'unknown')

    def test_flight_release_failure_remains_owned_until_close_retry(self):
        keyboard = FakeKeyboard(failures=1)
        interaction = NativeInteraction(keyboard=keyboard)
        interaction.send_key_down('w', activate=False)
        task = self.task(interaction=interaction)
        task.executor = TaskRunner(task)
        flight = FlightController(task)
        flight._held_keys.add('w')
        flight._pressed_at['w'] = time.monotonic()
        self.assertFalse(flight.release_all())
        self.assertIn('w', flight._held_keys)
        self.assertNotIn('w', flight._released_at)
        self.assertTrue(flight.close())
        self.assertFalse(flight._held_keys)
        self.assertFalse(interaction._pressed_keys)

    def test_send_key_cleans_up_when_sleep_is_cancelled(self):
        interaction = NativeInteraction(keyboard=FakeKeyboard())
        task = self.task(interaction=interaction)
        with patch.object(task, 'send_key_down', side_effect=lambda key: interaction.send_key_down(key, activate=False)), patch.object(task, 'sleep', side_effect=TaskDisabledException):
            with self.assertRaises(TaskDisabledException):
                task.send_key('w')
        self.assertFalse(interaction._pressed_keys)

    def test_base_find_one_positionals_forward_only_supported_args(self):
        """位置调用合同（2026-11-14 起参数顺序重排，切断上游谱系；关键字合同不变）。"""
        matcher = Mock(spec=TemplateMatcher)
        expected = Box(2, 3, 4, 5, confidence=.9)
        matcher.find_one.return_value = expected
        frame = np.zeros((20, 30, 3), np.uint8)
        task = self.task(template_matcher=matcher)
        task.frame = np.zeros((100, 200, 3), np.uint8)
        region = Box(1, 2, 20, 10)
        self.assertIs(task.find_one('name', .85, region, frame, .1, .2,
                                    True, 0, 0, None, None, None), expected)
        matcher.find_one.assert_called_once_with(frame=frame, feature_name='name', threshold=.85,
                                                box=region, horizontal_variance=.1,
                                                vertical_variance=.2, use_gray_scale=True)

    def test_list_mask_and_roi_real_matcher_chain(self):
        rng = np.random.default_rng(2026)
        template = rng.integers(0, 255, (5, 6, 3), dtype=np.uint8)
        frame = np.zeros((30, 50, 3), np.uint8)
        frame[12:17, 22:28] = template
        matcher = TemplateMatcher(assets_dir=str(self.root))
        matcher.get_template = Mock(side_effect=lambda name: (template, None))
        task = self.task(template_matcher=matcher)
        with patch.object(task, 'get_feature_by_resolution', create=True, side_effect=lambda name: name):
            hit = task.find_one(['a', 'b'], threshold=.99, frame=frame,
                                box=Box(20, 10, 15, 15), mask_function=lambda image: image)
        self.assertEqual((hit.x, hit.y), (22, 12))
        hits = task.find_feature('a', threshold=.99, frame=frame,
                                 x=.4, y=1/3, to_x=.8, to_y=.9)
        self.assertEqual((hits[0].x, hits[0].y), (22, 12))
        self.assertFalse(task.find_feature('a', threshold=.99, frame=frame, box=Box(0, 0, 10, 10)))

    def test_ocr_ratio_uses_explicit_frame_box_wins_and_scale_restores(self):
        engine = Mock()
        engine.ocr.return_value = [Box(10, 20, 30, 40, confidence=.9, name='text')]
        task = self.task(ocr_engine=engine)
        task.frame = np.zeros((1000, 1000, 3), np.uint8)
        frame = np.zeros((100, 200, 3), np.uint8)
        task.ocr(frame=frame, x=.1, y=.2, to_x=.6, to_y=.8, threshold=.7, match='x')
        args = engine.ocr.call_args
        self.assertIs(args.args[0], frame)
        region = args.kwargs['box']
        self.assertEqual((region.x, region.y, region.width, region.height), (20, 20, 100, 60))
        box = Box(20, 10, 100, 50)
        output = task.ocr(frame=frame, box=box, x=.9, y=.9, target_height=100)
        self.assertEqual(engine.ocr.call_args.args[0].shape, (100, 200, 3))
        self.assertIsNone(engine.ocr.call_args.kwargs['box'])
        self.assertEqual((output[0].x, output[0].y, output[0].width, output[0].height), (25, 20, 15, 20))

    def test_bad_json_and_external_corruption_are_never_overwritten(self):
        path = self.root / 'config.json'
        path.write_text('{broken', encoding='utf-8')
        config = Config(str(path), {'default': 1})
        self.assertIsNotNone(config.load_error)
        with self.assertRaises(OSError):
            config['value'] = 3
        self.assertEqual(dict(config), {'default': 1})
        self.assertEqual(path.read_text(encoding='utf-8'), '{broken')
        self.assertFalse(write_json_file(str(path), {'replacement': True}))
        path.write_text('{}', encoding='utf-8')
        good = Config(str(path))
        path.write_text('bad', encoding='utf-8')
        with self.assertRaises(OSError):
            good.update(value=3)
        self.assertFalse(good)
        self.assertEqual(path.read_text(encoding='utf-8'), 'bad')

    def test_empty_and_non_object_configuration_are_protected(self):
        for text in ('', '[]', 'null', '42'):
            path = self.root / 'empty.json'
            path.write_text(text, encoding='utf-8')
            config = Config(str(path))
            self.assertIsNotNone(config.load_error)
            with self.assertRaises(OSError):
                config.save()
            self.assertEqual(path.read_text(encoding='utf-8'), text)

    def test_save_failure_visible_rolls_back_and_temp_is_removed(self):
        path = self.root / 'config.json'
        atomic_write_json(path, {'value': 1})
        config = Config(str(path))
        before = path.read_bytes()
        with patch('src.core.file_util.os.replace', side_effect=PermissionError('synthetic busy file')):
            with self.assertRaises(OSError):
                config['value'] = 2
        self.assertEqual(config['value'], 1)
        self.assertIsNotNone(config.save_error)
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(list(self.root.glob('*.tmp')))
        config['value'] = 3
        self.assertIsNone(config.save_error)
        self.assertEqual(read_json_file(str(path))['value'], 3)

    def test_atomic_unique_tmp_concurrent_writers_leave_complete_json(self):
        path = self.root / 'concurrent.json'
        barrier = threading.Barrier(8)
        errors, temp_paths = [], []
        original_replace = os.replace
        lock = threading.Lock()
        def replace(source, target):
            with lock:
                temp_paths.append(str(source))
            original_replace(source, target)
        def worker(index):
            try:
                barrier.wait(3)
                atomic_write_json(path, {'index': index, 'data': [index] * 100})
            except Exception as exc:
                errors.append(exc)
        with patch('src.core.file_util.os.replace', side_effect=replace):
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
        self.assertFalse(errors)
        self.assertEqual(len(set(temp_paths)), 8)
        data = read_json_file(str(path), strict=True)
        self.assertEqual(data['data'], [data['index']] * 100)
        self.assertFalse(list(self.root.glob('*.tmp')))

    def test_config_single_instance_concurrent_updates_no_lost_keys(self):
        config = Config(str(self.root / 'threaded.json'))
        threads = [threading.Thread(target=config.__setitem__, args=(str(i), i)) for i in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        self.assertEqual(dict(config), read_json_file(config.file_path, strict=True))
        self.assertEqual(len(config), 12)

    def test_failed_serialization_preserves_existing_data(self):
        path = self.root / 'config.json'
        atomic_write_json(path, {'value': 1})
        before = path.read_bytes()
        with self.assertRaises(OSError):
            atomic_write_json(path, {'value': float('nan')})
        self.assertEqual(path.read_bytes(), before)

    def test_base_image_cache_invalidates_same_path_replacement_and_missing(self):
        path = self.root / 'base.png'
        world_map = SimpleNamespace(base_image_path=path)
        cv2.imwrite(str(path), np.zeros((10, 10, 3), np.uint8))
        first = SpecialKiboScanTask._patrol_load_base_image(world_map)
        self.assertIs(SpecialKiboScanTask._patrol_load_base_image(world_map), first)
        replacement = self.root / 'replacement.png'
        cv2.imwrite(str(replacement), np.full((12, 12, 3), 100, np.uint8))
        os.replace(replacement, path)
        second = SpecialKiboScanTask._patrol_load_base_image(world_map)
        self.assertIsNot(second, first)
        self.assertEqual(second.shape, (12, 12, 3))
        path.unlink()
        self.assertIsNone(SpecialKiboScanTask._patrol_load_base_image(world_map))
        cv2.imwrite(str(path), np.ones((5, 5, 3), np.uint8))
        self.assertEqual(SpecialKiboScanTask._patrol_load_base_image(world_map).shape, (5, 5, 3))

    def test_navigation_base_image_decodes_chinese_paths_and_rejects_bad_bytes(self):
        path = self.root / '实机测试 目录' / '地图底图.png'
        path.parent.mkdir()
        expected = np.full((17, 23, 3), 71, np.uint8)
        encoded, raw = cv2.imencode('.png', expected)
        self.assertTrue(encoded)
        path.write_bytes(raw.tobytes())
        world_map = SimpleNamespace(base_image_path=path)
        with patch.object(cv2, 'imread', side_effect=AssertionError('不得使用不支持中文路径的imread')):
            actual = SpecialKiboScanTask._patrol_load_base_image(world_map)
        np.testing.assert_array_equal(actual, expected)
        self.assertIs(SpecialKiboScanTask._patrol_load_base_image(world_map), actual)
        path.write_bytes(b'not an image')
        self.assertIsNone(SpecialKiboScanTask._patrol_load_base_image(world_map))
        path.write_bytes(raw.tobytes())
        np.testing.assert_array_equal(SpecialKiboScanTask._patrol_load_base_image(world_map), expected)

    def test_engine_commands_fifo_no_parallel_start_pause_resume_stop(self):
        runtime = EngineRuntime(self.root)
        task = SimpleNamespace(enabled=False, paused=False, info={}, exit_event=threading.Event())
        started, release = threading.Event(), threading.Event()
        order = []
        class FakeRunner:
            current_task = None
            stopping = False
            exit_event = threading.Event()
            def start(self):
                order.append('start')
                started.set()
                release.wait(2)
                task.enabled = True
                self.current_task = task
                return True
            def pause(self):
                order.append('pause')
                task.paused = True
                return True
            def resume(self):
                order.append('resume')
                task.paused = False
                return True
            def stop(self):
                order.append('stop')
                task.enabled = False
                self.current_task = None
                return True
        runtime.task, runtime.runner = task, FakeRunner()
        with patch('skibo.engine._co_init_thread'):
            runtime.start()
            self.assertTrue(started.wait(1))
            runtime.pause()
            runtime.resume()
            runtime.stop()
            worker = runtime._action_thread
            self.assertEqual(order, ['start'])
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(order, ['start', 'pause', 'resume', 'stop'])
        self.assertFalse(task.enabled)
        self.assertIsNone(runtime._action_thread)

    def test_fake_clock_sleep_freezes_pause_budget_and_resumes(self):
        task = self.task(BaseGameTask)
        now = [0.]
        waits = []
        def wait(seconds):
            waits.append(seconds)
            if len(waits) == 1:
                task.pause()
                now[0] += 40.
                task.unpause()
            else:
                # 模拟时钟至少前进 1ns，避免扣除 40s 暂停后的浮点尾差让时钟停滞。
                now[0] += max(seconds, 1e-9)
            return False
        with patch('time.monotonic', side_effect=lambda: now[0]), patch.object(task, 'log_info'), patch.object(task.exit_event, 'wait', side_effect=wait):
            self.assertTrue(task.sleep(.15))
            self.assertAlmostEqual(task.active_time(), .15)
            self.assertAlmostEqual(task._paused_total, 40.)
            self.assertGreater(len(waits), 2)

    def test_wait_until_settle_still_obeys_timeout(self):
        for klass in (BaseTask, BaseGameTask):
            task = self.task(klass)
            task.enabled = True
            task.executor = TaskRunner(task)
            now = [0.]
            def capture():
                now[0] += .1
                return None
            with patch('time.monotonic', side_effect=lambda: now[0]), patch.object(task, 'next_frame', side_effect=capture):
                self.assertIsNone(task.wait_until(lambda: True, time_out=.3, settle_time=10.))
                self.assertLess(now[0], .6)
            task.disable()
            with self.assertRaises(TaskDisabledException):
                task.wait_until(lambda: True)

    def test_first_capture_bounded_small_future_wait_preserves_identity(self):
        image = np.zeros((4, 4, 3), np.uint8)
        task = self.task(SpecialKiboScanTask, capture=QueueCapture([(image, 100.)]))
        frame = task.next_frame()
        task.enabled = True
        clocks = iter((99.995, 99.997, 100.001))
        with patch.object(SpecialKiboScanTask, '_first_check_input'), patch('src.tasks.onetime.special_kibo_scan_task.game_input_allowed', return_value=True), patch('time.perf_counter', side_effect=lambda: next(clocks)), patch.object(task, 'sleep'), patch.object(task, 'log_info'):
            self.assertEqual(task._first_capture(frame), 100.)
        self.assertEqual(task.capture.calls, 1)
        self.assertEqual(task.timestamp_for_frame(frame), 100.)

    def test_same_object_duplicate_timestamp_invalidates_old_identity(self):
        image = np.zeros((4, 4, 3), np.uint8)
        task = self.task(capture=QueueCapture([(image, 1.), (image, 1.)]))
        self.assertIs(task.next_frame(), image)
        self.assertIsNone(task.next_frame())
        self.assertIsNone(task.timestamp_for_frame(image))

    def test_runner_concurrent_start_creates_only_one_worker(self):
        release = threading.Event()
        class BlockedTask(BaseTask):
            calls = 0
            def run(self):
                self.calls += 1
                release.wait(2)
        task = self.task(BlockedTask)
        runner = TaskRunner(task)
        starts = []
        threads = [threading.Thread(target=lambda: starts.append(runner.start())) for _ in range(8)]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(1)
            self.assertEqual(sum(starts), 1)
            self.assertEqual(task.calls, 1)
        finally:
            release.set()
            runner.stop()

    def test_metadata_bad_json_retained_and_save_error_visible(self):
        path = self.root / 'configs' / 'SpecialKiboScanTask.json'
        path.parent.mkdir()
        path.write_text('{damaged', encoding='utf-8')
        task = SpecialKiboScanTask(metadata_only=True, data_root=self.root)
        task.after_init()
        with self.assertRaises(OSError):
            task.config['冲刺时长(秒)'] = 4.
        self.assertEqual(path.read_text(encoding='utf-8'), '{damaged')

    def test_engine_elapsed_is_monotonic(self):
        runtime = EngineRuntime(self.root)
        runtime._accumulated = 3.
        runtime._running_since = 10.
        with patch('time.monotonic', return_value=15.), patch('time.time', side_effect=AssertionError('wall clock forbidden')):
            self.assertEqual(runtime.elapsed(), 8.)


if __name__ == '__main__':
    unittest.main()
