"""地图转场合同：AST 只加载目标方法，时钟/帧/输入/写图全部替身，无真实运行依赖。"""
import ast
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


BACKGROUND_CONFIG_KEY = '后台运行（实验）'


class NavigationError(RuntimeError):
    pass


class Clock:
    def __init__(self):
        self.now = 100.0

    def perf_counter(self):
        return self.now

    def monotonic(self):
        # 故意不同原点，防止代码将 monotonic 回执直接与源 QPC 比较。
        return self.now + 1000.0

    def advance(self, seconds):
        self.now += seconds


def load_methods(clock):
    path = Path(__file__).resolve().parents[1] / 'src/tasks/onetime/special_kibo_scan_task.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    task = next(node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == 'SpecialKiboScanTask')
    names = {'_first_transition', '_first_transition_hold_receipt'}
    methods = [node for node in task.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise AssertionError('转场方法接口已改变，请同步合同加载器')
    module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(
        name='TransitionMethods', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    write_image = Mock(return_value=True)
    namespace = dict(time=clock, math=math, NavigationError=NavigationError,
                     BACKGROUND_CONFIG_KEY=BACKGROUND_CONFIG_KEY,
                     write_image=write_image)
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['TransitionMethods'], write_image


def step(screen='world', *, delay=.1, stamp=None):
    return dict(screen=screen, delay=delay, stamp=stamp)


def harness(steps, *, background=True):
    clock = Clock()
    methods, write_image = load_methods(clock)

    class Task(methods):
        MAP_TRANSITION_ANIMATION_SECONDS = 1.5

        def __init__(self):
            self.config = {BACKGROUND_CONFIG_KEY: background}
            self._first_report = {}
            self._first_out = Path('unused-transition-test-output')
            self.queued = 0
            self.allowed = True
            self.finished = False
            self.loop_calls = []
            self.classified = []
            self._flight = SimpleNamespace(hold=Mock(side_effect=self.hold), last_hold=None)
            self._background_interaction = SimpleNamespace(status=self.transport_status) if background else None
            self._capture = SimpleNamespace(status=Mock(return_value={
                'requested': 'wgc', 'active': 'WGC', 'last_error': '', 'frame_age_ms': 1.0}))
            self.log_info = Mock()
            self._perception_reset = Mock()
            self._force_foreground = Mock(side_effect=AssertionError('不得抢前台'))
            self.get_game_hwnd = Mock(side_effect=AssertionError('不得重新选择窗口'))
            self.send_key = Mock(side_effect=AssertionError('不得回退全局输入'))
            self._first_fresh_frame = Mock(side_effect=AssertionError('不得嵌套额外取帧超时'))

        def transport_status(self):
            return dict(mode='background', backend='win32_post_message',
                        support='unverified_game_consumption', queued_messages=self.queued,
                        denied_actions=0, failed_messages=0,
                        owned_keys={}, residual_keys={})

        def loop(self, *, time_out, raise_if_time_out):
            self.loop_calls.append((time_out, raise_if_time_out))
            deadline = clock.perf_counter() + time_out
            for item in steps:
                clock.advance(item['delay'])
                if clock.perf_counter() > deadline:
                    return
                if item['screen'] == 'cancel':
                    self.allowed = False
                    yield None
                elif item['screen'] is None:
                    yield None
                else:
                    stamp = item['stamp']
                    yield SimpleNamespace(screen=item['screen'],
                                          stamp=clock.perf_counter() - .001 if stamp is None else stamp)
            clock.now = max(clock.now, deadline)
            self.finished = True

        def sleep(self, seconds):
            clock.advance(seconds)

        def _first_check_input(self, stage):
            if not self.allowed:
                raise NavigationError(f'{stage} 期间后台输入门控拒绝：process_identity_changed')

        def _first_capture(self, frame, previous):
            # 保留真实新鲜度合同；只替换捕获对象，不创建任何窗口/截图后端。
            self._first_check_input('capture')
            if frame is None:
                raise NavigationError('截图缺失或为空; stamp=None')
            if frame.stamp <= previous:
                raise NavigationError('截图时间戳重复或未递增')
            if not 0 <= clock.perf_counter() - frame.stamp <= 1.5:
                raise NavigationError('截图时间戳过旧')
            return frame.stamp

        def _diagnostic_screen(self, frame, *, force=False):
            if not force:
                raise AssertionError('目标确认不能使用上一帧 TTL 分类')
            self.classified.append(frame)
            return frame.screen

        def hold(self, key, duration, *, screen_guard=None):
            self._first_check_input('hold')
            if screen_guard is not None and not screen_guard():
                return False
            pressed = clock.monotonic()
            self.queued += 1
            clock.advance(duration)
            self.queued += 1
            self._flight.last_hold = SimpleNamespace(
                key=key, requested=duration, pressed_at=pressed,
                released_at=clock.monotonic(), release_confirmed=True,
                reason='deadline_expired', held_seconds=duration)
            return True

    return Task(), clock, write_image


class BackgroundTransitionTests(unittest.TestCase):
    def test_delayed_target_is_accepted_without_second_toggle(self):
        task, _, write_image = harness([step(), step(), step('bigmap', delay=2.1)])
        task._first_transition('bigmap')
        task._flight.hold.assert_called_once_with('m', .05)
        report = task._last_transition_diagnostic
        self.assertEqual(report['status'], 'confirmed')
        self.assertEqual(report['fresh_post_frames'], 2)
        self.assertEqual(report['fresh_world_post_frames'], 1)
        self.assertIs(task._first_report['map_transitions'][-1], report)
        self.assertEqual(report['transport']['support'], 'unverified_game_consumption')
        self.assertNotIn('game_consumption_supported', report)
        self.assertEqual(task.loop_calls, [(15, False)])
        write_image.assert_not_called()

    def test_bounded_position_reanchor_never_reopens_same_map(self):
        task, clock, _ = harness([step(), step(delay=2.1), step(delay=.2)], background=False)
        checkpoints = Mock()
        deadline = clock.perf_counter()+5.
        with self.assertRaises(NavigationError):
            task._first_transition('bigmap', deadline_perf=deadline, checkpoint=checkpoints)
        task._flight.hold.assert_called_once()
        self.assertEqual(task._last_transition_diagnostic['deadline_perf'], deadline)
        self.assertEqual(task._last_transition_diagnostic['timeout_seconds'], 5.)
        self.assertEqual(task.loop_calls, [(5., False)])
        self.assertIn(unittest.mock.call(transition_key='m'), checkpoints.call_args_list)

    def test_already_target_has_no_dispatch(self):
        task, _, _ = harness([step('bigmap')])
        task._first_transition('bigmap')
        task._perception_reset.assert_called_once_with('map_transition')
        task._flight.hold.assert_not_called()
        self.assertEqual(task._last_transition_diagnostic['status'], 'already_target')

    def test_fresh_world_no_response_is_explicit_and_only_sent_once(self):
        task, _, _ = harness([step(), step(), step(delay=2.1), step(delay=2.1)])
        with self.assertRaisesRegex(NavigationError, '游戏未响应后台窗口消息.*尚未验证支持'):
            task._first_transition('bigmap')
        task._flight.hold.assert_called_once_with('m', .05)
        report = task._last_transition_diagnostic
        self.assertEqual(report['status'], 'background_response_unverified')
        self.assertEqual(report['fresh_post_frames'], 3)
        self.assertEqual(report['transport']['queued_messages'], 2)
        self.assertEqual(report['last_post_capture']['screen'], 'world')
        self.assertEqual(report['capture_backend']['active'], 'WGC')
        self.assertTrue(report['attempts'][0]['hold_receipt']['release_confirmed'])
        self.assertTrue(task.finished)

    def test_missing_post_frames_cannot_be_called_game_nonconsumption(self):
        task, _, _ = harness([step(), step(None), step(None)])
        with self.assertRaisesRegex(NavigationError, '截图无新帧.*不能判定游戏是否接收') as caught:
            task._first_transition('bigmap')
        self.assertNotIn('游戏未响应', str(caught.exception))
        report = task._last_transition_diagnostic
        self.assertEqual(report['status'], 'no_post_dispatch_frame')
        self.assertEqual(report['fresh_post_frames'], 0)
        self.assertEqual(report['rejected_frames'], 2)
        self.assertIsNone(report['last_post_capture'])
        self.assertIn('截图缺失', report['last_capture_error'])
        task._flight.hold.assert_called_once()

    def test_no_initial_frame_never_dispatches(self):
        task, _, _ = harness([step(None), step(None)])
        with self.assertRaises(NavigationError):
            task._first_transition('bigmap')
        task._flight.hold.assert_not_called()
        self.assertEqual(task._last_transition_diagnostic['fresh_post_frames'], 0)

    def test_target_from_before_actual_dispatch_return_is_rejected(self):
        task, _, _ = harness([step(delay=.01), step('bigmap', delay=.01, stamp=100.05), step()])
        # 此例只隔离时间边界，不依赖动画时长把旧帧变成过期帧。
        task.MAP_TRANSITION_ANIMATION_SECONDS = 0
        with self.assertRaises(NavigationError):
            task._first_transition('bigmap')
        report = task._last_transition_diagnostic
        self.assertEqual(report['pre_dispatch_frames'], 1)
        self.assertEqual(report['fresh_post_frames'], 1)
        self.assertFalse(any(frame.screen == 'bigmap' for frame in task.classified))
        self.assertGreater(report['attempts'][0]['source_after_perf'], 100.05)
        task._flight.hold.assert_called_once()

    def test_receipt_clock_mapping_does_not_assume_same_origin(self):
        task, _, _ = harness([step(), step('bigmap')])
        task._first_transition('bigmap')
        attempt = task._last_transition_diagnostic['attempts'][0]
        receipt = attempt['hold_receipt']
        self.assertEqual(receipt['clock'], 'monotonic')
        self.assertGreater(receipt['pressed_at'], 1100)
        self.assertAlmostEqual(receipt['pressed_at_perf_bounds'][0], attempt['hold_started_at_perf'])
        self.assertAlmostEqual(receipt['released_at_perf_bounds'][1], attempt['source_after_perf'])
        self.assertGreater(task._last_transition_diagnostic['last_post_capture']['captured_at'],
                           attempt['source_after_perf'])

    def test_identity_cancel_stops_instead_of_becoming_capture_timeout(self):
        task, _, _ = harness([step(), step('cancel'), step('bigmap')])
        with self.assertRaisesRegex(NavigationError, 'process_identity_changed'):
            task._first_transition('bigmap')
        task._flight.hold.assert_called_once()
        report = task._last_transition_diagnostic
        self.assertEqual(report['status'], 'interrupted')
        self.assertEqual(report['rejected_frames'], 0)
        self.assertEqual(report['fresh_post_frames'], 0)

    def test_cancel_during_target_classification_is_not_success(self):
        task, _, _ = harness([step(), step('bigmap')])
        classify = task._diagnostic_screen

        def classify_and_cancel(frame, *, force=False):
            result = classify(frame, force=force)
            if result == 'bigmap':
                task.allowed = False
            return result

        task._diagnostic_screen = classify_and_cancel
        with self.assertRaisesRegex(NavigationError, 'process_identity_changed'):
            task._first_transition('bigmap')
        self.assertEqual(task._last_transition_diagnostic['status'], 'interrupted')
        task._flight.hold.assert_called_once()

    def test_foreground_keeps_bounded_retry_and_accepts_late_target(self):
        task, clock, _ = harness([step(), step(delay=.6), step('bigmap', delay=2.1)], background=False)
        task._first_transition('bigmap')
        self.assertEqual(task._flight.hold.call_count, 2)
        self.assertEqual(task._last_transition_diagnostic['status'], 'confirmed')
        self.assertLess(clock.perf_counter(), 115)
        self.assertEqual(task.loop_calls, [(15, False)])

    def test_foreground_no_response_stops_at_existing_timeout(self):
        task, clock, _ = harness([step()] + [step(delay=2.1) for _ in range(20)], background=False)
        with self.assertRaisesRegex(NavigationError, '画面稳定等待超时'):
            task._first_transition('bigmap')
        self.assertGreater(task._flight.hold.call_count, 1)
        self.assertLess(task._flight.hold.call_count, 8)
        self.assertLessEqual(clock.perf_counter(), 115)
        self.assertTrue(task._last_transition_diagnostic['retry_budget_exhausted'])

    def test_slow_classifier_neither_confirms_nor_counts_expired_source_frames(self):
        for result in ('bigmap', 'world'):
            with self.subTest(result=result):
                task, clock, _ = harness([step(), step(result)])
                classify = task._diagnostic_screen

                def slow_classify(frame, *, force=False):
                    screen = classify(frame, force=force)
                    if task.queued:
                        clock.advance(1.501)
                    return screen

                task._diagnostic_screen = slow_classify
                with self.assertRaisesRegex(NavigationError, '截图无新帧'):
                    task._first_transition('bigmap')
                report = task._last_transition_diagnostic
                self.assertEqual(report['max_frame_age_seconds'], 1.5)
                self.assertEqual(report['status'], 'no_post_dispatch_frame')
                self.assertEqual(report['fresh_post_frames'], 0)
                self.assertEqual(report['fresh_world_post_frames'], 0)
                self.assertEqual(report['rejected_frames'], 1)
                self.assertIsNone(report['last_post_capture'])
                self.assertFalse(report['last_capture']['fresh_after_classification'])
                task._flight.hold.assert_called_once()

    def test_dispatch_error_mock_receipt_is_native_json_and_preserves_original_error(self):
        for receipt in (Mock(), SimpleNamespace(
                key=Mock(), requested=float('nan'), pressed_at=True,
                released_at=float('inf'), release_confirmed=1, reason=object(),
                held_seconds=Mock())):
            with self.subTest(receipt_type=type(receipt).__name__):
                task, _, _ = harness([step()])
                task._flight.last_hold = receipt
                task._flight.hold.side_effect = NavigationError('派发阶段拒绝')
                with self.assertRaisesRegex(NavigationError, '派发阶段拒绝'):
                    task._first_transition('bigmap')
                report = task._last_transition_diagnostic
                saved = report['attempts'][0]['hold_receipt']
                self.assertEqual(report['status'], 'interrupted')
                self.assertEqual(set(saved['invalid_fields']), {
                    'key', 'requested', 'pressed_at', 'released_at',
                    'release_confirmed', 'reason', 'held_seconds'})
                for name in saved['invalid_fields']:
                    self.assertIsNone(saved[name])
                json.dumps(report, allow_nan=False)
                self.assertEqual(report['fresh_post_frames'], 0)
                task._flight.hold.assert_called_once()

    def test_background_has_no_foreground_or_global_fallback(self):
        task, _, _ = harness([step(), step()])
        with self.assertRaises(NavigationError):
            task._first_transition('bigmap')
        task._force_foreground.assert_not_called()
        task.get_game_hwnd.assert_not_called()
        task.send_key.assert_not_called()
        task._first_fresh_frame.assert_not_called()
        self.assertEqual(task._last_transition_diagnostic['transport']['backend'], 'win32_post_message')

    def test_denied_hold_never_retries_or_claims_unresponsive_game(self):
        task, _, _ = harness([step(), step('bigmap')])
        task._flight.hold.side_effect = None
        task._flight.hold.return_value = False
        with self.assertRaisesRegex(NavigationError, '地图切换被中断'):
            task._first_transition('bigmap')
        task._flight.hold.assert_called_once()
        report = task._last_transition_diagnostic
        self.assertEqual(report['status'], 'interrupted')
        self.assertFalse(report['attempts'][0]['accepted'])
        self.assertEqual(report['transport']['queued_messages'], 0)


if __name__ == '__main__':
    unittest.main()
