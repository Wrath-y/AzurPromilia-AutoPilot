"""短时响应入口回归；所有时钟、设备和图像为替身，不调用输入或 capture。"""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from src.map.camera_response_probe import (MockClock, MockFlight, ProbeConfig, run_probe, simulate,
                                           MAX_BUFFER_BYTES, MAX_FRAMES, analyze_response,
                                           stable_tail, summarize_responses)
from tools import camera_response_probe as cli


class Observer:
    def __init__(self, clock, delay=.01):
        self.clock, self.delay, self.calls = clock, delay, 0
        self.change = lambda row: None

    def __call__(self):
        captured = self.clock.perf_counter()
        self.clock.sleep(self.delay)
        self.calls += 1
        row = dict(sequence=self.calls, captured_at=captured, processed_at=self.clock.perf_counter(),
                   foreground=True, world=True, airborne=True, cancelled=False,
                   role=dict(heading=90., source='mock:minimap_arrow', uncertainty_deg=12.),
                   position=dict(status='unavailable'))
        self.change(row)
        return row


class ProbeTests(unittest.TestCase):
    def run_case(self, case='yaw', delay=.01, change=None, flight_class=MockFlight, storage=None, **kw):
        clock = MockClock()
        observer = Observer(clock, delay)
        if change:
            observer.change = change
        flight = flight_class(clock)
        report = run_probe(ProbeConfig(case, **kw), flight, observer, clock, sleep=clock.sleep, storage=storage)
        return report, flight, observer

    def test_three_cases_and_actual_release_order(self):
        for case in ('coast', 'brake', 'yaw'):
            with self.subTest(case=case):
                report, flight, observer = self.run_case(case)
                self.assertEqual(report['stop_reason'], 'completed')
                self.assertTrue(report['simulation'])
                self.assertFalse(report['automatic_calibration'])
                self.assertFalse(report['observed_stop'])
                self.assertEqual(flight.yaws, int(case == 'yaw'))
                self.assertTrue(flight.closed)
                w = report['forward_receipts'][-1]
                self.assertTrue(w['release_confirmed'])
                self.assertLessEqual(w['released_at']-w['pressed_at'], 1.6+1e-8)
                s = [p['receipt'] for p in report['pulses'] if p['key'] == 'S']
                self.assertEqual(len(s), int(case == 'brake'))
                if s:
                    self.assertGreaterEqual(s[0]['pressed_at'], w['released_at'])
                    self.assertLessEqual(s[0]['held_seconds'], .5)
                self.assertLess(report['before_W']['captured_at'], w['pressed_at']-7.)
                self.assertEqual(len(report['observations']), observer.calls)

    def test_slow_observer_does_not_repeat_capture_in_guard_or_extend_deadline(self):
        for delay in (.3, .5):
            report, flight, observer = self.run_case(delay=delay, w_seconds=2.)
            self.assertEqual(report['stop_reason'], 'completed')
            self.assertEqual(flight.yaws, int(delay == .3))
            self.assertLess(observer.calls, 23)
            if delay == .5:
                self.assertEqual(report['measurement_status'], 'insufficient_window')
            w = report['forward_receipts'][-1]
            self.assertLessEqual(w['released_at'], w['deadline'])
        report, flight, _ = self.run_case(delay=.3, w_seconds=.2)
        self.assertEqual(report['stop_reason'], 'completed')
        self.assertEqual(report['measurement_status'], 'insufficient_window')
        self.assertEqual(flight.yaws, 0)
        self.assertAlmostEqual(report['forward_receipts'][-1]['released_at']-
                               report['forward_receipts'][-1]['pressed_at'], .2)

    def test_yaw_dispatch_crossing_deadline_is_committed_once(self):
        class SlowYaw(MockFlight):
            def camera_yaw_moving(self, pixels, *, screen_guard):
                accepted = super().camera_yaw_moving(pixels, screen_guard=screen_guard)
                self.clock.sleep(2.)
                self.last_yaw_dispatch['authorization_ended'] = True
                return accepted
        report, flight, _ = self.run_case(flight_class=SlowYaw)
        self.assertEqual(report['stop_reason'], 'completed')
        self.assertEqual(flight.yaws, 1)
        self.assertEqual(sum(e['event'] == 'yaw_committed' for e in report['events']), 1)
        self.assertFalse(any(p['key'] == 'S' for p in report['pulses']))
        self.assertAlmostEqual(report['forward_receipts'][-1]['released_at'],
                               report['forward_receipts'][-1]['deadline'])

    def test_cancel_focus_and_old_capture_never_resume_or_brake(self):
        for key, value in (('cancelled', True), ('foreground', False), ('world', False),
                           ('airborne', False), ('sequence', 1), ('captured_at', -1.)):
            def change(row):
                if row['sequence'] == 3:
                    row[key] = value
            report, flight, _ = self.run_case('brake', change=change)
            self.assertNotEqual(report['stop_reason'], 'completed')
            self.assertTrue(flight.closed)
            self.assertTrue(report['forward_receipts'][-1]['release_confirmed'])
            self.assertFalse(any(p['key'] == 'S' for p in report['pulses']))

    def test_exceptions_and_keyboard_interrupt_release_before_storage(self):
        for error in (RuntimeError('observer failed'), KeyboardInterrupt()):
            def change(row):
                if row['sequence'] == 2:
                    raise error
            clock, observer = MockClock(), None
            flight = MockFlight(clock)
            observer = Observer(clock)
            observer.change = change
            saved = []
            def storage(report, frames):
                self.assertTrue(flight.closed)
                self.assertFalse(flight.record['forward_owned'])
                saved.append(report)
            report = run_probe(ProbeConfig('brake'), flight, observer, clock, sleep=clock.sleep, storage=storage)
            self.assertEqual(len(saved), 1)
            self.assertNotEqual(report['stop_reason'], 'completed')

    def test_image_buffer_preserves_action_and_after_frames(self):
        class Image:
            nbytes = 6 * 1024**2
            def copy(self):
                return Image()
        saved = []
        report, _, _ = self.run_case(w_seconds=2., change=lambda row: row.update(image=Image()),
                                    storage=lambda report, frames: saved.extend(frames))
        self.assertEqual(report['stop_reason'], 'completed')
        self.assertLessEqual(len(saved), MAX_FRAMES)
        self.assertLessEqual(report['buffer']['bytes'], MAX_BUFFER_BYTES)
        phases = {report['observations'][index]['phase'] for index, _ in saved}
        self.assertTrue({'before_W', 'during_W', 'after_W'} <= phases)
        self.assertEqual(saved[0][0], 0)

    def test_default_cli_mock_help_and_no_runtime(self):
        with patch.object(cli, 'run_real', side_effect=AssertionError('real forbidden')):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(['--case', 'yaw']), 0)
            result = json.loads(output.getvalue())
            self.assertTrue(result['simulation'])
            self.assertIsNone(result['output'])
            self.assertEqual(result['report']['buffer']['frames'], 0)
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as ended:
                cli.main(['--help'])
            self.assertEqual(ended.exception.code, 0)

    def test_output_is_exclusive_and_mock_label_is_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'probe'
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['--case', 'coast', '--simulate', '--output', str(target)]), 0)
            raw = (target/'report.json').read_bytes()
            self.assertTrue(json.loads(raw)['simulation'])
            with self.assertRaises(ValueError):
                cli.save_run(target, {}, [])
            self.assertEqual(raw, (target/'report.json').read_bytes())
            with self.assertRaises(ValueError):
                cli.output_path(cli.ROOT/'configs'/'response-forbidden')

    def test_real_adapter_uses_only_fake_dependencies_and_overrides_run(self):
        clock, calls = MockClock(), []
        def module(**values):
            return types.SimpleNamespace(**values)
        class Image:
            shape, nbytes = (1080, 1920, 3), 6 * 1024**2
            def copy(self):
                return Image()
        class OCR:
            status = {'last_call': 'ok'}
            def __init__(self, **kwargs):
                calls.append(('ocr', kwargs))
            def initialize(self):
                return True
        class Matcher:
            def __init__(self, directory):
                pass
            def get_template(self, feature):
                return object(), None
        class Reader:
            minimap = object()
            def __init__(self, root):
                pass
            def read(self, frame, *, source):
                return module(to_dict=lambda: dict(heading=90., source=source, uncertainty_deg=12.))
        class Task:
            def __init__(self, **kwargs):
                self.config, self.exit_event = module(auto_save=True), module(is_set=lambda: False)
                self.paused, self.enabled, self.sequence = False, False, 0
                calls.append(('config', self._config_path()))
            def get_feature_by_resolution(self, value):
                return value
            def next_frame(self):
                self.sequence += 1
                clock.sleep(.02)
                return Image()
            def metadata_for_frame(self, frame):
                return module(timestamp=clock.perf_counter(), sequence=self.sequence)
            def _classify_screen(self, frame, *, force):
                return module(kind='world', source='ocr')
            def _world_hud_score(self, frame):
                return .99
            def run(self):
                self.fail('必须覆盖生产run')
        class Runner:
            cleanup_error = None
            def __init__(self, task):
                self.task, self.thread = task, module(is_alive=lambda: False)
            def start(self):
                calls.append(('start', clock.perf_counter()))
                self.task.enabled = True
                self.task.run()
                return True
            def stop(self, timeout):
                calls.append(('stop', timeout))
                self.task.enabled = False
                return True
        fake_modules = {
            'skibo.desktop': module(is_admin=lambda: True),
            'src.core.task_engine': module(TaskRunner=Runner),
            'src.core.ocr': module(OCREngine=OCR),
            'src.core.template_matcher': module(TemplateMatcher=Matcher),
            'src.data.main_hud': module(MAIN_HUD_FEATURE='world'),
            'src.image.character_heading': module(CharacterHeadingReader=Reader),
            'src.image.flight_pixel_detector': module(detect_flight_pixels=lambda image: module(status='airborne')),
            'src.interaction.flight': module(FlightController=lambda task: MockFlight(clock),
                                              game_input_allowed=lambda task: task.enabled),
            'src.tasks.onetime.special_kibo_scan_task': module(SpecialKiboScanTask=Task),
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules', fake_modules), \
                patch.object(cli, 'time', clock), redirect_stdout(io.StringIO()):
            report, frames = cli.run_real(ProbeConfig('yaw', simulation=False), Path(directory))
        self.assertEqual(report['stop_reason'], 'completed')
        self.assertFalse(report['simulation'])
        self.assertTrue(report['task_cleanup']['task_runner_stopped'])
        self.assertIn(('start', 105.), calls)
        self.assertTrue(next(value for kind, value in calls if kind == 'config').endswith('SpecialKiboScanTask.json'))
        self.assertTrue(frames)
        self.assertTrue(report['observations'][0]['foreground'])
        self.assertIn('recognition_seconds', report['observations'][0])
        self.assertEqual(report['observations'][0]['role']['source'], 'minimap_arrow')
        from src.image.world_frame_guard import WorldHudEvidence
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules', fake_modules), \
                patch.object(cli, 'time', clock), redirect_stdout(io.StringIO()), \
                patch.object(Task, '_world_hud_score', return_value=.47), \
                patch('src.image.world_frame_guard.check_world_hud',
                      return_value=WorldHudEvidence(True, .98, 1., (2, 2), 'structure_and_white_core')):
            rescued, _ = cli.run_real(ProbeConfig('yaw', simulation=False), Path(directory))
            self.assertEqual(rescued['stop_reason'], 'completed')
            self.assertTrue(rescued['observations'][0]['world_evidence']['structure']['accepted'])
            self.assertEqual(rescued['observations'][0]['world_template_score'], .47)
            with patch.object(Task, '_classify_screen', return_value=module(kind='bigmap', source='ocr')):
                denied, _ = cli.run_real(ProbeConfig('yaw', simulation=False), Path(directory))
            self.assertEqual(denied['stop_reason'], 'world_denied')
            self.assertFalse(denied['forward_receipts'])
            fake_modules['src.image.flight_pixel_detector'].detect_flight_pixels = lambda frame: module(status='grounded')
            denied, _ = cli.run_real(ProbeConfig('yaw', simulation=False), Path(directory))
            self.assertEqual(denied['stop_reason'], 'airborne_denied')
            self.assertFalse(denied['forward_receipts'])

    def test_real_setup_denies_non_admin_before_engine_import(self):
        with patch.dict('sys.modules', {'skibo.desktop': types.SimpleNamespace(is_admin=lambda: False)}):
            report, frames = cli.run_real(ProbeConfig('yaw', simulation=False), Path('unused'))
        self.assertIn('管理员', report['stop_reason'])
        self.assertEqual(frames, [])
        self.assertEqual(report['task_cleanup'], {})

    def test_baseline_denial_and_failed_yaw_do_not_send_followup(self):
        report, flight, _ = self.run_case(change=lambda row: row['role'].update(heading=None))
        self.assertEqual(report['stop_reason'], 'role_unavailable')
        self.assertIsNone(flight.record)
        class RejectedYaw(MockFlight):
            def camera_yaw_moving(self, pixels, *, screen_guard):
                self.yaws += 1
                self.last_yaw_dispatch = dict(status='unconfirmed')
                return False
        report, flight, _ = self.run_case(flight_class=RejectedYaw)
        self.assertEqual(report['stop_reason'], 'yaw_denied')
        self.assertEqual(flight.yaws, 1)
        self.assertTrue(flight.closed)
        self.assertFalse(any(e['event'] == 'yaw_committed' for e in report['events']))

    def test_unconfirmed_w_release_blocks_s_and_preserves_receipt(self):
        class Unconfirmed(MockFlight):
            def stop_forward(self):
                if self.record:
                    self.record['forward_owned'] = False
            def release_all(self):
                self.stop_forward()
                return False
        report, flight, _ = self.run_case('brake', flight_class=Unconfirmed)
        self.assertIn('W_release_unconfirmed', report['stop_reason'])
        self.assertFalse(any(p['key'] == 'S' for p in report['pulses']))
        self.assertFalse(report['cleanup']['release_all'])
        self.assertTrue(flight.closed)

    def test_limits_are_validated(self):
        for kwargs in (dict(w_seconds=2.01), dict(observe_seconds=6.01), dict(wall_seconds=12.01),
                       dict(yaw_degrees=61), dict(pixels_per_degree=float('nan')), dict(simulation=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ProbeConfig('yaw', **kwargs)
        with self.assertRaises(ValueError):
            simulate(ProbeConfig('coast', simulation=False))


class ResponseQualityTests(unittest.TestCase):
    def report(self, requested=45., delta=50., uncertainty=2., stop='completed'):
        def row(seq, at, heading):
            return dict(sequence=seq, captured_at=at, processed_at=at+.05, observed_at=at+.05,
                        phase='after_W', foreground=True, world=True, airborne=True, cancelled=False,
                        role=dict(heading=heading % 360., uncertainty_deg=uncertainty, source='minimap_arrow'))
        observations = [row(1, -.1, 90.), row(2, .05, 90.), row(3, .25, 90.), row(4, .45, 90.),
                        row(5, .7, 90.+delta*.4), row(6, .9, 90.+delta*.7),
                        row(7, 1.1, 90.+delta), row(8, 1.3, 90.+delta), row(9, 1.5, 90.+delta),
                        row(10, 1.8, 90.+delta), row(11, 2.2, 90.+delta)]
        return dict(case='yaw', simulation=False, stop_reason=stop,
                    probe_version='response-stability-v2', dispatch_protocol='synthetic_fixed',
                    config={'yaw_degrees': requested, 'pixels_per_degree': 15., 'w_seconds': 2.},
                    clock_domains={'monotonic_minus_perf_counter': 7.}, observations=observations,
                    cleanup={'release_all': True, 'close': True},
                    forward_receipts=[dict(pressed_at=7., released_at=9., release_confirmed=True, forward_owned=False)],
                    events=[dict(event='yaw_dispatch', at=.6, accepted=True,
                                 dispatch=dict(at=.5, mouse_dx=-round(requested*15), status='dispatched'))])

    def test_valid_role_response_requires_W_tail_not_processing_phase(self):
        report = self.report()
        # 原帧在W内，处理跨释放；仍能用capture确认，不看after_W标签。
        report['observations'][-2].update(processed_at=2.1, observed_at=2.1)
        result = analyze_response(report)
        self.assertEqual(result['measurement_status'], 'usable_role_response')
        self.assertAlmostEqual(result['role_delta_deg'], 50.)
        self.assertAlmostEqual(result['apparent_pixels_per_degree'], 13.5)
        self.assertNotIn(11, result['tail']['frame_sequences'])

    def test_W_off_platform_and_one_final_W_frame_do_not_prove_convergence(self):
        report = self.report()
        for row, angle in zip(report['observations'][4:10], (100., 115., 125., 130., 135., 140.)):
            row['role']['heading'] = angle
        for i in range(20):
            report['observations'].append(dict(report['observations'][-1], sequence=12+i,
                captured_at=2.4+i*.2, processed_at=2.45+i*.2, observed_at=2.45+i*.2))
        self.assertEqual(analyze_response(report)['measurement_status'], 'not_converged')
        self.assertIsNone(analyze_response(report)['apparent_gain'])

    def test_later_W_motion_revokes_earlier_stable_tail(self):
        report = self.report()
        report['observations'][-2]['role']['heading'] = 155.
        self.assertEqual(analyze_response(report)['measurement_status'], 'not_converged')

    def test_no_response_is_not_successful_follow(self):
        self.assertEqual(analyze_response(self.report(delta=0.))['measurement_status'], 'no_resolvable_response')

    def test_unstable_pre_W_baseline_and_missing_release_fail(self):
        report = self.report()
        report['observations'][2]['role']['heading'] = 110.
        self.assertEqual(analyze_response(report)['measurement_status'], 'baseline_unstable')
        report = self.report()
        report['forward_receipts'][0]['release_confirmed'] = False
        self.assertEqual(analyze_response(report)['measurement_status'], 'invalid_evidence')

    def test_capture_duplicates_staleness_and_cancel_never_gain(self):
        for change in ({'sequence': 3}, {'captured_at': .2}, {'processed_at': 2., 'observed_at': 2.},
                       {'cancelled': True}, {'foreground': False}):
            report = self.report()
            report['observations'][3].update(change)
            self.assertEqual(analyze_response(report)['measurement_status'], 'invalid_evidence')
        self.assertEqual(analyze_response(self.report(stop='cancelled'))['measurement_status'], 'execution_incomplete')

    def test_circular_tail_and_uncertainty_interval(self):
        report = self.report()
        for row in report['observations'][:4]:
            row['role']['heading'] = {1: 359., 2: 358., 3: 0., 4: 1.}[row['sequence']]
        tail = stable_tail(report['observations'][1:4])
        self.assertAlmostEqual(tail['spread_deg'], 3.)
        self.assertTrue(tail['heading'] < 2. or tail['heading'] > 358.)
        self.assertEqual(analyze_response(self.report(delta=30., uncertainty=17.))['measurement_status'],
                         'direction_or_magnitude_uncertain')

    def test_unstable_live_baseline_sends_no_yaw(self):
        clock = MockClock()
        observer = Observer(clock)
        observer.change = lambda row: row['role'].update(heading=(row['sequence']*20.) % 360.)
        flight = MockFlight(clock)
        result = run_probe(ProbeConfig('yaw', w_seconds=2.), flight, observer, clock, sleep=clock.sleep)
        self.assertEqual(result['measurement_status'], 'baseline_unstable')
        self.assertEqual(flight.yaws, 0)
        self.assertLessEqual(result['forward_receipts'][-1]['released_at'], flight.record['deadline'])

    def test_two_amplitudes_separate_candidate_models_without_certifying_either(self):
        for model in ('proportional', 'fixed_loss'):
            reports = []
            for sign in (1, -1):
                for amplitude in (30., 60.):
                    delta = sign*(amplitude*1.3 if model == 'proportional' else amplitude-10.)
                    reports.append((str((sign, amplitude)), self.report(sign*amplitude, delta, .1)))
            result = summarize_responses(reports)
            self.assertEqual(result['conclusion'], 'four_conditions_available_but_model_not_identified')
            for item in result['model_comparison']:
                self.assertEqual(item['proportional_model_compatible'], model == 'proportional')
                self.assertEqual(item['unit_gain_fixed_loss_compatible'], model == 'fixed_loss')
        # 较宽误差可同时解释两种模型，不能挑一个写回配置。
        reports = [('a', self.report(30., 40., 8.)), ('b', self.report(60., 70., 8.))]
        result = summarize_responses(reports)['model_comparison'][0]
        self.assertTrue(result['proportional_model_compatible'])
        self.assertTrue(result['unit_gain_fixed_loss_compatible'])

    def test_mixed_protocols_and_unsettled_delayed_trace_cannot_be_fitted(self):
        a, b = self.report(30., 40.), self.report(60., 70.)
        b['config']['pixels_per_degree'] = 12.
        result = summarize_responses([('a', a), ('b', b)])
        self.assertEqual(result['conclusion'], 'incompatible_or_unknown_protocol')
        self.assertEqual(result['model_comparison'], [])
        late = self.report(60., 60.)
        for row in late['observations'][4:]:
            row['role']['heading'] = 90.+min(60., max(0., (row['captured_at']-1.4)*100.))
        self.assertEqual(analyze_response(late)['measurement_status'], 'not_converged')
        self.assertEqual(summarize_responses([('a', a), ('late', late)])['model_comparison'], [])

    def test_readonly_analysis_does_not_modify_report_or_call_real(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'report.json'
            path.write_text(json.dumps(self.report()), encoding='utf-8')
            before = path.read_bytes()
            with patch.object(cli, 'run_real', side_effect=AssertionError('不运行实机')), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(['--analyze', str(path)]), 0)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(json.loads(output.getvalue())['results'][0]['measurement_status'], 'usable_role_response')

    def test_direction_cli_is_single_case_and_reports_quality(self):
        with patch.object(cli, 'run_real', side_effect=AssertionError('不运行实机')), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['--case', 'yaw', '--yaw-degrees', '30', '--direction', 'right']), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result['report']['config']['yaw_degrees'], -30.)
        self.assertEqual(result['report']['config']['w_seconds'], 2.)
        self.assertEqual(result['measurement_status'], 'no_resolvable_response')
        self.assertEqual(sum(e['event'] == 'yaw_committed' for e in result['report']['events']), 1)


if __name__ == '__main__':
    unittest.main()
