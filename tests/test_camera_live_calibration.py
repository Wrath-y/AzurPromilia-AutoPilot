"""仅用内存/临时合成 summary 核对离线分析，不导入导航或真实输入通道。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.camera_live_calibration import coast_after_release, main, report, run_units, steady_speed_windows


def position(at, x, **fields):
    return dict(event='position_accepted', at=at, x=x, y=0., tier='trusted', **fields)


def pulse(pressed=0., released=1., key='W', **fields):
    return dict(event_type='direction_end', key=key, pressed_at=pressed, released_at=released,
                release_confirmed=True, **fields)


def summary(events, pulses=None):
    # 合成时钟明确同域，不把生产 monotonic 静默当作 perf_counter。
    return dict(camera_steering=dict(events=events), pulses_time_domain='perf_counter',
                pulses=[pulse()] if pulses is None else pulses)


class CoastEvidenceTests(unittest.TestCase):
    def test_next_actual_W_cuts_even_before_forward_event_and_without_end(self):
        data = summary([position(1., 0.), position(2., 10.), position(3., 30.),
                        position(4., 100.), dict(event='forward_start', at=3.5),
                        dict(event='turn_stop_settled', at=5.)],
                       [pulse(), dict(event_type='hold_window', key='W', pressed_at=3., released_at=None)])
        row = coast_after_release(data)[0]
        self.assertEqual((row['end'], row['ended_by'], row['coast_world']), (3., 'next_W_start', 30.))
        self.assertEqual(row['coast_seconds'], 2.)
        self.assertTrue(row['censored'])
        self.assertIsNone(row['settle_seconds'])

    def test_forward_event_alone_cuts_later_flight(self):
        data = summary([position(1., 0.), position(2., 10.), dict(event='forward_start', at=2.5),
                        position(3., 999.), dict(event='turn_stop_settled', at=4.)])
        row = coast_after_release(data)[0]
        self.assertEqual((row['end'], row['coast_world'], row['ended_by']), (2.5, 10., 'forward_start'))

    def test_actual_S_is_separate_from_natural_coast(self):
        data = summary([position(1., 0.), position(2., 10.), position(3., 20.),
                        position(4., 18.), position(5., 100.)],
                       [pulse(), pulse(3., 4., 'S')])
        rows = coast_after_release(data)
        self.assertEqual(len(rows), 1, 'S 松键不能作为另一条 W 滑行')
        row = rows[0]
        self.assertEqual((row['end'], row['coast_world'], row['ended_by']), (3., 20., 'S_start'))
        self.assertEqual(row['brake_intervals'][0]['distance_world'], 2.)
        self.assertEqual(row['brake_intervals'][0]['end'], 4.)
        self.assertFalse(row['observed_stop'])
        self.assertIsNone(row['settle_seconds'])

    def test_brake_request_is_only_a_censored_boundary(self):
        data = summary([position(1., 0.), position(2., 10.),
                        dict(event='stop_brake_tap', at=2.2, held_seconds=.12),
                        position(3., 80.), dict(event='turn_stop_settled', at=4.)])
        row = coast_after_release(data)[0]
        self.assertEqual((row['end'], row['coast_world']), (2.2, 10.))
        self.assertEqual(row['brake_intervals'], [])
        self.assertEqual(row['brake_requests'][0]['interval'], 'unknown')
        self.assertTrue(row['braked'])
        self.assertFalse(row['observed_stop'])
        self.assertTrue(row['censored'])

    def test_zero_release_is_valid_and_boundary_has_no_tolerance_leak(self):
        data = summary([position(-.01, -999.), position(0., 0.), position(.5, 10.),
                        position(1.001, 999.)], [pulse(0., 0.)])
        row = coast_after_release(data, horizon=1.)[0]
        self.assertEqual(row['hold_seconds'], 0.)
        self.assertEqual(row['coast_world'], 10.)
        self.assertEqual(row['coast_seconds'], .5)
        self.assertEqual(row['end'], 1.)

    def test_horizon_and_original_marks_use_earliest_not_first_in_list(self):
        data = summary([position(1., 0.), position(2., 10.), position(4., 999.),
                        dict(event='turn_stop_settled', at=8.),
                        dict(event='reanchor_requested', at=3.)])
        row = coast_after_release(data, horizon=6.)[0]
        self.assertEqual((row['end'], row['ended_by']), (3., 'reanchor_requested'))
        self.assertFalse(row['observed_stop'])
        row = coast_after_release(data, horizon=1.5)[0]
        self.assertEqual(row['end'], 2.5)
        self.assertIsNone(row['ended_by'])
        self.assertIn('horizon', row['censoring'])

    def test_future_duplicate_and_reversed_capture_are_not_sorted_into_evidence(self):
        data = summary([position(1., 0., frame_id='a'),
                        position(1.1, 999., captured_at=1.9),
                        position(1.2, 999., observed_at=1.1),
                        position(1.5, 999., frame_id='a'),
                        position(2., 10., frame_id='b'), position(2., 999., frame_id='c'),
                        position(1.8, 999., frame_id='d'), position(3., 20., frame_id='e')])
        original = copy.deepcopy(data)
        row = coast_after_release(data, horizon=3.)[0]
        self.assertEqual((row['points'], row['coast_world']), (3, 20.))
        for warning in ('invalid_or_future_capture', 'duplicate_capture_id', 'duplicate_or_reversed_capture_time'):
            self.assertIn(warning, row['warnings'])
        self.assertEqual(data, original)

    def test_two_independent_captures_required_and_no_stop_inference(self):
        for points in ([], [position(1., 0.)], [position(1., 0.), position(1., 10.)],
                       [position(1., 0., frame_id=7), position(2., 10., frame_id=7)]):
            with self.subTest(points=points):
                row = coast_after_release(summary(points))[0]
                self.assertIsNone(row['coast_world'])
                self.assertIsNone(row['coast_seconds'])
                self.assertIn('insufficient_independent_captures', row['censoring'])
        for mark in (None, 'turn_stop_wait_exhausted', 'bigmap_anchor_accepted'):
            events = [position(1., 0.), position(2., 10.), position(3., 10.)]
            if mark:
                events.append(dict(event=mark, at=4.))
            row = coast_after_release(summary(events))[0]
            self.assertEqual(row['coast_seconds'], 1.)
            self.assertFalse(row['observed_stop'])
            self.assertIsNone(row['settle_seconds'])

    def test_observed_settle_is_separate_from_last_moving_capture(self):
        row = coast_after_release(summary([position(1., 0.), position(2., 10.), position(3., 10.),
                                           dict(event='turn_stop_settled', at=3.5, samples=3)]))[0]
        self.assertEqual(row['coast_seconds'], 1.)
        self.assertEqual(row['settle_seconds'], 2.5)
        self.assertTrue(row['observed_stop'])
        self.assertFalse(row['censored'])

    def test_raw_production_clocks_are_unknown_even_when_numbers_look_aligned(self):
        data = summary([position(1., 0.), position(2., 10.)])
        del data['pulses_time_domain']
        row = coast_after_release(data)[0]
        self.assertEqual(row['hold_seconds'], 1.)
        self.assertEqual(row['alignment'], 'unknown')
        self.assertEqual(row['pulse_time_domain'], 'monotonic')
        self.assertIn('raw monotonic', row['time_source'])
        self.assertIsNone(row['coast_world'])
        self.assertEqual(steady_speed_windows(data), [])
        data['pulses_time_domain'] = 'perf_counter'
        data['pulses'][0]['time_domain'] = 'monotonic'
        self.assertIsNone(coast_after_release(data)[0]['coast_world'])

    def test_explicit_run_clock_bridge_converts_offset_500_without_mutation(self):
        data = summary([position(1., 0.), position(2., 10.), position(3., 20.), position(4., 999.)],
                       [pulse(500., 501.), pulse(503., 504.)])
        del data['pulses_time_domain']
        data['camera_steering']['clock_domains'] = dict(events='perf_counter', pulses='monotonic',
                                                      monotonic_minus_perf_counter=500.)
        original = copy.deepcopy(data)
        row = coast_after_release(data)[0]
        self.assertEqual((row['start'], row['end'], row['coast_world']), (1., 3., 20.))
        self.assertEqual(row['alignment'], 'explicit_clock_bridge')
        self.assertEqual(row['raw_pulse_time_domain'], 'monotonic')
        self.assertIn('monotonic_minus_perf_counter', row['time_source'])
        self.assertEqual(data, original)
        data['camera_steering']['clock_domains']['monotonic_minus_perf_counter'] = float('nan')
        self.assertIsNone(coast_after_release(data)[0]['coast_world'])

    def test_only_current_route_pulses_are_used(self):
        data = summary([position(1., 0.), position(2., 10.), position(3., 20.)],
                       [pulse(100., 101., route_id='earlier'), pulse(0., 1., route_id='current'),
                        pulse(1.5, 2.5, route_id='earlier'), pulse(1.6, 2.6)])
        data['camera_steering']['route_id'] = 'current'
        data['camera_steering_routes'] = [dict(route_id='earlier'), data['camera_steering']]
        rows = coast_after_release(data)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['coast_world'], 20.)
        self.assertIn('other_or_unknown_route_pulse_excluded', rows[0]['warnings'])

    def test_duplicate_release_dedupes_and_reversed_pulses_invalidate(self):
        data = summary([position(1., 0.), position(2., 10.)], [pulse(), pulse()])
        self.assertEqual(len(coast_after_release(data)), 1)
        self.assertIn('duplicate_pulse_release', coast_after_release(data)[0]['warnings'])
        data['pulses'] = [pulse(3., 4.), pulse()]
        rows = coast_after_release(data)
        self.assertTrue(all(r['coast_world'] is None for r in rows))
        self.assertIn('reversed_pulse_start', rows[0]['warnings'])
        data['pulses'] = [pulse(2., 1.)]
        self.assertIsNone(coast_after_release(data)[0]['hold_seconds'])


class UnitsAndOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='camera-live-calibration-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root/'input'
        self.input.mkdir()
        self.path = self.input/'summary.json'
        self.data = summary([dict(event='forward_start', at=0.)] +
                            [position(1.2+.4*i, 20.*(1.2+.4*i)) for i in range(8)],
                            [pulse(0., 5.)])
        self.data['hud_samples'] = [dict(speed=100.)]
        self.data['camera_steering']['navigation'] = dict(effective_config=dict(units=4.))
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.data), encoding='utf-8')

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main([str(self.path), *map(str, args)])

    def test_run_units_and_override_change_ratio_without_mutating_input(self):
        before = self.path.read_bytes()
        run = report([self.path])['runs'][0]
        self.assertEqual(run['units'], 4.)
        self.assertEqual(run['units_source'], 'camera_steering.navigation.effective_config.units')
        self.assertAlmostEqual(run['speeds'][0]['mps_per_panel'], .05)
        run = report([self.path], units=2.)['runs'][0]
        self.assertEqual(run['units_source'], 'override')
        self.assertAlmostEqual(run['speeds'][0]['mps_per_panel'], .1)
        target = self.root/'override.json'
        self.assertEqual(self.cli('--units', 2., '--json', target), 0)
        self.assertEqual(json.loads(target.read_text(encoding='utf-8'))['runs'][0]['units'], 2.)
        self.assertEqual(self.path.read_bytes(), before)

    def test_explicit_unit_paths_precedence_and_declared_fallback(self):
        for data, expected in (
                (dict(navigation=dict(effective_config=dict(units=5.)), config=dict(units=6.)), 5.),
                (dict(calibration_strategy=dict(units_per_meter=6.), config=dict(units=7.)), 6.),
                (dict(config={'米↔单位换算': 7.}), 7.),
                (dict(units_per_meter=8.), 8.)):
            with self.subTest(data=data):
                self.assertEqual(run_units(data)[0], expected)
        self.data['camera_steering'].pop('navigation')
        self.save()
        run = report([self.path])['runs'][0]
        self.assertEqual(run['units'], 3.275)
        self.assertTrue(run['units_source'].startswith('fallback:'))
        self.assertIn('run_units_missing_using_declared_fallback', run['warnings'])

    def test_invalid_units_rejected_for_run_API_and_CLI(self):
        for invalid in (0., -1., float('nan'), float('inf'), -float('inf'), True, '4', None):
            with self.subTest(invalid=invalid):
                self.data['camera_steering']['navigation']['effective_config']['units'] = invalid
                self.save()
                with self.assertRaises(ValueError):
                    report([self.path])
                if invalid is not None:
                    with self.assertRaises(ValueError):
                        report([], units=invalid)
        for invalid in ('0', '-1', 'nan', 'inf', '-inf'):
            with self.subTest(cli=invalid), self.assertRaises(SystemExit) as error:
                self.cli('--units='+invalid, '--json', self.root/'invalid.json')
            self.assertEqual(error.exception.code, 2)
        self.assertFalse((self.root/'invalid.json').exists())

    def test_existing_source_and_input_directory_outputs_are_not_overwritten(self):
        existing = self.root/'existing.json'
        existing.write_bytes(b'keep original')
        before = self.path.read_bytes()
        for target in (existing, self.path, self.input/'new.json'):
            with self.subTest(target=target), self.assertRaises(SystemExit) as error:
                self.cli('--json', target)
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(existing.read_bytes(), b'keep original')
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse((self.input/'new.json').exists())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(self.input), '--json', str(self.input/'new.json')])

    def test_output_creation_is_exclusive_if_target_appears_after_check(self):
        target = self.root/'race.json'
        original_report = report

        def concurrent_output(*args, **kwargs):
            result = original_report(*args, **kwargs)
            target.write_bytes(b'created after check')
            return result

        with patch('tools.camera_live_calibration.report', side_effect=concurrent_output):
            with self.assertRaises(SystemExit):
                self.cli('--json', target)
        self.assertEqual(target.read_bytes(), b'created after check')

    def test_speed_fit_stops_at_next_forward_start(self):
        events = self.data['camera_steering']['events']
        # 边界事件可因生产批量发布出现在采集记录之后，不能按列表首项选截止。
        events.extend([dict(event='forward_start', at=3.), dict(event='camera_stop', at=5.)])
        self.data['pulses'] = [pulse(0., 2.9), pulse(3., 5.)]
        windows = steady_speed_windows(self.data, settle=.1, min_span=.2, min_points=2)
        self.assertEqual(len(windows), 2)
        self.assertLessEqual(windows[0]['span'], 3.-1.2)
        self.assertEqual(windows[1]['start'], 3.)
        self.assertTrue(all(abs(window['speed_world']-20.) < 1e-6 for window in windows))

    def test_speed_owner_skew_and_duplicate_heartbeat_do_not_cut_itself(self):
        for skew in (-.02, .02):
            with self.subTest(skew=skew):
                self.data['camera_steering']['events'][0]['epoch'] = 7
                self.data['pulses'] = [dict(event_type='hold_window', key='W', pressed_at=skew, epoch=7),
                                       pulse(skew, 5., epoch=7)]
                windows = steady_speed_windows(self.data)
                self.assertEqual(len(windows), 1)
                self.assertEqual(windows[0]['start'], skew)
                self.assertAlmostEqual(windows[0]['speed_world'], 20.)
        self.data['camera_steering']['events'][0].pop('epoch')
        self.assertEqual(steady_speed_windows(self.data), [], '正向偏差无 owner 证据不能猜配对')

    def test_speed_fit_uses_independent_ordered_captures(self):
        events = self.data['camera_steering']['events']
        events.insert(3, position(2., 999., observed_at=1.9))
        events.insert(5, position(1.6, 999.))
        events.insert(7, position(1.5, 999.))
        speed = steady_speed_windows(self.data)[0]
        self.assertAlmostEqual(speed['speed_world'], 20.)
        self.data['camera_steering']['events'] = [events[0]] + [position(2., x) for x in range(10)]
        self.assertEqual(steady_speed_windows(self.data), [])


if __name__ == '__main__':
    unittest.main()
