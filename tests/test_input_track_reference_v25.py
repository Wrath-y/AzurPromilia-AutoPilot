"""v25 录制比较参考专项；只读历史 JSON＋内存 IO，后续帧明确为 synthetic。"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from src.map.input_timeline import (ComparisonReference, ReplayDenied, build_comparison_reference,
                                    compile_timeline)
from src.tasks import input_track_replay as rt
from src.tasks.input_track_guard import NativeFixHold, ReplayRoom, pose_reading, source_reading
from src.map.daily_patrol import segment_allowed


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'out/flight-observe-24-local-20261120/ready/data'
RUN = 'a06e811bdc6e4222af49609cab6b1a41'
RID = 'rec-05843aad51af-all'
SUMMARY = DATA/f'checkpoints/short_full_patrol/{RUN}/summary.json'
TOKEN = ('mock-v25', 'map', 'recording', 0)


def action(key, start=0., end=2.1, phase='air', *, ident=None):
    return dict(key=key, start=start, end=end, phase=phase, segment=1, id=ident or key)


def source(*, count=22, dt=.1, noise=(10,), axis='y', amplitude=12., keys=('W',)):
    samples = [dict(t=i*dt, x=i*2., y=0., phase='air', segment=1, heading=0.) for i in range(count)]
    for i in noise:
        samples[i][axis] += amplitude
    return dict(version=1, reference_speed=907, duration=samples[-1]['t'],
                turn_source='raw_relative', issues=[], samples=samples,
                intervals=[action(k, end=samples[-1]['t']) for k in keys], turns=[])


def observed(t, xy, *, sigma=.04, seq=1, token=TOKEN, phase='air', world=None, heading=None):
    return rt.Observation(t, xy, sigma, phase, heading, t if world is None else world,
                          source='input_track_sift', frame_seq=seq, frame_id=seq+100,
                          run_id='mock-v25', route_id='recording', map_id='map', token=token)


class ReferenceTests(unittest.TestCase):
    def test_single_and_two_frame_bounce_use_original_flanks_without_changing_raw_or_clock(self):
        for noise in ((10,), (10, 11)):
            raw = source(noise=noise)
            before = deepcopy(raw)
            plan = compile_timeline(raw, [], air_speed=907)
            self.assertEqual(raw, before)
            self.assertEqual(plan.times, tuple(p['t'] for p in raw['samples']))
            self.assertEqual(plan.samples, tuple(raw['samples']))
            self.assertEqual(plan.duration, raw['duration'])
            self.assertEqual([(e.kind, e.value, e.at) for e in plan.edges], [('down', 'W', 0.), ('up', 'W', 2.1)])
            ref = plan.comparison_reference
            self.assertIsInstance(ref, ComparisonReference)
            self.assertEqual(ref.summary()['adjusted_raw_indices'], list(noise))
            for i in noise:
                point = ref.points[i]
                reading = plan.comparison(i*.1)
                self.assertEqual(plan.raw_expected(i*.1), plan.expected(i*.1))
                self.assertEqual(reading.raw_xy, (i*2., 12.))
                self.assertAlmostEqual(reading.reference_xy[0], i*2.)
                self.assertAlmostEqual(reading.reference_xy[1], 0.)
                self.assertEqual(reading.source, 'source_reference')
                self.assertEqual(len(point.support_indices), 6)
                self.assertFalse(set(point.support_indices).intersection(noise))
                self.assertEqual(point.keys, ('W',))
                self.assertEqual(point.turn_counts, (0, 0, 0, 0))
                self.assertLess(point.support_spread, 1e-10)
            self.assertEqual(ref.points[0].reference_xy, ref.points[0].raw_xy)
            self.assertEqual(ref.points[-1].reference_xy, ref.points[-1].raw_xy)

    def test_along_track_backjump_diagonal_and_strafe_need_actual_keys_and_heading(self):
        raw = source(axis='x', amplitude=-14.)
        self.assertTrue(build_comparison_reference(raw).points[10].adjusted)
        for keys, velocity in ((('D',), (0., 2.)), (('W', 'D'), (2., 2.)), (('S',), (-2., 0.))):
            raw = source(keys=keys)
            for i, p in enumerate(raw['samples']):
                p.update(x=velocity[0]*i, y=velocity[1]*i+(12. if i == 10 else 0.))
            ref = build_comparison_reference(raw)
            self.assertTrue(ref.points[10].adjusted, keys)
        raw = source(keys=('D',))  # 源多帧仍向东，与只按D不符，不能借W的方向模型。
        self.assertFalse(build_comparison_reference(raw).points[10].adjusted)

    def test_source_dual_clusters_unknown_heading_and_large_turn_remain_raw(self):
        raw = source(noise=())
        for i, p in enumerate(raw['samples']):
            p['y'] = 12. if i % 2 else 0.
        ref = build_comparison_reference(raw)
        self.assertEqual(ref.summary()['adjusted_samples'], 0)
        self.assertEqual(ref.points[10].reason, 'ambiguous_source_clusters')
        self.assertEqual(len(ref.points[10].clusters), 2)
        self.assertGreater(ref.points[10].trend_radius, 0.)
        self.assertEqual(ref.points[10].raw_xy, ref.points[10].reference_xy)
        for mode in ('no_heading', 'yaw', 'pitch', 'unknown', 'segment'):
            raw = source()
            if mode == 'no_heading':
                for p in raw['samples']:
                    p.pop('heading')
            elif mode in ('yaw', 'pitch'):
                raw['turns'] = [dict(t=.95, dx=100 if mode == 'yaw' else 0,
                                     dy=100 if mode == 'pitch' else 0, segment=1)]
            elif mode == 'unknown':
                raw['samples'][10]['phase'] = 'unknown'
            else:
                for p in raw['samples'][11:]:
                    p['segment'] = 2
            ref = build_comparison_reference(raw)
            self.assertFalse(ref.points[10].adjusted, mode)

    def test_real_sustained_corner_offset_reverse_and_hover_are_preserved(self):
        variants = {}
        raw = source(noise=())
        for i, p in enumerate(raw['samples']):
            p['y'] = max(0, min(6., (i-7)*2.))
        variants['sustained_lateral'] = raw
        raw = source(noise=())
        for i, p in enumerate(raw['samples']):
            if i >= 10:
                p.update(x=20., y=(i-10)*2., heading=90.)
        variants['corner'] = raw
        raw = source(noise=())
        raw['intervals'] = [action('W', end=1.), action('S', 1., 2.1)]
        for i, p in enumerate(raw['samples']):
            p['x'] = 2.*min(i, 20-i)
        variants['reverse'] = raw
        raw = source(noise=(8, 9, 10, 11, 12, 13))
        variants['sustained_excursion'] = raw
        raw = source()
        for p in raw['samples']:
            p['x'] = 0.
        raw['intervals'] = [action('Space')]
        variants['hover'] = raw
        for name, raw in variants.items():
            with self.subTest(name=name):
                ref = build_comparison_reference(raw)
                self.assertEqual(ref.summary()['adjusted_samples'], 0)
                self.assertEqual([p.reference_xy for p in ref.points], [(p['x'], p['y']) for p in raw['samples']])

    def test_takeoff_landing_vertical_and_key_combination_boundaries_cannot_borrow_flanks(self):
        for key, phase in (('Space', 'air'), ('Ctrl', 'air'), ('Space', 'takeoff'), ('Ctrl', 'landing'), ('D', 'air')):
            raw = source()
            raw['intervals'].append(action(key, .95, 1.45, phase))
            ref = build_comparison_reference(raw)
            self.assertFalse(ref.points[10].adjusted, (key, phase))
            self.assertEqual(ref.points[10].reason, 'input_boundary')
        # 连续同按键上升/下降的内部反跳可单独识别，但开始/结束前后的真实点不改变。
        for key in ('Space', 'Ctrl'):
            raw = source(keys=('W', key))
            ref = build_comparison_reference(raw)
            self.assertTrue(ref.points[10].adjusted)
            self.assertEqual(ref.points[0].reference_xy, (0., 0.))
            self.assertEqual(ref.points[-1].reference_xy, (42., 0.))

    def test_isolated_reference_new_point_and_adjacent_segments_must_obey_authoritative_hole(self):
        raw = source()
        world = NS(boundary=[(-100., -100.), (100., -100.), (100., 100.), (-100., 100.)],
                   holes=[[(19., -1.), (21., -1.), (21., 1.), (19., 1.)]])
        # 原raw通过孔上方；参考直线却会穿孔，因此只能回退raw。
        self.assertTrue(all(segment_allowed((a['x'], a['y']), (b['x'], b['y']), world)
                            for a, b in zip(raw['samples'], raw['samples'][1:])))
        plan = compile_timeline(raw, [], air_speed=907, allowed=lambda a, b: segment_allowed(a, b, world))
        self.assertEqual(plan.comparison(1.).source, 'source_raw')
        self.assertEqual(plan.comparison_reference.points[10].reason, 'reference_crosses_authoritative_geometry')
        self.assertEqual(plan.raw_expected(1.)[0], (20., 12.))
        # 参考点在孔外，但新的入边穿孔，同样不允许。
        edge_hole = NS(boundary=world.boundary, holes=[[(18.6, -.5), (19.4, -.5), (19.4, .5), (18.6, .5)]])
        plan = compile_timeline(raw, [], air_speed=907, allowed=lambda a, b: segment_allowed(a, b, edge_hole))
        self.assertEqual(plan.comparison(1.).source, 'source_raw')

    def test_sparse_time_gap_and_long_excursion_are_not_interpolated_away(self):
        for dt in (.3, .5):
            raw = source(dt=dt)
            self.assertEqual(build_comparison_reference(raw).summary()['adjusted_samples'], 0)

    def test_reference_is_independent_of_shape_and_time_scaling_and_stale_reference_falls_back(self):
        raw = source()
        one = compile_timeline(raw, [], air_speed=907)
        two = compile_timeline(raw, [dict(id='q', x=1000., y=-1000., track_t=1.)], air_speed=907)
        self.assertEqual(one.comparison_reference, two.comparison_reference)
        stretched = replace(one, times=tuple(2.*t for t in one.times), duration=2.*one.duration)
        self.assertEqual(stretched.comparison(2.).source_t, 1.)
        self.assertEqual(stretched.comparison(2.).reference_xy, one.comparison(1.).reference_xy)
        self.assertEqual(source_reading(stretched, 2.)['source_t'], 1.)
        self.assertEqual(source_reading(stretched, 2.)['source_samples'][0]['xy'], [20., 12.])
        samples = list(one.samples)
        samples[10] = dict(samples[10], y=99.)
        stale = replace(one, samples=tuple(samples))
        self.assertEqual(stale.comparison(1.).source, 'source_raw')
        self.assertEqual(stale.comparison(1.).reference_xy, (20., 99.))
        self.assertIsNone(build_comparison_reference.__kwdefaults__.get('live'))

    def test_comparison_diagnostics_keep_raw_source_native_fix_and_sigma_separate(self):
        plan = compile_timeline(source(), [], air_speed=907)
        fix = observed(1., (20., 0.), sigma=.2)
        row = pose_reading(plan, fix, 1., 1., now=1.01)
        self.assertEqual(row['expected_source'], 'source_reference')
        self.assertEqual(row['raw_expected_xy'], [20., 12.])
        self.assertEqual(row['reference_xy'], [20., 0.])
        self.assertEqual(row['source_samples'][0]['xy'], [20., 12.])
        self.assertEqual(row['measured']['xy'], [20., 0.])
        self.assertEqual(row['measured']['source'], 'input_track_sift')
        self.assertEqual(row['measured']['sigma'], .2)
        self.assertAlmostEqual(row['raw_distance_plus_sigma'], 12.2)
        self.assertAlmostEqual(row['distance_plus_sigma'], .2)
        self.assertEqual(row['limit_world'], 8.)
        rt.check_pose(plan, fix, 1., units=1., now=1.01)
        for xy in ((20., 8.), (20., -8.), (40., 0.)):
            with self.assertRaises(rt.PoseDeviation):
                rt.check_pose(plan, replace(fix, xy=xy), 1., units=1., now=1.01)
        self.assertEqual(plan.comparison(1.).reference_xy, (20., 0.))

    def test_origin_and_endpoint_stay_raw_and_original_six_meter_registration_is_unchanged(self):
        plan = compile_timeline(source(), [], air_speed=907)
        # 直接构造另一个参考，证明原点/终点门不消费reference，即使比较读数被替换。
        points = list(plan.comparison_reference.points)
        for i in (0, len(points)-1):
            points[i] = replace(points[i], reference_xy=(points[i].raw_xy[0], 100.))
        ref = replace(plan.comparison_reference, points=tuple(points))
        changed = replace(plan, comparison_reference=ref)
        first = observed(0., (0., 0.), heading=0.)
        rt.check_pose(changed, first, 0., units=1., now=.01, origin=True)
        with self.assertRaises(rt.PoseDeviation):
            rt.check_pose(changed, replace(first, xy=(0., 100.)), 0., units=1., now=.01, origin=True)
        end = observed(2.1, (42., 0.))
        rt.check_pose(changed, end, changed.duration, units=1., now=2.11)
        with self.assertRaises(rt.PoseDeviation):
            rt.check_pose(changed, replace(end, xy=(42., 100.)), changed.duration, units=1., now=2.11)
        with self.assertRaises(rt.PoseDeviation):
            rt.check_pose(plan, replace(first, xy=(0., 6.)), 0., units=1., now=.01, origin=True)


def channel_source(*, count=45, dt=.1, width=6., rate=20.):
    raw = source(count=count, dt=dt, noise=())
    for i, p in enumerate(raw['samples']):
        p.update(x=rate*p['t'], y=width if i % 2 else -width)
    return raw


def channel_plan(raw=None, *, world=None, shape=()):
    world = world or NS(boundary=[(-500., -500.), (500., -500.), (500., 500.), (-500., 500.)], holes=[])
    room = ReplayRoom.freeze(world, 907., 1.)
    return compile_timeline(raw or channel_source(), shape, air_speed=907,
                            allowed=lambda a, b: segment_allowed(a, b, world), clearance=room.clearance)


class ChannelTests(unittest.TestCase):
    def test_two_interleaved_source_clusters_form_bounded_normal_channel_without_choosing_branch(self):
        raw = channel_source()
        before = deepcopy(raw)
        plan = channel_plan(raw)
        reading = plan.comparison(2.05)
        self.assertEqual(raw, before)
        self.assertEqual(reading.source, 'source_channel')
        self.assertAlmostEqual(reading.reference_xy[0], 41.)
        self.assertAlmostEqual(reading.reference_xy[1], 0.)
        self.assertAlmostEqual(reading.channel.half_width, 6.)
        self.assertEqual(reading.channel.normal, (-0., 1.))
        self.assertAlmostEqual(reading.distance((41., -6.)), 0.)
        self.assertAlmostEqual(reading.distance((41., 6.)), 0.)
        self.assertAlmostEqual(reading.distance((41., 16.)), 10.)
        for point in reading.provenance:
            channel = point.channel
            self.assertGreaterEqual(min(len(g) for g in channel.cluster_indices), 3)
            self.assertGreater(channel.geometry_margin_world, 0.)
            self.assertEqual(channel.keys, ('W',))
            self.assertEqual(point.raw_xy, point.reference_xy)
        # 固定源参考不随当前读数改变；当前sigma原样加入8米门。
        for y in (-13., 13.):
            fix = observed(2.05, (41., y), sigma=.1)
            rt.check_pose(plan, fix, 2.05, units=1., now=2.06)
        for xy in ((41., -15.), (41., 15.), (50., 0.)):
            with self.assertRaises(rt.PoseDeviation):
                rt.check_pose(plan, observed(2.05, xy, sigma=.1), 2.05, units=1., now=2.06)
        self.assertEqual(plan.comparison(2.05), reading)

    def test_authoritative_clearance_holes_missing_geometry_and_width_cap_deny_channel(self):
        raw = channel_source()
        no_geometry = compile_timeline(raw, [], air_speed=907)
        self.assertEqual(no_geometry.comparison(2.05).source, 'source_raw')
        no_clearance = compile_timeline(raw, [], air_speed=907, allowed=lambda a, b: True)
        self.assertEqual(no_clearance.comparison(2.05).source, 'source_raw')
        near = NS(boundary=[(-100., -8.), (200., -8.), (200., 100.), (-100., 100.)], holes=[])
        hole = NS(boundary=[(-100., -100.), (200., -100.), (200., 100.), (-100., 100.)],
                  holes=[[(40., 7.), (42., 7.), (42., 9.), (40., 9.)]])
        for world in (near, hole):
            self.assertEqual(channel_plan(raw, world=world).comparison(2.05).source, 'source_raw')
        for width in (8.1, 20.):
            plan = channel_plan(channel_source(width=width))
            self.assertEqual(plan.comparison(2.05).source, 'source_raw')
        too_uncertain = channel_source()
        for i, p in enumerate(too_uncertain['samples']):
            p['x'] += -30. if i % 2 else 30.
        self.assertEqual(channel_plan(too_uncertain).comparison(2.05).source, 'source_raw')

    def test_phase_key_vertical_takeoff_and_landing_boundaries_cannot_have_source_channel(self):
        for kind in ('Space', 'Ctrl', 'D', 'Shift', 'phase', 'segment', 'takeoff', 'landing'):
            raw = channel_source()
            if kind == 'phase':
                for p in raw['samples'][21:]:
                    p['phase'] = 'ground'
            elif kind == 'segment':
                for p in raw['samples'][21:]:
                    p['segment'] = 2
            else:
                key = 'Space' if kind == 'takeoff' else 'Ctrl' if kind == 'landing' else kind
                phase = kind if kind in ('takeoff', 'landing') else 'air'
                raw['intervals'].append(action(key, 2., 2.8, phase))
            # build 接受部分源证据用于保守拒绝；不先由compiler丢失原因。
            ref = build_comparison_reference(raw, allowed=lambda a, b: True, clearance=lambda xy: 1000.)
            self.assertIsNone(ref.points[20].channel, kind)
            self.assertIsNone(ref.points[21].channel, kind)
        plan = channel_plan()
        self.assertEqual(plan.comparison(0.).source, 'source_raw')
        self.assertEqual(plan.comparison(plan.duration).source, 'source_raw')

    def test_true_parallel_transfer_return_corner_and_opposed_clusters_are_not_error_channels(self):
        variants = {}
        raw = channel_source()
        for i, p in enumerate(raw['samples']):
            p['y'] = -6. if i < 21 else 6.
        variants['single_parallel_transfer'] = raw
        raw = channel_source()
        for i, p in enumerate(raw['samples']):
            if i >= 21:
                p['x'] = 20.*(4.2-p['t'])
                p['heading'] = 180.
        variants['return_track'] = raw
        raw = channel_source()
        for i, p in enumerate(raw['samples']):
            if i >= 21:
                p.update(x=42., y=20.*(p['t']-2.1), heading=90.)
        variants['corner'] = raw
        raw = channel_source()
        for i, p in enumerate(raw['samples']):
            if i % 2:
                p['x'] = 80.-20.*p['t']
        variants['opposed_clusters'] = raw
        raw = channel_source()
        raw['turns'] = [dict(t=1.7, dx=100, dy=0, segment=1), dict(t=2.3, dx=-100, dy=0, segment=1)]
        variants['yaw_return'] = raw
        for name, raw in variants.items():
            ref = build_comparison_reference(raw, allowed=lambda a, b: True, clearance=lambda xy: 1000.)
            self.assertIsNone(ref.points[20].channel, name)
            self.assertIsNone(ref.points[21].channel, name)

    def test_channel_is_source_only_deterministic_and_independent_of_shape_speed_mapping(self):
        raw = channel_source()
        one = channel_plan(raw)
        two = channel_plan(raw, shape=[dict(id='edited', x=300., y=300., track_t=2.)])
        self.assertEqual(one.comparison_reference, two.comparison_reference)
        stretched = replace(one, times=tuple(t*2. for t in one.times), duration=2.*one.duration)
        self.assertEqual(stretched.comparison(4.1), one.comparison(2.05))
        self.assertEqual(one.samples, tuple(raw['samples']))
        self.assertEqual(one.edges, two.edges)
        self.assertEqual(one.comparison_reference.points[0].channel_reason, 'raw_endpoint')


class MemoryIO:
    def __init__(self):
        self.events, self.held = [], set()

    def down(self, key, permit):
        if key in self.held or not permit():
            return False
        self.held.add(key)
        self.events.append(('down', key))
        return True

    def up(self, key):
        self.held.remove(key)
        self.events.append(('up', key))
        return True

    def turn(self, dx, dy, permit):
        if not permit():
            return False
        self.events.append(('turn', (dx, dy)))
        return True


def loop_plan():
    raw = source(count=33, dt=.05, noise=(16,), amplitude=14.)
    for i, p in enumerate(raw['samples']):
        p['x'] = 20.*min(p['t'], 1.5)
    raw['intervals'] = [action('W', end=1.5), action('Ctrl', .25, 1.1)]
    raw['turns'] = [dict(t=1.3, dx=3, dy=-2, segment=1)]
    return compile_timeline(raw, [], air_speed=907)


class PlayTests(unittest.TestCase):
    def run_loop(self, mode):
        plan, io, report, published = loop_plan(), MemoryIO(), {}, []
        state = dict(cancelled=False, seq=0)
        start = time.perf_counter()
        owner = rt.Owner(io, lambda: not state['cancelled'], start+4.)

        class Observer:
            def observe(self):
                time.sleep(.008)
                now = time.perf_counter()
                elapsed = now-start
                state['seq'] += 1
                xy = (20.*min(elapsed, 1.5), 0.)
                token, world = TOKEN, now
                if elapsed >= .79:
                    if mode == 'drift':
                        xy = (xy[0], 9.)
                    elif mode in ('focus', 'cancel'):
                        state['cancelled'] = True
                    elif mode == 'metadata':
                        token = ('changed',)
                    elif mode == 'world':
                        world = now-rt.FRESH
                    elif mode == 'lease':
                        time.sleep(rt.FRESH+.01)
                    elif mode == 'endpoint' and elapsed >= 1.5:
                        xy = (30., 7.)
                return observed(now, xy, seq=state['seq'], token=token, world=world)

            def accept(self, fix):
                state['prior'] = fix

            def publish(self, fix, elapsed):
                published.append((fix, elapsed))

        observer = Observer()
        first = observed(start, (0., 0.), seq=0, heading=0.)
        if mode == 'normal':
            result = rt.play(plan, owner, observer, first, units=1., report=report)
            self.assertEqual(result['status'], 'complete')
        else:
            with self.assertRaises(ReplayDenied):
                rt.play(plan, owner, observer, first, units=1., report=report)
        self.assertFalse(io.held)
        self.assertFalse(owner.watcher.is_alive())
        return plan, io, report, published

    def test_real_play_loop_synthetic_positive_keeps_every_original_edge_and_publishes_only_native(self):
        plan, io, report, published = self.run_loop('normal')
        self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
        gate = report['pose_gate']
        self.assertEqual((gate['held'], gate['recovered']), (0, 0))
        self.assertIsNone(gate['first_rejection'])
        self.assertGreater(gate['reference_evaluations'], 0)
        self.assertEqual(gate['first_reference']['comparison']['source'], 'source_reference')
        self.assertGreater(gate['first_reference']['raw_distance_plus_sigma'],
                           gate['first_reference']['distance_plus_sigma'])
        center = min(published, key=lambda pair: abs(pair[1]-.8))
        self.assertLess(abs(center[1]-.8), .025)
        self.assertEqual(center[0].xy[1], 0.)
        self.assertTrue(all(f.source == 'input_track_sift' and f.token == TOKEN for f, _ in published))
        self.assertTrue(any(r['kind'] == 'turn' and r['state'] == 'sent' for r in report['dispatch_diagnostics']['recent']))

    def test_sustained_live_drift_focus_metadata_world_lease_and_cancel_release_without_future_yaw(self):
        for mode in ('drift', 'focus', 'metadata', 'world', 'lease', 'cancel'):
            with self.subTest(mode=mode):
                _, io, report, published = self.run_loop(mode)
                for key in ('W', 'Ctrl'):
                    self.assertEqual(io.events.count(('down', key)), 1)
                    self.assertEqual(io.events.count(('up', key)), 1)
                self.assertFalse(any(kind == 'turn' for kind, _ in io.events))
                self.assertFalse(any(abs(f.xy[1]) >= 8. for f, _ in published))
                self.assertEqual(report['pose_gate']['held'], 0)

    def test_real_play_loop_with_source_channel_accepts_native_frame_outside_raw_without_hold(self):
        raw = channel_source(count=35)
        raw['turns'] = [dict(t=2.9, dx=2, dy=0, segment=1)]
        plan, io, report, published = channel_plan(raw), MemoryIO(), {}, []
        start = time.perf_counter()
        owner = rt.Owner(io, lambda: True, start+6.)
        class Observer:
            seq = 0
            def observe(self):
                time.sleep(.009)
                now = time.perf_counter()
                elapsed = now-start
                self.seq += 1
                # 全部为synthetic native替身；中途位置在原raw圆外但在固定源通道原门内。
                y = -12. if 1.9 <= elapsed < 2.2 else -6. if elapsed >= plan.duration else 0.
                return observed(now, (20.*min(elapsed, plan.duration), y), seq=self.seq)
            def publish(self, fix, elapsed):
                published.append((fix, elapsed))
        rt.play(plan, owner, Observer(), observed(start, (0., -6.), seq=0, heading=0.), units=1., report=report)
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['pose_gate']['held'], 0)
        self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
        bridged = [(fix, elapsed) for fix, elapsed in published if 1.9 <= elapsed < 2.2]
        self.assertTrue(bridged)
        self.assertTrue(any(math.dist(fix.xy, plan.raw_expected(elapsed)[0])+fix.sigma > 8.
                            for fix, elapsed in bridged))
        self.assertTrue(all(plan.comparison(elapsed).source == 'source_channel' for _, elapsed in bridged))
        self.assertTrue(all(fix.xy[1] == -12. and fix.source == 'input_track_sift' for fix, _ in bridged))
        self.assertFalse(io.held)

    def test_play_endpoint_still_requires_raw_six_meter_measured_registration(self):
        _, io, report, _ = self.run_loop('endpoint')
        self.assertEqual(report.get('status'), None)
        self.assertFalse(io.held)


@unittest.skipUnless(SUMMARY.is_file(), '本机未保留指定v24实录；其余测试独立运行')
class ActualV24Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary_bytes = SUMMARY.read_bytes()
        cls.summary = json.loads(cls.summary_bytes)
        cls.route_path = DATA/'special_kibo_outputs/patrol_routes.json'
        cls.route_bytes = cls.route_path.read_bytes()
        cls.route = json.loads(cls.route_bytes)['maps']['sprout_valley']['routes'][RID]
        cls.plan = compile_timeline(cls.route['input_track'], cls.route['waypoints'], air_speed=907)
        cls.replay_run = cls.summary['input_track_runs'][0]
        world = json.loads((DATA/'assets/map/sprout_valley.json').read_bytes())
        cls.world = NS(boundary=world['boundary'], holes=world.get('holes', []))
        cls.room = ReplayRoom.freeze(cls.world, 907., 3.2768)
        cls.channel_plan = compile_timeline(cls.route['input_track'], cls.route['waypoints'], air_speed=907,
                                            allowed=lambda a, b: segment_allowed(a, b, cls.world),
                                            clearance=cls.room.clearance)

    def test_frozen_exact_failure_remains_conservative_raw_for_unresolved_dual_clusters(self):
        self.assertEqual(hashlib.sha256(self.summary_bytes).hexdigest(),
                         'fdfa89531466b8932daf9641da2247cc092575947c22f763979ed24c05a9451a')
        self.assertEqual(hashlib.sha256(self.route_bytes).hexdigest(),
                         'dea2bcef24bea77b6fe901054ea064341de6ba81678122b92176bb2bd381741c')
        row = self.replay_run['pose_gate']['first_rejection']
        native = row['measured']
        fix = rt.Observation(native['stamp'], tuple(native['xy']), native['sigma'], native['phase'],
            world_stamp=native['world_stamp'], source=native['source'], frame_seq=native['frame_seq'],
            frame_id=native['frame_id'], run_id=RUN, route_id=RID, map_id='sprout_valley', token=(RUN, RID))
        reading = self.plan.comparison(row['elapsed'])
        self.assertEqual(reading.source, 'source_raw')
        self.assertEqual(reading.reference_xy, tuple(row['expected_xy']))
        self.assertEqual(reading.source_indices, (225, 226))
        self.assertAlmostEqual(reading.source_t, 39.817154999997)
        self.assertEqual([p.raw_index for p in reading.provenance], [228, 229])
        self.assertTrue(all(p.reason == 'ambiguous_source_clusters' for p in reading.provenance))
        self.assertTrue(all(len(p.clusters) == 2 and p.trend_radius > 10. for p in reading.provenance))
        actual = pose_reading(self.plan, fix, row['elapsed'], 3.2768, now=row['evaluated_at'])
        self.assertAlmostEqual(actual['distance_plus_sigma'], 26.74681103999767)
        self.assertAlmostEqual(actual['limit_world'], 26.2144)
        self.assertEqual(actual['raw_expected_xy'], actual['reference_xy'])
        with self.assertRaises(rt.PoseDeviation):
            rt.check_pose(self.plan, fix, row['elapsed'], units=3.2768, now=row['evaluated_at'], check_phase=False)
        self.assertEqual(self.replay_run['pose_gate']['held'], 0)

    def test_exact_failure_source_supported_channel_preserves_raw_limit_sigma_and_authority(self):
        failure = self.replay_run['pose_gate']['first_rejection']
        native = failure['measured']
        fix = observed(native['stamp'], tuple(native['xy']), sigma=native['sigma'], world=native['world_stamp'])
        plan = self.channel_plan
        row = pose_reading(plan, fix, failure['elapsed'], 3.2768, now=failure['evaluated_at'])
        self.assertEqual(row['expected_source'], 'source_channel')
        self.assertAlmostEqual(row['raw_distance_plus_sigma'], 26.74681103999767)
        self.assertAlmostEqual(row['reference_distance_plus_sigma'], 22.519916004583646)
        self.assertAlmostEqual(row['distance_plus_sigma'], 21.691756939952224)
        self.assertAlmostEqual(row['source_uncertainty_world'], 6.2454653140921055)
        self.assertEqual(row['limit_world'], 26.2144)
        self.assertEqual(row['measured']['sigma'], native['sigma'])
        self.assertEqual(row['raw_expected_xy'], failure['expected_xy'])
        self.assertEqual(row['source_samples'], failure['source_samples'])
        self.assertEqual(row['source_raw_indices'], [228, 229])
        rt.check_pose(plan, fix, failure['elapsed'], units=3.2768, now=failure['evaluated_at'])
        self.assertEqual(plan.times, self.plan.times)
        self.assertEqual(plan.edges, self.plan.edges)
        self.assertEqual(plan.samples, self.plan.samples)
        self.assertEqual(plan.shape, self.plan.shape)
        channels = [p for p in plan.comparison_reference.points if p.channel is not None]
        self.assertEqual([p.raw_index for p in channels], [227, 228, 229, 230, 231])
        self.assertGreater(min(p.channel.geometry_margin_world for p in channels), 187.)
        for p in channels:
            self.assertLessEqual(p.channel.half_width, 8.)
            self.assertEqual(p.channel.keys, ('Ctrl', 'W'))
            self.assertTrue(all(self.room.clearance(xy) > 0 for xy in (p.channel.center_xy, p.raw_xy)))
        # 该源窗不声称地图障碍/高度真值；新通道不扩到相邻/反向轨，也不缩当前sigma。
        for xy in ((1880., 990.), (1950., 950.), (1900., 1005.)):
            with self.assertRaises(rt.PoseDeviation):
                rt.check_pose(plan, replace(fix, xy=xy), failure['elapsed'], units=3.2768, now=failure['evaluated_at'])

    def test_production_play_dispatch_with_historical_positions_and_mock_permissions_then_synthetic_future(self):
        """复用位置前缀验证生产循环，不声称完整复现历史现场资格。

        实录只提供xy、sigma、capture timestamp和frame seq；时间戳平移到虚拟时钟。
        phase固定air、world_stamp=stamp、source/frame_id/token均由observed替身构造。
        原点复核需要的heading由计划原点模拟，巡航heading保留None；owner、前台许可、
        租期及派发时钟/IO均为模拟，未来帧全为synthetic。初始地面交接另由launch9专项覆盖。
        """
        plan, original_start = self.channel_plan, self.replay_run['replay_start']
        requested_heading = set()
        historical = [r for r in self.summary['trajectory'] if r['kind'] == 'input_track_fix']
        initial = self.replay_run['origin_xy']
        rows = [observed(r['capture_timestamp']-original_start, (r['x'], r['y']),
                         sigma=r['uncertainty_world'], seq=r['frame_seq']) for r in historical]
        failure = self.replay_run['pose_gate']['first_rejection']
        native = failure['measured']
        rows.append(observed(failure['elapsed'], tuple(native['xy']), sigma=native['sigma'], seq=native['frame_seq']))
        observed_count = len(rows)
        # 实录止于失败，以下future全部为synthetic，只验证未发边沿不会丢失/重排。
        t = failure['elapsed']+.025
        seq = native['frame_seq']+1
        while t < plan.duration+.05:
            xy = plan.raw_expected(t)[0]
            rows.append(observed(t, xy, sigma=.1, seq=seq))
            t, seq = t+.025, seq+1
        clock, io, report, published = [0.], MemoryIO(), {}, []
        owner = rt.Owner(io, lambda: True, plan.duration+2., clock=lambda: clock[0])
        original_dispatch = rt.dispatch_edges
        condition, state = threading.Condition(), dict(next_due=-math.inf, finished=False)

        def virtual_clock():
            return clock[0]

        def dispatch(plan, owner, start, phase_allowed, wait, diagnostics, clock_call, **kwargs):
            try:
                def virtual_wait(seconds):
                    with condition:
                        state['next_due'] = clock[0]+seconds
                        condition.notify_all()
                        while clock[0] < state['next_due'] and owner.error is None:
                            condition.wait(.01)
                return original_dispatch(plan, owner, start, phase_allowed, virtual_wait, diagnostics, clock_call, **kwargs)
            finally:
                with condition:
                    state['finished'], state['next_due'] = True, math.inf
                    condition.notify_all()

        def advance(target):
            # 调用的是生产dispatch_edges；只把sleep换成由观察者推进的虚拟时钟。
            with condition:
                while clock[0] < target:
                    self.assertTrue(condition.wait_for(lambda: state['next_due'] != -math.inf
                                                        or state['finished'], timeout=5.))
                    if state['finished'] or state['next_due'] > target:
                        clock[0] = target
                        condition.notify_all()
                        break
                    clock[0] = state['next_due']
                    condition.notify_all()
                    self.assertTrue(condition.wait_for(lambda: state['next_due'] > clock[0]
                                                        or state['finished'], timeout=5.))

        class Observer:
            def __init__(self):
                self.index = 0
            def observe(self, *, heading=False):
                fix = rows[min(self.index, len(rows)-1)]
                self.index += 1
                advance(fix.stamp)
                # 请求在采集前判断，跨首edge的返回帧也可能被明确要求原点heading。
                # 仅请求帧填写synthetic方向，其它巡航帧均None，不借历史origin读数。
                if heading:
                    requested_heading.add(fix.frame_seq)
                    return replace(fix, heading=plan.origin_heading)
                return fix
            def publish(self, fix, elapsed):
                published.append(fix)

        # 模拟已完成的空中原点交接；不复现当时ground→air HUD或其授权。
        first = observed(0., tuple(initial), sigma=self.replay_run['origin_gate']['last_reading']['sigma'],
                         seq=0, heading=plan.origin_heading)
        with patch.object(rt, 'dispatch_edges', dispatch):
            result = rt.play(plan, owner, Observer(), first, units=3.2768, report=report, clock=virtual_clock)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(io.events, [(e.kind, e.value) for e in plan.edges])
        self.assertEqual(report['dispatch_diagnostics']['processed'], len(plan.edges))
        self.assertEqual(report['pose_gate']['held'], 0)
        self.assertIsNone(report['pose_gate']['first_rejection'])
        self.assertIn(rows[observed_count-1], published)
        self.assertEqual(rows[observed_count-1].xy, tuple(native['xy']))
        self.assertEqual(rows[observed_count-1].stamp, failure['elapsed'])
        self.assertTrue(all(fix.heading is None for fix in rows))
        self.assertTrue(requested_heading)
        self.assertEqual({fix.frame_seq for fix in published if fix.heading is not None}, requested_heading)
        self.assertTrue(all(fix.heading is None for fix in published if fix.frame_seq not in requested_heading))
        self.assertGreater(len(published), observed_count)
        self.assertFalse(io.held)
        self.assertEqual(SUMMARY.read_bytes(), self.summary_bytes)

    def test_complete_observed_prefix_has_no_new_rejection_and_does_not_claim_observed_future(self):
        rows = [r for r in self.summary['trajectory'] if r['kind'] == 'input_track_fix']
        self.assertEqual(len(rows), 1417)
        start = self.replay_run['replay_start']
        # 此处仅复验历史xy/sigma/capture/seq的比较门；phase/world与身份由observed模拟，
        # heading=None、check_phase=False，不声称完整复现当时世界/相位/owner资格。
        for row in rows:
            stamp = row['capture_timestamp']
            fix = observed(stamp, (row['x'], row['y']), sigma=row['uncertainty_world'], seq=row['frame_seq'])
            for plan in (self.plan, self.channel_plan):
                rt.check_pose(plan, fix, max(0., stamp-start), units=3.2768, now=stamp+.01, check_phase=False)
        self.assertEqual(rows[-1]['capture_timestamp'], 461471.9173646)
        self.assertLess(rows[-1]['capture_timestamp'], self.replay_run['pose_gate']['first_rejection']['measured']['stamp'])
        self.assertEqual(self.plan.comparison_reference.summary()['adjusted_raw_indices'], [114])
        # 下列帧纯synthetic，不是实录恢复：仍用raw/原门且不能续写证据文件。
        failure = self.replay_run['pose_gate']['first_rejection']
        future_t = failure['elapsed']+.05
        future = observed(start+future_t, self.plan.raw_expected(future_t)[0], sigma=7., seq=1424)
        rt.check_pose(self.plan, future, future_t, units=3.2768, now=future.stamp+.01)
        self.assertEqual(SUMMARY.read_bytes(), self.summary_bytes)
        self.assertEqual(self.route_path.read_bytes(), self.route_bytes)
