"""新芽 007 的升降箭头跳变。读数来自实录及最后一帧离线复读，恢复后的飞行是模拟。"""
import unittest
from unittest.mock import patch

from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.arrow import ArrowReading
from src.autopilot.runner import AutopilotPatrolRunner
from tests.test_parallel_altitude_replay import replay


ROUTE = (('start', 0., 0., 0.), ('climb', 150., 95., 3.2),
         ('next', 420., 266., 0.), ('end', 550., 348., 0.))
BASE = ArrowReading(34.3864, score=.8627, sigma_deg=4., source='tiny_arrow_cnn_v76')
JUMP = ArrowReading(146.8762, score=.9406, sigma_deg=3.71, source='heading_cnn')
MISS = ArrowReading(None, score=.553, margin=.065, raw_heading=316.85, reason='score')
RECOVER = ArrowReading(32.1994, score=.9155, sigma_deg=4., source='tiny_arrow_cnn_v76')


def run_sequence(sequence, *, at=2.2):
    """仅替换连续几帧的视觉读数，沿用生产感知、估计、决策及看门狗。"""
    observations = []
    index = 0
    row = None

    def snapshot(r, clock, io):
        heartbeat = r.act.heartbeat_snapshot()
        state = r.est.state(clock.perf_counter())
        action = r._vertical or {}
        return dict(arrow=state.arrow_heading, stamp=state.arrow_captured_at,
                    reference=action.get('last_arrow'), evidence=action.get('evidence_until'),
                    refresh=heartbeat['refresh_requested_at'], verified=heartbeat['verified_at_monotonic'],
                    edges=len(io.edges), keys=sorted(io._pressed_keys))

    def setup(r, task, clock, io):
        read = r.reader.read_frame
        r.reader.read_frame = lambda frame: row['input'] if row is not None else read(frame)

    def before(r, task, clock, io):
        nonlocal row, index
        row = None
        action = r._vertical
        if action is None or index >= len(sequence):
            return
        receipt = action['record']['hold_receipt']
        if clock.monotonic() - receipt['pressed_at'] < at:
            return
        row = dict(input=sequence[index], before=snapshot(r, clock, io), deadline=receipt['deadline'])
        observations.append(row)
        index += 1

    def after(r, task, clock, io):
        if row is not None:
            row.update(reading=r._tick_arrow, after=snapshot(r, clock, io))

    result = replay(route_rows=ROUTE, dense=False, recorded=False,
                    segment=dict(origin=(0., 0.), heading=32., cursor=1, until='climb'),
                    setup=setup, before_tick=before, after_tick=after)
    return result, observations


class VerticalArrowContinuityTests(unittest.TestCase):
    def test_filter_preserves_regular_navigation_and_wraparound(self):
        runner = AAPatrolRunner.__new__(AAPatrolRunner)
        runner._vertical = None
        with patch.object(AutopilotPatrolRunner, '_read_current_arrow', return_value=JUMP):
            self.assertIs(runner._read_current_arrow(object(), 1., 1.01), JUMP)
        runner._vertical = dict(last_arrow=(.9, 358.), cursor=4, token=2)
        wrapped = ArrowReading(2., score=.98, sigma_deg=3.)
        with patch.object(AutopilotPatrolRunner, '_read_current_arrow', return_value=wrapped):
            self.assertIs(runner._read_current_arrow(object(), 1., 1.01), wrapped)

    def test_jump_then_unreadable_then_original_course_finishes_on_original_deadline(self):
        result, rows = run_sequence([BASE, JUMP, MISS, RECOVER])
        self.assertIsNone(result['error'])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]['after']['arrow'], BASE.heading)
        self.assertEqual(rows[1]['reading'].reason, 'vertical_heading_jump')
        self.assertIsNone(rows[1]['reading'].heading)
        self.assertEqual(rows[1]['reading'].raw_heading, JUMP.heading)
        for row in rows[1:3]:
            # 整个等待窗口没有新按键、转镜头、W 续期或升降证据续期。
            self.assertEqual(row['before'], row['after'])
            self.assertEqual(row['after']['keys'], ['space', 'w'])
            self.assertEqual(row['after']['reference'][1], BASE.heading)
        self.assertEqual(rows[3]['after']['arrow'], RECOVER.heading)
        self.assertEqual(rows[3]['after']['reference'][1], RECOVER.heading)
        action, = result['actions']
        receipt = action['hold_receipt']
        self.assertEqual(action['status'], 'completed')
        self.assertAlmostEqual(receipt['released_at'], rows[0]['deadline'], delta=.011)
        self.assertAlmostEqual(receipt['held_seconds'], 3.2, delta=.011)
        self.assertEqual(result['done'], [1])
        self.assertEqual([(e['kind'], e['value']) for e in result['edges'] if e['value'] == 'space'],
                         [('down', 'space'), ('up', 'space')])

    def test_persisting_conflict_aborts_without_redown(self):
        result, rows = run_sequence([BASE, JUMP, JUMP])
        self.assertEqual(len(rows), 3)
        action, = result['actions']
        self.assertEqual((action['status'], action['interruption_reason']), ('interrupted', 'arrow_conflict'))
        self.assertEqual(result['done'], [])
        self.assertTrue(action['hold_receipt']['release_confirmed'])
        self.assertEqual([e['kind'] for e in result['edges'] if e['value'] == 'space'], ['down', 'up'])

    def test_pause_cannot_extend_past_auxiliary_deadline(self):
        result, _ = run_sequence([BASE, JUMP] + [MISS]*5, at=2.95)
        action, = result['actions']
        self.assertEqual(action['interruption_reason'], 'arrow_pause_deadline')
        self.assertEqual(result['done'], [])
        self.assertTrue(action['hold_receipt']['release_confirmed'])


if __name__ == '__main__':
    unittest.main()
