"""松键接回只走公开入口、内存设备和精确时钟；不读取窗口或发送真实输入。"""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

from src.autopilot.geometry import angle_diff, unit
from src.map.input_timeline import Edge, ReplayDenied
from src.tasks.input_track_guard import ReplayRoom
from src.tasks.input_track_policy import RECORDED_DEFAULT
from src.tasks.input_track_replay import Observation, Owner
from src.tasks.recorded_follow import FollowPlan, Progress, follow
from src.tasks.recorded_follow_recovery import rejoin_route
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock
from tests.test_recorded_follow_runtime import Device as RuntimeDevice, make_plan as runtime_plan


class CommandDevice(MemoryIO):
    """位置只由已插入的 W 和镜头命令推进；未知回执可以发生在实际插入之后。"""

    def __init__(self, clock, heading=0.):
        super().__init__()
        self.clock = clock
        self.xy = [10., 0.]
        self.heading = heading
        self.owner = None
        self.commands = []
        self.unknown = None
        self.insert_unknown = True
        self.before_submit = lambda kind, value: None

    def note(self, kind, value):
        self.commands.append(dict(kind=kind, value=value, at=self.clock(),
                                  xy=tuple(self.xy), heading=self.heading,
                                  held=frozenset(self.held), owner=self.owner))

    def idle(self):
        return not self.held

    def down(self, key, permission):
        self.before_submit('down', key)
        self.note('down', key)
        unknown = self.unknown == ('down', key)
        if unknown and not self.insert_unknown:
            permission()
            return False
        result = super().down(key, permission)
        return False if unknown else result

    def up(self, key):
        self.note('up', key)
        # 安全松键允许重试，但重试不能把原先未知的回执伪装为成功。
        if key in self.held:
            super().up(key)
        return self.unknown != ('up', key)

    def turn(self, dx, dy, permission):
        self.before_submit('turn', (dx, dy))
        self.note('turn', (dx, dy))
        result = super().turn(dx, dy, permission)
        if result:
            self.heading = (self.heading-dx/15.) % 360.
        return False if self.unknown == ('turn', None) else result

    def advance(self, seconds):
        if 'W' in self.held and 'S' not in self.held:
            for index, direction in enumerate(unit(self.heading)):
                self.xy[index] += seconds*8.*direction
        self.clock.wait(seconds)


def make_plan(geometry=None, vertical=()):
    # 留出宽阔边界与返程段，不能靠窄地图或没有支路的几何掩盖拒绝原因。
    geometry = geometry or ((0., 0.), (80., 0.), (80., 40.), (0., 40.))
    distances = [0.]
    for a, b in zip(geometry, geometry[1:]):
        distances.append(distances[-1]+math.dist(a, b))
    times = tuple(s/8. for s in distances)
    world = SimpleNamespace(boundary=((-100., -100.), (200., -100.),
                                      (200., 150.), (-100., 150.)), holes=())
    timeline = SimpleNamespace(times=times, duration=times[-1], origin_heading=0.)
    return FollowPlan(timeline, tuple(geometry), tuple(distances),
                      Edge(0., 'down', 'W', until=times[-1]), tuple(vertical), None,
                      world, ReplayRoom.freeze(world, 700., 1.), 15., False)


class RejoinRig:
    """同时实现观察者公开协议；正常观测不会从路线或目标点反推位置。"""

    def __init__(self, *, phase='air', heading=0., plan=None, release_delay=.1):
        self.clock = Clock()
        self.clock.now = 20.
        self.cutoff = 32.
        self.phase = phase
        self.focused = self.context_current = True
        self.device = CommandDevice(self.clock, heading)
        self.plan = plan or make_plan()
        self.progress = Progress(self.plan, 1.)
        self.progress.distance = 10.  # 交接前已经确认的有序进度。
        self.frame = 1
        self.token = ('rejoin-run', 'route', 'map', 1)
        self.base = self.measure()
        self.progress.previous = self.base
        self.old_owner = Owner(self.device, lambda: self.focused, self.cutoff,
                               clock=self.clock, policy=RECORDED_DEFAULT)
        self.old_owner.valid_until = self.clock()+1.2
        self.device.owner = self.old_owner
        self.old_owner.apply(Edge(0., 'down', 'W', until=self.cutoff-self.clock()), self.clock())
        self.advance(release_delay)
        self.frame += 1
        self.latest = self.measure()
        self.record = {}
        self.samples = []
        self.accepted = []
        self.begins = []
        self.ends = []
        self.owners = []
        self.active_owner = None
        self.sensor = lambda index, fix: fix

    def advance(self, seconds):
        self.device.advance(seconds)

    def measure(self):
        return Observation(self.clock(), tuple(self.device.xy), .1, self.phase,
                           self.device.heading, self.clock(), source='input_track_sift',
                           frame_seq=self.frame, frame_id=self.frame, token=self.token,
                           heading_sigma=1.)

    def begin_follow_rejoin(self, prior):
        self.begins.append(dict(prior=prior, at=self.clock(), held=frozenset(self.device.held)))

    def observe_rejoin(self, *, expanded):
        self.advance(.05)
        self.frame += 1
        fix = self.sensor(len(self.samples)+1, self.measure())
        self.samples.append(dict(fix=fix, expanded=expanded, at=self.clock(),
                                 state=self.record.get('state'), held=frozenset(self.device.held)))
        return fix

    def set_follow_rejoin_owner(self, owner):
        self.active_owner = self.device.owner = owner
        if owner is not None:
            self.owners.append(owner)

    def end_follow_rejoin(self):
        self.ends.append(self.clock())

    def accept(self, fix):
        self.accepted.append(fix)

    def valid_context(self):
        return self.context_current

    def run(self):
        return rejoin_route(self.plan, self.progress, self.old_owner, self, self.base, self.latest,
                            phase=self.phase, next_action=0, cutoff=self.cutoff, units=1.,
                            record=self.record, clock=self.clock, wait=self.advance, watch=False)

    def commands(self, kind, value=None):
        return [row for row in self.device.commands
                if row['kind'] == kind and (value is None or row['value'] == value)]

    def close(self):
        # 清理发生在断言之后，不能替被测入口掩盖遗留按键或缺失的松键回执。
        self.device.unknown = None
        for owner in (self.old_owner, *self.owners):
            owner.close()
        for key in tuple(self.device.held):
            self.device.up(key)


class ParentFollowRig:
    """父控制器用运行时夹具；失读不停止假时钟或已持按键的实际位移。"""

    def __init__(self, *, miss_during_space):
        self.clock = Clock()
        self.device = RuntimeDevice(self.clock)
        self.plan = runtime_plan()
        if not miss_during_space:
            self.plan = replace(self.plan, vertical=())
        self.xy = [0., 0.]
        self.frame = 1
        self.token = ('parent-follow', 'route', 'map', 1)
        self.owner = Owner(self.device, lambda: True, 30., clock=self.clock, policy=RECORDED_DEFAULT)
        self.active_owner = self.owner
        self.owners = [self.owner]
        self.miss_during_space = miss_during_space
        self.first_miss = self.post_resume_miss = None
        self.rejoining = False
        self.begins, self.ends, self.resumes = [], [], []
        self.accepted, self.published, self.watchdog = [], [], []
        self.report = {}
        self.first = self.measure()

    def measure(self):
        return Observation(self.clock(), tuple(self.xy), .1, 'air', self.device.heading,
                           self.clock(), source='input_track_sift', frame_seq=self.frame,
                           frame_id=self.frame, token=self.token, heading_sigma=1.)

    def advance(self, seconds):
        end = self.clock()+seconds
        while self.clock() < end:
            owner = self.active_owner
            armed = owner is not None and bool(owner.held) and owner.error is None
            due = min(owner.valid_until, owner.deadline, owner.hold_until, *owner.held.values()) if armed else math.inf
            until = max(self.clock(), min(end, due))
            if 'W' in self.device.held and 'S' not in self.device.held:
                for index, direction in enumerate(unit(self.device.heading)):
                    self.xy[index] += (until-self.clock())*6.*direction
            self.clock.wait(until-self.clock())
            if armed and self.clock() >= due:
                keys = frozenset(owner.held)
                try:
                    owner.check()
                except ReplayDenied as exc:
                    # 模拟独立看门狗：先松键，父循环在观察返回后再读取同一错误。
                    self.watchdog.append(dict(owner=owner, at=self.clock(), keys=keys,
                                              lease=owner.valid_until, error=str(exc)))

    def observe(self):
        self.advance(.05)
        self.frame += 1
        fix = self.measure()
        trigger = ('Space' in self.device.held if self.miss_during_space else self.xy[0] >= 2.4)
        if self.first_miss is None and trigger:
            self.first_miss = dict(at=self.clock(), xy=tuple(self.xy), lease=self.active_owner.valid_until,
                                   keys=frozenset(self.device.held), space_until=self.active_owner.held.get('Space'))
        if self.first_miss is not None:
            if self.resumes and self.post_resume_miss is None:
                self.post_resume_miss = dict(at=self.clock(), xy=tuple(self.xy),
                                             lease=self.active_owner.valid_until)
            return None
        return fix

    def observe_follow(self, refresh_world):
        fix = self.observe()
        if fix is not None:
            refresh_world(fix.world_stamp, fix.frame_seq)
        return fix

    def begin_follow_rejoin(self, prior):
        self.rejoining = True
        self.begins.append(dict(prior=prior, at=self.clock(), held=frozenset(self.device.held)))

    def observe_rejoin(self, *, expanded):
        self.advance(.05)
        self.frame += 1
        return self.measure()

    def set_follow_rejoin_owner(self, owner):
        self.active_owner = owner
        if owner is not None and owner not in self.owners:
            self.owners.append(owner)

    def end_follow_rejoin(self):
        self.ends.append(self.clock())
        if self.active_owner is not None and 'W' in self.active_owner.held:
            self.resumes.append(dict(at=self.clock(), xy=tuple(self.xy), owner=self.active_owner))
        self.rejoining = False

    def accept(self, fix):
        self.accepted.append(fix)

    def publish(self, fix, elapsed):
        self.published.append(fix)

    def valid_context(self):
        return True

    def run(self):
        return follow(self.plan, self.owner, self, self.first, units=1., report=self.report,
                      clock=self.clock, wait=self.advance, watch=False)

    def close(self):
        for owner in self.owners:
            owner.close()


class RecordedFollowRejoinTests(unittest.TestCase):
    def rig(self, **kwargs):
        rig = RejoinRig(**kwargs)
        self.addCleanup(rig.close)
        return rig

    def assert_stopped(self, rig):
        self.assertEqual(rig.device.events.count(('down', 'W')), 1)
        self.assertFalse(rig.device.held)
        self.assertEqual(rig.accepted, [])
        self.assertEqual(len(rig.ends), len(rig.begins))
        if rig.begins:
            self.assertEqual(rig.record['state'], 'failed')
        self.assertFalse(any(key in ('Space', 'Ctrl') for kind, key in rig.device.events if kind == 'down'))

    def assert_transferred(self, rig, result):
        self.assertIsNot(result.owner, rig.old_owner)
        self.assertIn(result.owner, rig.owners)
        self.assertEqual(result.owner.deadline, rig.cutoff)
        self.assertLessEqual(result.owner.held['W'], rig.cutoff)
        self.assertLessEqual(result.owner.valid_until, min(rig.cutoff, result.fix.expires))
        self.assertFalse(result.owner.done.is_set())
        self.assertEqual(rig.device.held, {'W'})
        self.assertTrue(rig.old_owner.done.is_set())
        self.assertFalse(rig.old_owner.held)
        self.assertTrue(all(owner is not rig.old_owner for owner in rig.owners))
        self.assertEqual(rig.device.events.count(('down', 'W')), 2)
        self.assertEqual(len(rig.begins), 1)
        self.assertEqual(len(rig.ends), 1)
        self.assertEqual(rig.begins[0]['prior'], rig.base.xy)
        self.assertFalse(rig.begins[0]['held'])
        self.assertIs(rig.accepted[-1], result.fix)
        self.assertEqual(result.fix.token, rig.base.token)
        self.assertGreater(result.fix.frame_id, rig.latest.frame_id)
        self.assertEqual(rig.record['state'], 'resumed')

    def assert_two_votes_before_restart(self, rig):
        restart, = rig.commands('down', 'W')[1:]
        after = max(row['at'] for row in rig.device.commands
                    if row['kind'] in ('up', 'turn') and row['at'] < restart['at'])
        votes = [row['fix'] for row in rig.samples if row['fix'] is not None
                 and after < row['fix'].stamp <= restart['at'] and row['fix'].heading is not None]
        self.assertGreaterEqual(len(votes), 2)
        self.assertEqual(len({fix.frame_id for fix in votes}), len(votes))
        self.assertTrue(all(fix.token == rig.base.token and fix.stamp <= restart['at'] < fix.expires
                            for fix in votes[-2:]))

    def test_follow_active_space_miss_expires_lease_without_rejoin_or_completion(self):
        rig = ParentFollowRig(miss_during_space=True)
        self.addCleanup(rig.close)
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assertIsNotNone(rig.first_miss)
        self.assertEqual(rig.first_miss['keys'], {'W', 'Space'})
        self.assertLess(rig.first_miss['lease'], rig.first_miss['space_until'])
        self.assertEqual(rig.report['status'], 'rejected')
        self.assertEqual(rig.report['stopped_recovery']['attempts'], [])
        self.assertEqual((rig.begins, rig.ends, rig.resumes), ([], [], []))
        self.assertEqual([key for kind, key, _ in rig.device.stamps if kind == 'down'], ['W', 'Space'])
        self.assertEqual(rig.device.events.count(('up', 'W')), 1)
        self.assertEqual(rig.device.events.count(('up', 'Space')), 1)
        watchdog, = rig.watchdog
        self.assertIs(watchdog['owner'], rig.owner)
        self.assertEqual(watchdog['keys'], {'W', 'Space'})
        self.assertEqual(watchdog['at'], rig.first_miss['lease'])
        self.assertIn('证据租期过期', rig.owner.error)
        action, = rig.report['vertical_actions']
        self.assertEqual(action['key'], 'Space')
        self.assertFalse(action.get('released', False))
        receipts = rig.report['stop_release_receipts']
        for key in ('W', 'Space'):
            self.assertEqual(receipts[key]['state'], 'sent')
            self.assertEqual(receipts[key]['send_at'], rig.first_miss['lease'])
        self.assertLess(receipts['Space']['send_at'], action['release_due_at'])
        self.assertLess(receipts['Space']['send_at']-action['send_at'], action['seconds'])
        self.assertTrue(all(fix.stamp < rig.first_miss['at'] for fix in rig.accepted))
        self.assertFalse(rig.device.held or rig.owner.held)
        self.assertTrue(rig.owner.done.is_set())

    def test_follow_persistent_miss_after_rejoin_cannot_restart_before_nine_meters(self):
        rig = ParentFollowRig(miss_during_space=False)
        self.addCleanup(rig.close)
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assertEqual(rig.report['status'], 'rejected')
        recovery = rig.report['stopped_recovery']
        attempt, = recovery['attempts']
        self.assertEqual(attempt['state'], 'resumed')
        self.assertEqual((len(rig.begins), len(rig.ends), len(rig.resumes)), (1, 1, 1))
        self.assertFalse(rig.begins[0]['held'])
        resumed = rig.resumes[0]
        owner = resumed['owner']
        self.assertIsNot(owner, rig.owner)
        self.assertIsNotNone(rig.post_resume_miss)
        self.assertGreater(rig.post_resume_miss['at'], resumed['at'])
        self.assertAlmostEqual(rig.report['progress_m'], recovery['last_resume_m'])
        moved = math.dist(tuple(rig.xy), resumed['xy'])
        self.assertGreater(moved, 0.)
        self.assertLess(moved, 9.)
        # 时间预算仍够再次尝试；拒绝必须来自未取得足够真实进度。
        self.assertLess(recovery['spent_seconds'], min(24., rig.plan.timeline.duration*.5))
        self.assertLess(rig.clock(), rig.report['deadline_s'])
        self.assertEqual([key for kind, key, _ in rig.device.stamps if kind == 'down'], ['W', 'S', 'W'])
        self.assertEqual(rig.device.events.count(('up', 'W')), 2)
        w_releases = [at for kind, key, at in rig.device.stamps if (kind, key) == ('up', 'W')]
        self.assertEqual(w_releases[-1], rig.post_resume_miss['lease'])
        self.assertEqual(len(rig.watchdog), 2)
        self.assertIs(rig.watchdog[-1]['owner'], owner)
        self.assertIn('证据租期过期', owner.error)
        self.assertTrue(all(fix.stamp < rig.post_resume_miss['at'] for fix in rig.accepted))
        self.assertTrue(all(fix.stamp < rig.post_resume_miss['at'] for fix in rig.published))
        self.assertFalse(rig.device.held or owner.held)
        self.assertTrue(owner.done.is_set())

    def test_air_rejoin_releases_brakes_then_transfers_without_extending_cutoff(self):
        rig = self.rig()
        original_lease = rig.old_owner.valid_until
        result = rig.run()
        self.assert_transferred(rig, result)
        self.assert_two_votes_before_restart(rig)
        self.assertEqual(rig.old_owner.valid_until, original_lease)
        self.assertIsNone(rig.old_owner.error)
        self.assertEqual(rig.device.events, [('down', 'W'), ('up', 'W'), ('down', 'S'),
                                            ('up', 'S'), ('down', 'W')])
        down, = rig.commands('down', 'S')
        up, = rig.commands('up', 'S')
        self.assertFalse(down['held'])
        self.assertAlmostEqual(up['at']-down['at'], .12)
        self.assertLessEqual(rig.commands('up', 'W')[0]['at'], down['at'])
        self.assertIsNot(down['owner'], rig.old_owner)
        self.assertIs(rig.commands('down', 'W')[1]['owner'], result.owner)
        self.assertEqual(result.owner.held['W'], math.nextafter(rig.cutoff, -math.inf))

    def test_ground_rejoin_never_brakes(self):
        rig = self.rig(phase='ground')
        result = rig.run()
        self.assert_transferred(rig, result)
        self.assert_two_votes_before_restart(rig)
        self.assertEqual(rig.device.events, [('down', 'W'), ('up', 'W'), ('down', 'W')])
        self.assertEqual(rig.commands('down', 'S'), [])

    def test_position_gap_expands_search_then_waits_for_heading_before_stationary_alignment(self):
        rig = self.rig(heading=36.)
        rig.latest = replace(rig.latest, heading=None)
        rig.sensor = lambda index, fix: (None if index <= 3 else
                                         replace(fix, heading=None) if index <= 6 else fix)
        result = rig.run()
        self.assert_transferred(rig, result)
        self.assert_two_votes_before_restart(rig)
        modes = [sample['expanded'] for sample in rig.samples]
        self.assertEqual(modes[:3], [False, False, False])
        self.assertIn(True, modes)
        self.assertTrue(all(sample['fix'] is None for sample in rig.samples[:3]))
        self.assertTrue(all(sample['fix'].heading is None for sample in rig.samples[3:6]))
        turns = rig.commands('turn')
        self.assertTrue(turns)
        self.assertTrue(all(not row['held'] for row in turns))
        self.assertTrue(all(row['xy'] == turns[0]['xy'] for row in turns))
        self.assertTrue(all(abs(row['value'][0]) <= 90 and row['value'][1] == 0 for row in turns))
        heading_votes = [sample['fix'] for sample in rig.samples if sample['fix'] is not None
                         and sample['fix'].heading is not None and sample['fix'].stamp <= turns[0]['at']]
        self.assertGreaterEqual(len(heading_votes), 2)
        self.assertEqual(len({fix.frame_id for fix in heading_votes}), len(heading_votes))
        self.assertLessEqual(abs(angle_diff(rig.record['aim'], result.fix.heading)), 12.)
        self.assertLess(turns[-1]['at'], rig.commands('down', 'W')[1]['at'])

    def test_heading_only_gap_stays_local_until_two_fresh_headings_allow_yaw_and_w(self):
        rig = self.rig(heading=36.)
        rig.latest = replace(rig.latest, heading=None)
        rig.sensor = lambda index, fix: replace(fix, heading=None) if index <= 5 else fix
        result = rig.run()
        self.assert_transferred(rig, result)
        self.assert_two_votes_before_restart(rig)
        self.assertTrue(all(not sample['expanded'] for sample in rig.samples))
        self.assertTrue(all(sample['fix'].heading is None for sample in rig.samples[:5]))
        votes = [sample['fix'] for sample in rig.samples if sample['fix'].heading is not None]
        self.assertGreaterEqual(len(votes), 2)
        self.assertNotEqual(votes[0].frame_id, votes[1].frame_id)
        self.assertEqual((votes[0].token, votes[1].token), (rig.base.token, rig.base.token))
        heading_pair_at = votes[1].stamp
        turns = rig.commands('turn')
        self.assertTrue(turns)
        self.assertTrue(all(row['at'] >= heading_pair_at and not row['held'] for row in turns))
        self.assertGreaterEqual(rig.commands('down', 'W')[1]['at'], heading_pair_at)

    def test_eleven_meter_offset_moves_back_into_corridor_before_returning(self):
        for phase in ('air', 'ground'):
            with self.subTest(phase=phase):
                rig = self.rig(phase=phase)
                rig.device.xy[1] = 11.  # 一次横向偏移；后续 XY 仍完全由命令积分。
                rig.latest = replace(rig.latest, xy=tuple(rig.device.xy))
                result = rig.run()
                self.assert_transferred(rig, result)
                restart, = rig.commands('down', 'W')[1:]
                self.assertAlmostEqual(restart['xy'][1], 11.)
                self.assertGreater(result.fix.stamp, restart['at'])
                self.assertGreater(math.dist(result.fix.xy, restart['xy']), 2.)
                self.assertLessEqual(abs(result.fix.xy[1])+result.fix.sigma, 8.)
                self.assertGreater(result.distance, rig.progress.distance)
                self.assertTrue(any(sample['state'] == 'joining' and 'W' in sample['held']
                                    for sample in rig.samples))
                self.assertTrue(all(not row['held'] for row in rig.commands('turn') if row['at'] < restart['at']))
                self.assertEqual(len(rig.commands('down', 'S')), int(phase == 'air'))
                self.assertEqual(rig.device.events.count(('up', 'W')), 1)

    def test_blocked_temporary_join_observation_expires_w_before_returning(self):
        rig = self.rig()
        rig.device.xy[1] = 11.
        rig.latest = replace(rig.latest, xy=tuple(rig.device.xy))
        blocked = {}

        def sensor(index, fix):
            if 'W' not in rig.device.held:
                return fix
            owner = rig.active_owner
            self.assertIsNotNone(owner)
            self.assertIsNot(owner, rig.old_owner)
            self.assertIn('W', owner.held)
            deadline = owner.valid_until
            self.assertLess(rig.clock(), deadline)
            blocked.update(owner=owner, deadline=deadline, fix=fix)
            # 模拟观察仍未返回时，看门狗已在原证据截止执行检查并松键。
            rig.advance(deadline-rig.clock())
            with self.assertRaisesRegex(ReplayDenied, '证据租期过期'):
                owner.check()
            blocked['error'] = owner.error
            self.assertFalse(rig.device.held or owner.held)
            self.assertEqual(rig.commands('up', 'W')[-1]['at'], deadline)
            stopped_xy = tuple(rig.device.xy)
            rig.advance(max(.01, fix.expires+.01-rig.clock()))
            self.assertEqual(tuple(rig.device.xy), stopped_xy)
            return fix  # 返回的是阻塞前捕获的旧帧，不补时间戳。

        rig.sensor = sensor
        with self.assertRaises(ReplayDenied) as rejected:
            rig.run()
        self.assertTrue(blocked)
        owner = blocked['owner']
        self.assertEqual(str(rejected.exception), blocked['error'])
        self.assertEqual(owner.error, blocked['error'])
        self.assertEqual(owner.valid_until, blocked['deadline'])
        self.assertGreater(rig.clock(), blocked['fix'].expires)
        self.assertTrue(owner.done.is_set())
        self.assertFalse(owner.held or rig.device.held)
        self.assertIsNone(rig.active_owner)
        self.assertEqual(len(rig.commands('down', 'W')), 2)
        self.assertEqual(rig.device.events.count(('down', 'W')), 2)
        self.assertEqual(rig.device.events.count(('up', 'W')), 2)
        self.assertIs(rig.commands('up', 'W')[-1]['owner'], owner)
        self.assertEqual(len(rig.commands('down', 'S')), 1)
        self.assertEqual(rig.accepted, [])
        self.assertEqual(rig.record['state'], 'failed')
        self.assertEqual((len(rig.begins), len(rig.ends)), (1, 1))

    def test_temporary_join_focus_or_context_loss_releases_w_without_new_brake(self):
        for field in ('focused', 'context_current'):
            with self.subTest(field=field):
                rig = self.rig()
                rig.device.xy[1] = 11.
                rig.latest = replace(rig.latest, xy=tuple(rig.device.xy))
                lost = {}

                def sensor(index, fix):
                    if 'W' in rig.device.held:
                        owner = rig.active_owner
                        self.assertIsNotNone(owner)
                        self.assertIsNot(owner, rig.old_owner)
                        self.assertIn('W', owner.held)
                        lost.update(owner=owner, at=rig.clock())
                        setattr(rig, field, False)
                    return fix

                rig.sensor = sensor
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assertTrue(lost)
                owner = lost['owner']
                restart, = rig.commands('down', 'W')[1:]
                self.assertGreater(lost['at'], restart['at'])
                self.assertTrue(owner.done.is_set())
                self.assertFalse(owner.held or rig.device.held)
                self.assertIsNone(rig.active_owner)
                self.assertEqual(rig.device.events.count(('down', 'W')), 2)
                self.assertEqual(rig.device.events.count(('up', 'W')), 2)
                released = rig.commands('up', 'W')[-1]
                self.assertIs(released['owner'], owner)
                self.assertGreaterEqual(released['at'], lost['at'])
                self.assertEqual(len(rig.commands('down', 'S')), 1)
                self.assertFalse(any(row['at'] >= lost['at'] for row in rig.commands('down', 'S')))
                self.assertFalse(any(row['kind'] in ('down', 'turn') and row['at'] >= lost['at']
                                     for row in rig.device.commands))
                self.assertEqual(rig.accepted, [])
                self.assertEqual(rig.record['state'], 'failed')
                self.assertEqual((len(rig.begins), len(rig.ends)), (1, 1))

    def test_expired_evidence_owner_is_not_rearmed(self):
        rig = self.rig()
        rig.advance(rig.old_owner.valid_until-rig.clock())
        with self.assertRaisesRegex(ReplayDenied, '证据租期过期'):
            rig.old_owner.check()
        error, lease = rig.old_owner.error, rig.old_owner.valid_until
        self.assertFalse(rig.device.held)
        self.assertEqual(rig.old_owner.releases['W']['state'], 'sent')
        rig.frame += 1
        rig.latest = rig.measure()
        result = rig.run()
        self.assert_transferred(rig, result)
        self.assertEqual((rig.old_owner.error, rig.old_owner.valid_until), (error, lease))
        self.assertEqual(rig.device.events.count(('up', 'W')), 1)
        self.assertIsNone(result.owner.error)
        self.assertGreater(result.owner.valid_until, lease)

    def test_one_fresh_frame_does_not_restart_w(self):
        rig = self.rig()
        rig.cutoff = rig.clock()+.6
        rig.sensor = lambda index, fix: fix if index == 1 else None
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertEqual(sum(sample['fix'] is not None for sample in rig.samples), 1)
        self.assertEqual(rig.commands('turn'), [])

    def test_duplicate_frame_or_capture_time_stops_without_restart(self):
        for duplicate in ('frame_id', 'stamp'):
            with self.subTest(duplicate=duplicate):
                rig = self.rig()

                def sensor(index, fix):
                    if index != 2:
                        return fix
                    previous = rig.samples[0]['fix']
                    if duplicate == 'frame_id':
                        return replace(fix, frame_id=previous.frame_id)
                    return replace(fix, stamp=previous.stamp, world_stamp=previous.world_stamp)

                rig.sensor = sensor
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)
                self.assertEqual(len(rig.samples), 2)

    def test_stale_frames_or_world_evidence_cannot_renew_restart_permission(self):
        for stale in ('capture', 'world'):
            with self.subTest(stale=stale):
                rig = self.rig()
                rig.cutoff = rig.clock()+2.

                def sensor(index, fix):
                    if stale == 'capture':
                        rig.advance(fix.expires+.01-rig.clock())
                        return fix
                    return replace(fix, world_stamp=rig.base.stamp-1.)

                rig.sensor = sensor
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)
                self.assertTrue(all(sample['fix'].expires <= sample['at'] for sample in rig.samples))
                identities = [sample['fix'].frame_id for sample in rig.samples]
                self.assertEqual(identities, sorted(set(identities)))

    def test_changed_run_token_stops_without_restart(self):
        rig = self.rig()
        rig.sensor = lambda index, fix: replace(fix, token=('other-run',)) if index == 2 else fix
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertEqual(len(rig.samples), 2)

    def test_missing_frame_identity_cannot_supply_two_votes(self):
        rig = self.rig()
        rig.cutoff = rig.clock()+.6
        rig.sensor = lambda index, fix: replace(fix, frame_id=None, frame_seq=None)
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)

    def test_focus_or_context_change_during_search_stops(self):
        for field in ('focused', 'context_current'):
            with self.subTest(field=field):
                rig = self.rig()

                def sensor(index, fix):
                    if index == 2:
                        setattr(rig, field, False)
                    return fix

                rig.sensor = sensor
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)

    def test_focus_or_context_change_at_w_commit_stops(self):
        for field in ('focused', 'context_current'):
            with self.subTest(field=field):
                rig = self.rig()

                def before_submit(kind, value):
                    if (kind, value) == ('down', 'W'):
                        setattr(rig, field, False)

                rig.device.before_submit = before_submit
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)
                self.assertEqual(len(rig.commands('down', 'W')), 2)

    def test_unconfirmed_original_w_release_prevents_rejoin(self):
        rig = self.rig()
        rig.device.unknown = ('up', 'W')
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertEqual(rig.old_owner.releases['W']['state'], 'unconfirmed')
        self.assertEqual(rig.commands('down', 'S'), [])
        self.assertEqual(rig.samples, [])

    def test_unconfirmed_brake_receipts_stop_without_w_restart(self):
        for kind, inserted in (('down', False), ('down', True), ('up', True)):
            with self.subTest(kind=kind, inserted=inserted):
                rig = self.rig()
                rig.device.unknown = (kind, 'S')
                rig.device.insert_unknown = inserted
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)
                self.assertEqual(len(rig.commands('down', 'S')), 1)
                if inserted:
                    self.assertTrue(rig.commands('up', 'S'))

    def test_unconfirmed_turn_receipt_stops_without_w_restart(self):
        rig = self.rig(heading=36.)
        rig.device.unknown = ('turn', None)
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertEqual(len(rig.commands('turn')), 1)
        self.assertFalse(rig.commands('turn')[0]['held'])

    def test_unconfirmed_restart_w_is_released_and_not_retried(self):
        rig = self.rig()
        rig.device.unknown = ('down', 'W')
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assertEqual(len(rig.commands('down', 'W')), 2)
        self.assertEqual(rig.device.events.count(('down', 'W')), 2)
        self.assertEqual(rig.device.events.count(('up', 'W')), 2)
        self.assertFalse(rig.device.held)
        self.assertEqual(rig.accepted, [])
        self.assertEqual((len(rig.begins), len(rig.ends)), (1, 1))
        self.assertEqual(rig.record['state'], 'failed')

    def test_distant_position_stays_stopped_after_expanded_search(self):
        rig = self.rig()
        rig.cutoff = rig.clock()+.8
        rig.sensor = lambda index, fix: replace(fix, xy=(70., 0.))
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertTrue(any(sample['expanded'] for sample in rig.samples))
        self.assertEqual(rig.commands('turn'), [])
        self.assertLess(rig.record['search_to_m'], 70.)

    def test_ambiguous_nearby_branch_is_not_selected(self):
        plan = make_plan(((0., 0.), (16., 0.), (16., 2.), (0., 2.), (0., 50.), (80., 50.)))
        rig = self.rig(plan=plan, release_delay=.7)
        rig.cutoff = rig.clock()+.8
        # (11,1) 距去程和返程均 1m，两投影里程分别为 11 和 23，均在已冻结窗口内。
        rig.sensor = lambda index, fix: replace(fix, xy=(11., 1.))
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertLessEqual(rig.record['search_from_m'], 11.)
        self.assertGreaterEqual(rig.record['search_to_m'], 23.)
        self.assertTrue(any(sample['expanded'] for sample in rig.samples))
        self.assertEqual(rig.commands('turn'), [])

    def test_search_exhaustion_respects_budget_cutoff_and_original_hold_limit(self):
        for bound in ('budget', 'cutoff', 'hold'):
            with self.subTest(bound=bound):
                rig = self.rig()
                start = rig.clock()
                if bound == 'cutoff':
                    rig.cutoff = start+.4
                elif bound == 'hold':
                    rig.old_owner.hold_until = start+.4
                expected = min(start+8., rig.cutoff, rig.old_owner.hold_until)
                rig.sensor = lambda index, fix: None
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)
                self.assertEqual(rig.record['until'], expected)
                self.assertGreaterEqual(rig.clock(), expected)
                self.assertLessEqual(rig.clock(), expected+.061)
                self.assertTrue(any(sample['expanded'] for sample in rig.samples))

    def test_unusable_latest_cannot_authorize_brake_without_fresh_evidence(self):
        for latest in ('missing', 'phase', 'stale', 'identity', 'token'):
            with self.subTest(latest=latest):
                rig = self.rig()
                rig.cutoff = rig.clock()+.4
                if latest == 'missing':
                    rig.latest = None
                elif latest == 'phase':
                    rig.latest = replace(rig.latest, phase='unknown')
                elif latest == 'stale':
                    rig.latest = replace(rig.latest, stamp=rig.clock()-1., world_stamp=rig.clock()-1.)
                elif latest == 'identity':
                    rig.latest = replace(rig.latest, frame_id=None, frame_seq=None)
                else:
                    rig.latest = replace(rig.latest, token=('other-run',))
                rig.sensor = lambda index, fix: None
                with self.assertRaises(ReplayDenied):
                    rig.run()
                self.assert_stopped(rig)
                self.assertEqual(rig.commands('down', 'S'), [])

    def test_rejoin_cannot_skip_next_vertical_action(self):
        action = Edge(1.4, 'down', 'Space', until=1.5)
        rig = self.rig(plan=make_plan(vertical=(action,)))
        rig.cutoff = rig.clock()+.8
        rig.sensor = lambda index, fix: replace(fix, xy=(12., 0.))
        with self.assertRaises(ReplayDenied):
            rig.run()
        self.assert_stopped(rig)
        self.assertLess(rig.record['search_to_m'], rig.plan.distance_at(action.until))
        self.assertEqual(rig.commands('turn'), [])

    def test_air_brake_waits_for_two_fresh_frames_when_latest_phase_is_unknown(self):
        rig = self.rig()
        rig.latest = replace(rig.latest, phase='unknown')
        result = rig.run()
        self.assert_transferred(rig, result)
        self.assert_two_votes_before_restart(rig)
        brake, = rig.commands('down', 'S')
        votes = [sample['fix'] for sample in rig.samples if sample['fix'].stamp <= brake['at']]
        self.assertGreaterEqual(len(votes), 2)
        self.assertEqual(len({fix.frame_id for fix in votes}), len(votes))
        self.assertTrue(all(fix.phase == 'air' and fix.token == rig.base.token for fix in votes))
        self.assertFalse(brake['held'])
