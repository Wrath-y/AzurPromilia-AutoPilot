"""v18 单帧等待：不取实机输入，分别验证导航证据与真实控制器的配对边沿。"""
from dataclasses import replace
import threading
import unittest
from unittest.mock import Mock, patch

from src.autopilot.arrow import ArrowReading
from src.interaction import flight
from src.map.wasd_navigation import NavigationError
from tests import test_aa_continuity as nav
from tests import test_flight_vertical_hold as keys


class VerticalEvidenceTests(unittest.TestCase):
    def rig(self):
        f = nav.AAContinuityTests()
        f.setUp()
        r = f.start()
        r.flight.vertical_hold_snapshot.return_value = f.receipt()
        r.flight.vertical_arrow_pause = Mock(return_value=True)
        return f, r

    def miss(self, f, t=1.08, *, score=.7788, raw=2., margin=.0813):
        st = f.sample(t)
        f.runner._tick_arrow = ArrowReading(None, reason='score', score=score, margin=margin, raw_heading=raw)
        return replace(st, arrow_captured_at=.99)

    def test_two_weak_shapes_are_wait_not_navigation_or_publish(self):
        for score, margin in ((.7788, .0813), (.7796, .0789)):
            with self.subTest(score=score):
                f, r = self.rig()
                st = self.miss(f, score=score, margin=margin)
                brain = r.brain
                before = (brain.cursor, list(brain.passed), list(r._deferred_passes), r._vertical['evidence_until'])
                with patch.object(brain, 'tick', side_effect=AssertionError('拒读帧不得进入导航')):
                    cmd = r._safety(st.t, st, r._decide(st.t, st))
                    r._actuate(st.t, st, cmd)
                    r._publish(st.t, st)  # 夹具没有发布器或 IO，不可误入任一发布路径。
                self.assertEqual((cmd.reason, cmd.yaw_pixels, cmd.continue_only), ('vertical_arrow_pause', 0, True))
                self.assertEqual((brain.cursor, list(brain.passed), list(r._deferred_passes), r._vertical['evidence_until']), before)
                self.assertFalse(r.task._patrol_altitude_done)
                token, epoch, wall = r.flight.vertical_arrow_pause.call_args.args
                self.assertEqual((token, epoch), (1, 2))
                self.assertAlmostEqual(wall, 10+.99+.24)
                f.fix(1.14)
                self.assertNotEqual(f.control(1.16, f.sample(1.16, last_fix_at=1.14)).reason, 'vertical_arrow_pause')
                r.flight.vertical_arrow_pause.assert_called_with(1, 2, wall, recover=True)
                self.assertIsNone(r._vertical['pause'])
                self.assertEqual([call.args[0]['event'] for call in r._event.call_args_list][-2:],
                                 ['aa_vertical_arrow_pause', 'aa_vertical_arrow_resume'])

    def test_rejection_and_recovery_fail_closed_by_cause(self):
        for code in ('current_arrow_missing', 'native_fix_missing', 'flight_guard', 'hold_not_owned',
                     'safety_envelope_or_stuck', 'arrow_pause_rejected', 'arrow_pause_deadline'):
            with self.subTest(code=code):
                f, r = self.rig()
                st = self.miss(f, raw=210. if code == 'arrow_conflict' else 2.,
                               score=.65 if code in ('arrow_conflict', 'current_arrow_missing') else .7796)
                if code == 'native_fix_missing':
                    r.est.recent_fixes[-1]['reset'] = True
                elif code == 'flight_guard':
                    r.guard.update(st.t, 'map', 'unknown')
                elif code == 'hold_not_owned':
                    r.flight.vertical_arrow_pause.return_value = False
                elif code == 'safety_envelope_or_stuck':
                    r.controller.clearance.return_value = 0.
                elif code in ('arrow_pause_deadline', 'arrow_pause_rejected'):
                    f.control(st.t, st)
                    st = self.miss(f, 1.16) if code == 'arrow_pause_rejected' else f.sample(1.24)
                with self.assertRaises(NavigationError) as exc:
                    r._decide(st.t, st)
                self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'], code)
                if code == 'current_arrow_missing':
                    self.assertNotIn('失去飞行或定位证据', str(exc.exception))
                self.assertFalse(r.task._patrol_altitude_done or r.brain.passed)
                r.flight.release_all.assert_called_once()

    def test_rejected_raw_angle_is_unavailable_but_accepted_conflict_still_stops(self):
        f,r=self.rig()
        st=self.miss(f,raw=210.)
        self.assertEqual(r._decide(st.t,st).reason,'vertical_arrow_pause')
        st=f.sample(1.16,arrow_heading=210.)
        with self.assertRaises(NavigationError):
            r._decide(st.t,st)
        self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'],'arrow_conflict')
        f,r=self.rig()
        st=self.miss(f,score=.2714,margin=.0294,raw=337.48)
        with self.assertRaises(NavigationError):
            r._decide(st.t,st)
        self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'],'current_arrow_missing')
        self.assertFalse(r.task._patrol_altitude_done or r.brain.passed)

    def test_current_valid_frame_renews_before_poll_but_expired_wall_cannot_be_revived(self):
        f,r=self.rig()
        old=r._vertical['evidence_until']
        f.fix(1.2)
        st=f.sample(old-.002,last_fix_at=1.2)
        self.assertTrue(r._renew_vertical_evidence(st.t,st))
        self.assertEqual(r._vertical['evidence_until'],min(r._control_frame_stamp+.3,1.2+.8))
        f,r=self.rig()
        old=r._vertical['evidence_until']
        f.fix(1.2)
        st=f.sample(old+.002,last_fix_at=1.2)
        r._control_frame_stamp=st.t-.213
        st=replace(st,arrow_captured_at=r._control_frame_stamp)
        self.assertFalse(r._renew_vertical_evidence(st.t,st))
        with self.assertRaises(NavigationError):r._poll_vertical(st.t,st)
        self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'],'evidence_deadline')
        self.assertFalse(r.task._patrol_altitude_done or r.brain.passed)

    def test_late_post_guard_never_publishes_even_if_newer_than_release(self):
        f, r = self.rig()
        r.flight.vertical_hold_snapshot.return_value = f.receipt(status='ended', vertical_owned=False,
            reason='deadline_expired', released_at=12.01, held_seconds=2., release_confirmed=True)
        for t in (2.02, 2.22, 2.42, 2.62):
            f.fix(t-.01)
            st = f.sample(t, last_fix_at=t-.01)
            r._vertical['evidence_until'] = t+.1
            if t == 2.02:
                r._poll_vertical(t, st)
            elif t < 2.62:
                r.guard.reset(); r.guard.update(2.01, 'world', 'airborne')
                r._poll_vertical(t, st)
            else:
                with self.assertRaises(NavigationError):
                    r._poll_vertical(t, st)
        self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'], 'no_post_release_frame')
        self.assertFalse(r.task._patrol_altitude_done or r.brain.passed)


class PairedWatchdogTests(unittest.TestCase):
    def rig(self, duration=.5, *, threaded=False):
        f = keys.VerticalHoldTests()
        f.setUp(); self.addCleanup(f.doCleanups)
        adapter = keys.PairedAdapter(f)
        f.task.executor.interaction = adapter
        if threaded:
            f.f._watcher = None  # 生产 _down 启动真正的独立线程。
        self.assertTrue(f.w())
        r = f.f.start_vertical_hold('ascend', duration, action_token=1, screen_guard=lambda: True,
                                    active_guard=lambda: True, guard_after_release=True)
        return f, adapter, r

    def test_pause_is_nonrenewable_and_requires_real_both_down(self):
        f, io, r = self.rig()
        start = f.f._verified_at
        arm = f.f.vertical_arrow_pause
        self.assertFalse(arm(1, r.direction_epoch+1, 100.2))
        self.assertFalse(arm(2, r.direction_epoch, 100.2))
        io._pressed_keys['w'] = 0
        self.assertFalse(arm(1, r.direction_epoch, 100.2))
        io._pressed_keys['w'] = 1
        self.assertTrue(arm(1, r.direction_epoch, 100.2))
        self.assertFalse(arm(1, r.direction_epoch, 100.4))
        self.assertFalse(arm(2, r.direction_epoch, 100.2, recover=True))
        f.now = 100.19
        self.assertTrue(arm(1, r.direction_epoch, 100.2, recover=True))
        self.assertEqual((r.deadline, f.f._verified_at, len(f.events)), (100.5, start, 2))

    def test_aux_up_first_independent_thread_releases_w_without_control_tick(self):
        f, _, r = self.rig(duration=.1, threaded=True)
        released = threading.Event()
        original = f.up
        def up(key):
            result = original(key)
            if key == 'w':
                released.set()
            return result
        f.up = up
        self.assertTrue(f.f.vertical_arrow_pause(1, r.direction_epoch, 100.22))
        f.now = 100.11
        self.assertTrue(released.wait(2.), '不得靠导航 tick 或主动 snapshot 才松 W')
        self.assertEqual([e[:2] for e in f.events], [('down', 'w'), ('down', 'space'), ('up', 'space'), ('up', 'w')])
        receipt = f.f.vertical_hold_snapshot(1)
        self.assertEqual((receipt.reason, receipt.safety_reason), ('deadline_expired', 'arrow_pause_deadline'))
        self.assertFalse(f.f.finish_vertical_confirmation(1, r.direction_epoch))

    def test_without_pause_post_confirmation_also_has_absolute_watchdog_wall(self):
        f, _, r = self.rig(duration=.1)
        f.now = 100.11; f.tick()
        self.assertTrue(f.f.vertical_hold_snapshot().release_confirmed)
        self.assertEqual(f.f.direction_held, 'W')
        self.assertFalse(f.f.finish_vertical_confirmation(2, r.direction_epoch))
        f.now = 100.71; f.tick()
        self.assertIsNone(f.f.direction_held)
        self.assertEqual(f.f.vertical_hold_snapshot().safety_reason, 'no_post_release_frame')
        self.assertFalse(f.f.finish_vertical_confirmation(1, r.direction_epoch))
