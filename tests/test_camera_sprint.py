"""A冲刺调用合同：模拟辅助键回执，真实输入/界面不启动。"""
from dataclasses import dataclass, replace
from types import MethodType
from unittest.mock import patch
import unittest

from src.map.camera_navigation import PositionFix
from src.map.geometry import Point
from tools.camera_navigation_sim import fixture, short_route


@dataclass(frozen=True)
class SprintState:
    pressed_at: float
    released_at: float | None = None
    sprint_owned: bool = True
    release_confirmed: bool = False
    expired_reason: str | None = None


class CameraSprintTests(unittest.TestCase):
    def prepared(self, enabled=True):
        runner,task,physics,clock=fixture(short_route((600.,0.)),config={'冲刺加速':enabled})
        self.addCleanup(task._flight.release_all)
        runner.cursor=1
        flight=task._flight
        flight.sprint_state=None
        flight.sprint_calls=[]
        def snapshot(self):return self.sprint_state
        def start(self,deadline,*,cooldown,screen_guard):
            if not screen_guard():return False
            self.sprint_calls.append((deadline,cooldown))
            self.sprint_state=SprintState(clock.monotonic())
            return True
        def stop(self,reason='stopped'):
            if self.sprint_state:
                self.sprint_state=replace(self.sprint_state,released_at=clock.monotonic(),sprint_owned=False,
                                          release_confirmed=True,expired_reason=reason)
            return True
        flight.sprint_snapshot=MethodType(snapshot,flight)
        flight.start_sprint_until=MethodType(start,flight)
        flight.stop_sprint=MethodType(stop,flight)
        flight.verify=lambda: not flight.cancelled
        runner._forward(Point(600.,0.))
        for _ in range(6):
            clock.sleep(.25)
            frame,stamp=runner._guard()
            runner._sense(frame,stamp)
            runner._consume()
        nav=runner.nav
        nav.heading_phase='confirmed'
        nav.camera_source='minimap_arrow+W_follow'
        nav.last_fix=PositionFix(physics.position,clock.now,'minimap',8.,.8)
        nav.character_heading,nav.character_at=0.,clock.now
        return runner,task,physics,clock

    def test_enabled_straight_calls_auxiliary_without_restarting_W(self):
        runner,task,_,clock=self.prepared()
        nav=runner.nav
        before_epoch=task._flight.epoch
        before_speed=nav.speed
        runner._forward(Point(600.,0.))
        self.assertEqual(len(task._flight.sprint_calls),1)
        self.assertEqual(task._flight.epoch,before_epoch)
        self.assertEqual(task._flight.direction_held,'W')
        self.assertFalse([e for e in task._flight.events if e['event']=='W_up'])
        self.assertTrue(nav.sprint_learning_blocked)
        self.assertFalse(nav.speed_learning_paused)
        self.assertEqual(nav.speed,before_speed)
        self.assertGreater(nav.speed_upper,before_speed*2.)
        self.assertTrue(any(e['event']=='sprint_started' for e in runner.camera_report['events']))

    def test_disabled_or_uncertain_turning_near_goal_never_sprints(self):
        for condition in ('disabled','stale','following','near','must_reach','grace'):
            runner,task,physics,clock=self.prepared(condition!='disabled')
            nav=runner.nav
            if condition=='stale':nav.character_at=clock.now-1.
            if condition=='following':nav.heading_phase='following'
            if condition=='near':
                physics.position=Point(590.,0.)
                nav.last_fix=PositionFix(physics.position,clock.now,'minimap',8.,.8)
            if condition=='must_reach':runner.route[1]['must_reach']=True
            if condition=='grace':runner._follow_grace={'spent':False}
            runner._maybe_sprint(Point(600.,0.))
            self.assertFalse(task._flight.sprint_calls,condition)

    def test_active_sprint_is_not_restarted_and_turn_releases_auxiliary(self):
        runner,task,_,clock=self.prepared()
        runner._maybe_sprint(Point(600.,0.))
        runner._maybe_sprint(Point(600.,0.))
        self.assertEqual(len(task._flight.sprint_calls),1)
        runner._arc_steer(Point(500.,500.))
        self.assertFalse(task._flight.sprint_state.sprint_owned)
        self.assertTrue(task._flight.sprint_state.release_confirmed)
        self.assertEqual(task._flight.direction_held,'W')

    def test_postguard_geometry_is_rechecked_before_sprint(self):
        runner,task,_,clock=self.prepared()
        before=runner.nav.speed_upper
        calls=[]
        def safe(start,end):
            calls.append(start)
            return len(calls)==1
        runner.controller.safe_leg=safe
        runner._maybe_sprint(Point(600.,0.))
        self.assertEqual(len(calls),2)
        self.assertFalse(task._flight.sprint_calls)
        self.assertGreater(runner.nav.speed_upper,before,'请求未确认前不能擅自收窄已预留上界')

    def test_only_independent_stationary_evidence_releases_action_upper(self):
        runner,task,_,clock=self.prepared()
        runner._maybe_sprint(Point(600.,0.))
        upper=runner.nav.speed_upper
        task._flight.stop_sprint()
        runner._stop()
        self.assertEqual(runner.nav.speed_upper,upper)
        self.assertTrue(runner.nav.sprint_learning_blocked)
        runner.nav.confirm_stationary(clock.now)
        self.assertLess(runner.nav.speed_upper,upper)
        self.assertFalse(runner.nav.sprint_learning_blocked)

    def test_settle_releases_sprint_upper_only_with_fine_or_verified_bigmap(self):
        for evidence in ('fine','watch','structure'):
            with self.subTest(evidence=evidence):
                runner,task,physics,clock=self.prepared()
                runner._maybe_sprint(Point(600.,0.))
                upper=runner.nav.speed_upper
                task._flight.stop_sprint()
                runner._stop()
                fine_sense=runner._sense
                def sample(frame,stamp):
                    if evidence=='fine':
                        return fine_sense(frame,stamp)
                    runner.nav.last_fix=PositionFix(physics.position,stamp,'minimap',8.,
                        .3 if evidence=='watch' else .8,
                        method='structure_fallback' if evidence=='structure' else 'fine_watch')
                def before_anchor(reason):
                    self.assertEqual(runner.nav.speed_upper,upper)
                    self.assertTrue(runner.nav.sprint_learning_blocked)
                with patch.object(runner,'_sense',side_effect=sample), \
                        patch.object(runner,'_anchor',side_effect=before_anchor) as anchor:
                    runner._settle_stop()
                if evidence=='fine':
                    anchor.assert_not_called()
                else:
                    anchor.assert_called_once_with('turn_settle_evidence_timeout')
                    self.assertEqual(runner.nav.speed_upper,upper)
                    self.assertTrue(runner.nav.sprint_learning_blocked)
                    runner._anchor('turn_settle_evidence_timeout')
                    self.assertEqual(runner.nav.last_absolute.source,'bigmap')
                    self.assertTrue(runner.nav.last_absolute.verified)
                self.assertLess(runner.nav.speed_upper,upper)
                self.assertFalse(runner.nav.sprint_learning_blocked)
                self.assertFalse(task._flight._held_keys)

    def test_known_boundary_prevents_sprint_before_reserving_speed(self):
        runner,task,_,_=self.prepared()
        before=runner.nav.speed_upper
        runner.controller.safe_leg=lambda start,end:False
        runner._maybe_sprint(Point(600.,0.))
        self.assertFalse(task._flight.sprint_calls)
        self.assertEqual(runner.nav.speed_upper,before)


if __name__=='__main__':
    unittest.main()
