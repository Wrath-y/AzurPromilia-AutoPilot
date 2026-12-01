"""恢复窗口交接、引擎互斥与手飞 HUD；全部窗口、输入和会话都用替身。"""
from pathlib import Path
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pywintypes

from skibo.engine import EngineRuntime
from skibo.hud_model import CONFIG_KEY, heading_chevron, project_minimap, project_snapshot
from skibo.hud_host import HudHost
from src.interaction import foreground
from src.map.patrol_recovery import Policy
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class FocusHandoffTests(TestCase):
    def setUp(self):
        self.gui = self.enterContext(patch.object(foreground, 'win32gui'))
        self.gui.GetClientRect.return_value = (0, 0, 1920, 1080)
        self.process = self.enterContext(patch.object(foreground, 'win32process'))
        self.process.GetWindowThreadProcessId.return_value = (99, 7)
        self.find = self.enterContext(patch('src.core.game_window.find_game_hwnd', return_value=12))
        self.task = SimpleNamespace(enabled=True, executor=SimpleNamespace(paused=False, exit_event=SimpleNamespace(is_set=lambda:False)),
            _patrol_recovery_guard=lambda:True, _patrol_interrupted=False, config={'航线失败处理':'teleport'},
            _flight=SimpleNamespace(interruption_reason=None,release_all=Mock(return_value=True)),
            validate_patrol_recovery=Mock(), get_game_hwnd=lambda:12, _first_stage=Mock(), sleep=Mock(),
            _patrol_check_retry_input=Mock())
        self.report={}

    def handoff(self):
        launch=SimpleNamespace(candidate=object(), policy=Policy.TELEPORT)
        SpecialKiboScanTask._patrol_recovery_handoff(self.task, launch, self.report)

    def test_one_activation_after_three_seconds(self):
        log=[]
        self.task.sleep.side_effect=lambda s:log.append(('wait',s))
        self.gui.SetForegroundWindow.side_effect=lambda hwnd:log.append(('activate',hwnd))
        self.gui.GetForegroundWindow.side_effect=[5,12]
        self.handoff()
        self.assertEqual(log,[('wait',3.),('activate',12),('wait',foreground.SETTLE_SECONDS)])
        self.assertEqual(self.report['handoff'],'foreground_confirmed')
        self.task._patrol_check_retry_input.assert_called_once()

    def test_already_front_or_cancelled(self):
        self.gui.GetForegroundWindow.return_value=12
        self.handoff(); self.gui.SetForegroundWindow.assert_not_called()
        self.task._patrol_recovery_guard=lambda:False
        with self.assertRaises(NavigationError):self.handoff()
        self.gui.SetForegroundWindow.assert_not_called()

    def test_windows_denial_marks_pre_input_failure_for_manual_retry(self):
        self.gui.GetForegroundWindow.return_value=5
        self.gui.SetForegroundWindow.side_effect=pywintypes.error(5,'SetForegroundWindow','denied')
        with self.assertRaisesRegex(NavigationError,'未传送'):self.handoff()
        self.gui.SetForegroundWindow.assert_called_once_with(12)
        self.assertEqual(self.report['handoff'],'focus_unavailable')
        self.task._patrol_check_retry_input.assert_not_called()

    def test_replaced_hwnd_or_unreleased_inputs_never_activate(self):
        self.gui.GetForegroundWindow.return_value=5
        self.find.side_effect=[12,13]
        with self.assertRaisesRegex(NavigationError,'更换'):self.handoff()
        self.gui.SetForegroundWindow.assert_not_called()
        self.task._flight.release_all.return_value=False
        self.report.clear()
        with self.assertRaisesRegex(NavigationError,'松键'):self.handoff()
        self.assertNotIn('handoff',self.report)


class RecordingHostTests(TestCase):
    def setUp(self):
        self.runtime=EngineRuntime(Path('.'))
        self.runtime.runner=SimpleNamespace(stop=Mock(return_value=True))
        self.runtime.task=SimpleNamespace(enabled=False, paused=False, config={CONFIG_KEY:False})
        self.cancel=Mock()
        self.api=SimpleNamespace(readonly=False, recording_stop=Mock(return_value={'ok':True}),
            recording_window=Mock(return_value=(70,75)), recording_status=Mock(return_value={'recording':{
                'session_id':'a', 'status':'recording','stage':'正在录制','elapsed':6.,'heading':90.,
                'points':[dict(x=i,y=i,segment=1+(i>1)) for i in range(4)], 'actions':[{}],
                'current':dict(x=3,y=3,heading=90.,captured_at=time.perf_counter(),
                               expires=time.perf_counter()+.45,expires_at_ms=int(time.time()*1000+450))}}))
        self.host=HudHost(self.runtime,self.api,hud_factory=Mock())

    def test_recording_owns_capture_until_worker_releases(self):
        old=self.runtime.start_guard();lease=self.runtime.acquire_recording(self.cancel)
        self.assertFalse(old());self.assertFalse(self.runtime.release_recording(object()))
        self.assertFalse(self.runtime.resume())
        with self.assertRaisesRegex(RuntimeError,'录制'):self.runtime.start()
        self.assertTrue(self.runtime.panic_stop());self.cancel.assert_called_once()
        self.runtime.runner.stop.assert_not_called(); self.assertTrue(self.runtime.recording_active)
        self.assertTrue(self.runtime.release_recording(lease));self.assertFalse(self.runtime.recording_active)

    def test_stopped_recording_hides_while_old_worker_still_holds_lease(self):
        lease=self.runtime.acquire_recording(self.cancel)
        self.api.recording_status.return_value['recording']['status']='stopped'
        self.assertFalse(self.host.snapshot()['hud_visible'])
        self.assertTrue(self.runtime.recording_active)
        self.runtime.release_recording(lease)

    def test_hud_keeps_recording_identity_but_disables_stop_during_tail(self):
        lease = self.runtime.acquire_recording(self.cancel)
        try:
            before = project_snapshot(self.host.snapshot())
            self.assertEqual(before.action, 'record-stop:a')
            self.api.recording_status.return_value['recording']['guide'] = {
                'phase':'finishing', 'substep':'finishing', 'end_state':'pending_fix', 'text':'等待末次定位'}
            snapshot = self.host.snapshot()
            state = project_snapshot(snapshot)
            self.assertTrue(snapshot['hud_visible'])
            self.assertEqual((state.recording_id, state.action, state.status, state.guide),
                             ('a', '', '停录收尾', '等待末次定位'))
        finally:
            self.runtime.release_recording(lease)

    def test_points_do_not_bridge_gaps_and_missing_heading_is_not_carried(self):
        lease=self.runtime.acquire_recording(self.cancel)
        state=project_snapshot(self.host.snapshot()); mm=project_minimap(state)
        self.assertEqual(state.action,'record-stop:a'); self.assertEqual(len(mm.paths),2)
        self.assertEqual((state.point_metric,state.route_metric,state.task_eta),('4 点','1 动作','00:06'))
        arrow=heading_chevron(mm.position,state.heading);self.assertLess(arrow[1][1],arrow[0][1])
        self.api.recording_status.return_value['recording']['current']['heading']=None
        self.assertFalse(heading_chevron(mm.position,project_snapshot(self.host.snapshot()).heading))
        self.assertTrue(self.host._stop_recording('a')['ok']);self.api.recording_stop.assert_called_once_with('a')
        self.runtime.release_recording(lease);self.assertFalse(self.host._stop_recording('a')['ok'])
        self.assertFalse(self.host.config()[CONFIG_KEY]);self.assertFalse(self.runtime.task.config[CONFIG_KEY])
