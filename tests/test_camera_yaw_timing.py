"""编译生产派发/临时指针设置方法，所有OS函数为替身，绝不发键鼠输入。"""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
import unittest
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1]


def offline_flight(clock):
    file=ROOT/'src/interaction/flight.py'
    tree=ast.parse(file.read_text(encoding='utf-8'),filename=str(file))
    original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlightController')
    names={'_dispatch_yaw','_fail_yaw','_write_pointer_acceleration','camera_yaw','camera_yaw_moving','_reject_yaw'}
    cls=ast.ClassDef(name='FlightController',bases=[],keywords=[],decorator_list=[],
                    body=[deepcopy(n) for n in original.body if isinstance(n,ast.FunctionDef) and n.name in names])
    ns={'time':clock,'TURN_STEPS':4,'game_input_allowed':lambda task:True}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(file),'exec'),ns)
    result=ns['FlightController']
    result._SPI_SETMOUSE=4
    return result


class YawTimingTests(unittest.TestCase):
    def setUp(self):
        self.now=100.
        self.clock=SimpleNamespace(perf_counter=lambda:self.now)
        self.type=offline_flight(self.clock)
        self.flight=self.type()
        self.flight._read_pointer_acceleration=Mock(return_value=[6,10,1])
        self.flight._write_pointer_acceleration=Mock(return_value=True)
        self.flight._cancel=threading.Event()
        self.flight.release_all=Mock()
        self.flight._verify_locked=Mock(return_value=True)
        self.flight.task=SimpleNamespace(active_and_send_mouse_delta=Mock(return_value=True))
        self.flight._interrupt_reason=None
        self.flight._lock=threading.RLock()
        self.flight._held_keys=set()
        self.flight._forward_opt_in=False
        self.flight.forward_key='W'
        self.flight._check_screen_guard=Mock(return_value=True)

    def test_success_restores_settings_and_records_only_dispatch_confirmation(self):
        self.assertIs(self.flight._dispatch_yaw(115),True)
        self.assertEqual(self.flight._write_pointer_acceleration.call_args_list[0].args,([0,0,0],))
        self.assertEqual(self.flight._write_pointer_acceleration.call_args_list[-1].args,([6,10,1],))
        self.assertFalse(self.flight._cancel.is_set())
        self.assertEqual(self.flight.last_yaw_dispatch['status'],'dispatched')
        self.assertFalse(self.flight.last_yaw_dispatch['persistent_pointer_change'])

    def test_already_disabled_acceleration_is_not_changed(self):
        self.flight._read_pointer_acceleration.return_value=[6,10,0]
        self.assertIs(self.flight._dispatch_yaw(-139),True)
        self.flight._write_pointer_acceleration.assert_not_called()
        self.assertFalse(self.flight.last_yaw_dispatch['pointer_adjusted'])

    def test_unavailable_settings_stop_before_any_mouse_send(self):
        for saved in (None,[],[6,10],[6,10,True]):
            with self.subTest(saved=saved):
                self.flight._read_pointer_acceleration.return_value=saved
                self.assertIs(self.flight._dispatch_yaw(115),False)
                self.flight.task.active_and_send_mouse_delta.assert_not_called()
                self.assertEqual(self.flight.last_yaw_dispatch['status'],'pointer_read_failed')

    def test_unconfirmed_adjustment_still_attempts_restore_and_never_sends(self):
        self.flight._write_pointer_acceleration.side_effect=[False,True]
        self.assertIs(self.flight._dispatch_yaw(115),False)
        self.flight.task.active_and_send_mouse_delta.assert_not_called()
        self.assertEqual(self.flight._write_pointer_acceleration.call_count,2)
        self.assertTrue(self.flight._cancel.is_set())

    def test_send_exception_restores_and_cancels(self):
        self.flight.task.active_and_send_mouse_delta.side_effect=RuntimeError('离线派发故障')
        with self.assertRaises(RuntimeError):self.flight._dispatch_yaw(115)
        self.assertEqual(self.flight._write_pointer_acceleration.call_args.args,([6,10,1],))
        self.assertTrue(self.flight._cancel.is_set())
        self.flight.release_all.assert_called()

    def test_restore_failure_is_unconfirmed_not_a_heading_commit(self):
        self.flight._write_pointer_acceleration.side_effect=[True,False]
        self.assertIs(self.flight._dispatch_yaw(115),False)
        self.assertEqual(self.flight.last_yaw_dispatch['status'],'pointer_restore_failed')
        self.assertTrue(self.flight._cancel.is_set())

    def test_post_dispatch_gate_denial_is_not_retried(self):
        self.flight._verify_locked.return_value=False
        self.assertIs(self.flight._dispatch_yaw(115),False)
        self.flight.task.active_and_send_mouse_delta.assert_called_once()
        self.assertTrue(self.flight._cancel.is_set())

    def test_separate_stage_latencies_are_not_reported_as_role_follow_time(self):
        def call(value):self.now+=.25;return True
        self.flight._write_pointer_acceleration.side_effect=call
        def send(*args,**kwargs):self.now+=.8;return True
        self.flight.task.active_and_send_mouse_delta.side_effect=send
        self.assertIs(self.flight._dispatch_yaw(115),True)
        info=self.flight.last_yaw_dispatch
        self.assertAlmostEqual(info['pointer_adjust_seconds'],.25)
        self.assertAlmostEqual(info['mouse_send_seconds'],.8)
        self.assertAlmostEqual(info['pointer_restore_seconds'],.25)
        self.assertAlmostEqual(info['elapsed_seconds'],1.3)

    def test_temporary_setting_api_has_no_persistence_or_broadcast_flags(self):
        class IntFactory:
            def __mul__(self,count):return lambda *args:list(args)
        api=Mock(return_value=1)
        ctypes=SimpleNamespace(c_int=IntFactory(),windll=SimpleNamespace(user32=SimpleNamespace(SystemParametersInfoW=api)))
        with patch.dict(sys.modules,{'ctypes':ctypes}):
            self.assertIs(self.type._write_pointer_acceleration([6,10,1]),True)
        self.assertEqual(api.call_args.args,(4,0,[6,10,1],0))


    def test_stopped_yaw_while_moving_has_specific_rejection_stage(self):
        self.flight._held_keys={'W'}
        self.assertIs(self.flight.camera_yaw(115,screen_guard=lambda:True),False)
        self.assertEqual(self.flight.last_yaw_dispatch['status'],'movement_or_input_gate_denied')
        self.flight.task.active_and_send_mouse_delta.assert_not_called()

    def test_fresh_guard_denial_does_not_reuse_previous_successful_timing(self):
        self.flight.last_yaw_dispatch={'at':1.,'status':'dispatched'}
        self.flight._check_screen_guard.return_value=False
        self.assertIs(self.flight.camera_yaw(115,screen_guard=lambda:False),False)
        self.assertEqual(self.flight.last_yaw_dispatch['status'],'screen_guard_denied')
        self.assertEqual(self.flight.last_yaw_dispatch['at'],100.)
        self.flight.task.active_and_send_mouse_delta.assert_not_called()

    def test_moving_yaw_requires_owned_W(self):
        self.assertIs(self.flight.camera_yaw_moving(115,screen_guard=lambda:True),False)
        self.assertEqual(self.flight.last_yaw_dispatch['status'],'forward_or_input_gate_denied')
        self.flight.task.active_and_send_mouse_delta.assert_not_called()


if __name__=='__main__':unittest.main()
