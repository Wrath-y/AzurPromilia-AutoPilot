"""未达标候选的显式集成测试；失败保留，不纳入生产默认发现。"""
from pathlib import Path
import unittest
from tools.benchmark_camera_navigation import isolated_legacy
from tools.camera_navigation_benchmark_sim import fixture, short_route


def setUpModule():
    isolated_legacy(Path(__file__).resolve().parents[3] / 'src/map/candidates/path_control_v1')
from src.map.camera_path_control import VERSION


class PathRunnerTests(unittest.TestCase):
    def run_route(self,points,**kwargs):
        runner,task,physics,clock=fixture(short_route(*points),**kwargs)
        try:
            result=runner.run()
        except Exception as exc:
            self.fail(f'{exc}; controller={runner.camera_report.get("controller")}; tail={runner.camera_report["events"][-18:]}')
        self.assertEqual(result['status'],'complete')
        self.assertEqual(len(result['passed']),len(points)+1)
        self.assertFalse(any(p['kind']=='skipped' for p in result['passed']))
        self.assertFalse(task._flight._held_keys)
        self.assertEqual(runner.camera_report['implementation'],VERSION)
        self.assertFalse(any(e.get('mode')=='snap' for e in runner.camera_report['events']))
        self.assertLess(clock.now-100,180)
        return runner,task,physics

    def test_straight_and_infeasible_right_angle_complete_without_skips(self):
        for points in (((0,90),),((0,90),(90,90),(90,180))):
            with self.subTest(points=points):
                self.run_route(points,config={'镜头弧线过点':True})

    def test_sensitivity_error_still_completes(self):
        self.run_route(((0,90),),true_ppd=18.)

    def test_missing_arrow_does_not_interrupt_measured_displacement_follow(self):
        runner,task,physics,clock=fixture()
        runner.reader.visible=lambda frame:False
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertFalse(task._flight._held_keys)


if __name__=='__main__':unittest.main()
