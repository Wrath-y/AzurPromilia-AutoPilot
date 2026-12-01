"""镜头入口分流和同帧大地图角色证据的生产 AST 合同，不导入任务后端。"""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

TASK=Path(__file__).resolve().parents[1]/'src/tasks/onetime/special_kibo_scan_task.py'


def method(name):
    tree=ast.parse(TASK.read_text(encoding='utf-8'),filename=str(TASK))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SpecialKiboScanTask')
    return deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name))


class EntryDispatchTests(unittest.TestCase):
    def entry(self):
        node=method('_patrol_follow_route')
        # 执行真实前缀分流；后面的原 WASD 循环只用标记替代，不重写条件。
        prefix=node.body[1:4] # docstring 后的升降记录重置、control 与 camera if
        self.assertIn('_patrol_altitude_done', ast.unparse(prefix[0]))  # 两种控制方式都要先重置
        self.assertTrue(isinstance(prefix[2],ast.If))
        node.body=prefix+[ast.Return(value=ast.Constant(value='fixed_legacy'))]
        ns={'PATROL_CONTROL_CAMERA':'转镜头 + W（实验）'}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(TASK),'exec'),ns)
        return ns['_patrol_follow_route']

    def test_camera_reaches_new_production_adapter(self):
        task=SimpleNamespace(_patrol_control_settings={'mode':'转镜头 + W（实验）'},_patrol_altitude_done={3},
                             _patrol_strategy_config=lambda:{'strategy':'大地图+小地图'})
        with patch('src.map.camera_patrol.follow_camera_route',return_value='new_camera') as follow:
            result=self.entry()(task,'controller','learning','route','origin',2.,start_counter=3)
        self.assertEqual(result,'new_camera')
        self.assertEqual(task._patrol_altitude_done,set())  # 镜头模式曾漏掉这一步：带升降的航点 AttributeError
        follow.assert_called_once_with(task,'controller','learning','route','origin',2.,start_counter=3)
        # 开头陆行段复用 _patrol_walk_leg：分派前必须读到本次策略，而非构造期的“仅大地图”默认值。
        self.assertEqual(task._patrol_strategy_cfg,{'strategy':'大地图+小地图'})

    def test_fixed_camera_never_calls_new_adapter(self):
        task=SimpleNamespace(_patrol_control_settings={'mode':'固定镜头 WASD'})
        with patch('src.map.camera_patrol.follow_camera_route') as follow:
            self.assertEqual(self.entry()(task,None,None,None,None,0.,start_counter=0),'fixed_legacy')
        follow.assert_not_called()

    def test_bigmap_character_uses_same_verified_pixel_and_original_stamp(self):
        node=method('_patrol_observe')
        block=next(n for n in node.body if isinstance(n,ast.If)
                   and '_camera_navigation_active' in ast.unparse(n.test) and 'result.verified' in ast.unparse(n.test))
        code=compile(ast.fix_missing_locations(ast.Module(body=[block],type_ignores=[])),str(TASK),'exec')
        evidence=SimpleNamespace(to_dict=lambda:dict(heading=115.,source='bigmap_arrow'))
        reader=SimpleNamespace(read=Mock(return_value=evidence))
        task=SimpleNamespace(_camera_navigation_active=True,_camera_navigation_reader=reader)
        frame=object();result=SimpleNamespace(verified=True,marker=SimpleNamespace(pixel=(958.5,536.)))
        exec(code,dict(self=task,result=result,frame=frame,stamp=123.))
        reader.read.assert_called_once_with(frame,source='bigmap_arrow',center=(958.5,536.))
        self.assertEqual(task._camera_bigmap_heading['captured_at'],123.)
        self.assertEqual(task._camera_bigmap_heading['heading'],115.)
        reader.read.reset_mock();result.verified=False
        exec(code,dict(self=task,result=result,frame=frame,stamp=124.))
        reader.read.assert_not_called()


class CheckpointCounterTests(unittest.TestCase):
    def test_camera_v3_checkpoint_preserves_real_accepted_count(self):
        function=method('_patrol_checkpoint')
        block=next(n for n in function.body if isinstance(n,ast.If)
                   and 'calibration_strategy' in ast.unparse(n.test))
        code=compile(ast.fix_missing_locations(ast.Module(body=[block],type_ignores=[])),str(TASK),'exec')
        task=SimpleNamespace(_minimap_localizations=0,_first_report={
            'camera_steering':{'implementation':'camera-navigation-v3'},
            'calibration_strategy':{'minimap_accepted':22,'minimap_localizations':0}})
        exec(code,{'self':task})
        self.assertEqual(task._first_report['calibration_strategy']['minimap_localizations'],22)
        task._first_report['camera_steering']={}
        task._minimap_localizations=7
        exec(code,{'self':task})
        self.assertEqual(task._first_report['calibration_strategy']['minimap_localizations'],7)


if __name__=='__main__':unittest.main()
