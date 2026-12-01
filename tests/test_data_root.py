"""D1：显式数据目录与模拟_internal资源目录隔离，不初始化输入/截图。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core.config import Config
from src.core.task_engine import BaseTask
from src.core.global_config_store import get_global_config
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from viewer.data import ViewerData

class DataRoots(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.resources=self.base/'packaged/_internal';self.resources.mkdir(parents=True)
        self.a=self.base/'用户数据甲';self.b=self.base/'用户数据乙'
        self.seed(self.a,'甲地图','route-a',21)
        self.seed(self.b,'乙地图','route-b',42)
        self.seed(self.resources,'错误资源地图','wrong',999)
        cwd=Path.cwd();os.chdir(self.resources);self.addCleanup(os.chdir,cwd)
        for target in ['src.core.interaction.Controller','src.core.task_engine.get_screen_capture']:
            guard=patch(target,side_effect=AssertionError('禁止创建真实输入或截图通道'));guard.start();self.addCleanup(guard.stop)
        roots=patch('src.tasks.onetime.special_kibo_scan_task.PROJECT_ROOT',self.resources);roots.start();self.addCleanup(roots.stop)

    def write(self, root, name, data):
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

    def seed(self, root, map_name, rid, speed):
        self.write(root,'assets/map/island.json',{'name':map_name,'world_size':[400,400],
                   'boundary':[[-150,-150],[150,-150],[150,150],[-150,150]],'teleports':[{'name':'普通TP','x':0,'y':0}]})
        routes={identity:{'id':identity,'name':identity,'waypoints':[{'id':'a','x':0,'y':0},{'id':'b','x':10,'y':10}]}
                for identity in [rid,rid+'-extra']}
        self.write(root,'special_kibo_outputs/patrol_routes.json',{'schema_version':1,'maps':{
            'island':{'active_route_id':rid,'routes':routes}}})
        self.write(root,'configs/SpecialKiboScanTask.json',{'地图':map_name,'飞行速度(单位)':speed,
                   '运行模式':'短程全流程巡航','_巡航航线选择':[rid]})
        self.write(root,'configs/Game Hotkey Config.json',{'key_jump':'J' if speed==21 else 'K'})
        self.write(root,'assets/map/patrol_points_island.json',{'points':[],'excluded':[{'source':{'point':{'x':0,'y':0},'title':map_name+'地标'}}]})

    def task(self, root):
        task=SpecialKiboScanTask(metadata_only=True,data_root=root);task.after_init();return task

    def snapshot(self):
        return {str(p.relative_to(self.base)):(p.read_bytes(),p.stat().st_mtime_ns) for p in self.base.rglob('*') if p.is_file()}

    def test_metadata_map_routes_and_config_use_same_explicit_root(self):
        before=self.snapshot();a=self.task(self.a);b=self.task(self.b)
        self.assertEqual(a._registry.directory,self.a/'assets/map')
        self.assertEqual(a._registry.names(),['甲地图']);self.assertEqual(b._registry.names(),['乙地图'])
        self.assertEqual(a.config['飞行速度(单位)'],21);self.assertEqual(b.config['飞行速度(单位)'],42)
        self.assertEqual(a.config['运行模式'],'录制模式')
        self.assertEqual(a.config['巡航航线'],['route-a'])
        self.assertEqual(a.storage_root,self.a)
        self.assertEqual(a.config.file_path,str(self.a/'configs/SpecialKiboScanTask.json'))
        self.assertEqual(a._route_options_for_ui(),['route-a','route-a-extra'])
        from src.map.patrol_drafts import landmark_tp_names
        self.assertEqual(landmark_tp_names(a._registry.get('甲地图'))[(0,0)],'甲地图地标')
        self.assertEqual([route.route_id for route in a._patrol_selected_routes(a._registry.get('甲地图'))],['route-a'])
        self.assertEqual({route['id'] for route in ViewerData(self.a,create_baseline=False).route_store_state('island')['routes']}, {'route-a','route-a-extra'})
        self.assertIsNone(a._interaction);self.assertIsNone(a._capture);self.assertIsNone(a._ocr_engine)
        self.assertEqual(self.snapshot(),before)

    def test_explicit_empty_selection_does_not_fall_back_to_stale_legacy_key(self):
        a=self.task(self.a)
        a.config['巡航航线']=[]
        self.assertEqual(a.config['_巡航航线选择'],['route-a'])
        self.assertEqual(len(a._patrol_selected_routes(a._registry.get('甲地图'))),2)
        self.assertEqual(json.loads((self.a/'configs/SpecialKiboScanTask.json').read_text(encoding='utf-8'))['巡航航线'],[])
        self.assertNotIn('巡航航线',json.loads((self.b/'configs/SpecialKiboScanTask.json').read_text(encoding='utf-8')))

    def test_global_config_cache_is_scoped_by_physical_directory(self):
        a=get_global_config('Game Hotkey Config',data_root=self.a)
        b=get_global_config('Game Hotkey Config',data_root=self.b)
        self.assertIsNot(a,b)
        self.assertEqual(a['key_jump'],'J');self.assertEqual(b['key_jump'],'K')
        os.chdir(self.a)
        self.assertIs(get_global_config('Game Hotkey Config'),a)
        self.assertEqual(self.task(self.a)._account_key_config()['key_jump'],'J')

    def test_nonmetadata_config_migration_stays_in_requested_directory(self):
        class IsolatedTask(BaseTask):
            config_key_migrations={'old':'new'}
            def __init__(self,**kwargs):
                super().__init__(**kwargs);self.default_config={'new':0}
        self.write(self.a,'configs/IsolatedTask.json',{'old':12})
        self.write(self.resources,'configs/IsolatedTask.json',{'old':999})
        before=(self.resources/'configs/IsolatedTask.json').read_bytes()
        task=IsolatedTask(data_root=self.a);task.after_init()
        self.assertEqual(task.config['new'],12)
        self.assertEqual((self.resources/'configs/IsolatedTask.json').read_bytes(),before)
        self.assertIsNone(task._capture);self.assertIsNone(task._interaction)

    def test_api_metadata_warmup_uses_root_without_chdir_or_writes(self):
        from skibo.server.api import Api
        from skibo.server.mock_runtime import MockRuntime
        before=self.snapshot();cwd=Path.cwd()
        api=Api(MockRuntime(self.a),self.a,readonly=True)
        api.warmup_async()
        self.assertTrue(api._meta_ready.wait(10))
        self.assertTrue(api.config_schema()['ready'],api._meta_error)
        self.assertEqual(api._meta_task._registry.directory,self.a/'assets/map')
        self.assertEqual(api._meta_task.config['地图'],'甲地图')
        self.assertEqual(Path.cwd(),cwd)
        self.assertEqual(self.snapshot(),before)

    def test_metadata_defaults_prefer_sprout_definition_but_use_only_present_original(self):
        root = self.base / '默认地图数据'
        for mid, name in (('felis', '弗利斯城邦'), ('sprout_valley', '新芽山谷')):
            self.write(root, f'assets/map/{mid}.json', {'name': name, 'base_image': f'{mid}.png',
                'boundary': [[0, 0], [20, 0], [20, 20], [0, 20]]})
        with patch('src.image.detection_assets.read_image', side_effect=AssertionError('元数据不得解码')):
            before = self.snapshot()
            self.assertEqual(self.task(root).config['地图'], '新芽山谷')
            self.assertEqual(self.snapshot(), before)
            # 显示副本不是导航原图，也不应参与元数据的原图存在判断。
            (root / 'assets/map/sprout_valley_display.png').write_bytes(b'fixture-display')
            (root / 'assets/map/felis.png').write_bytes(b'fixture-original')
            before = self.snapshot()
            self.assertEqual(self.task(root).config['地图'], '弗利斯城邦')
            self.assertEqual(self.snapshot(), before)

    def test_engine_boot_explicitly_wires_root_without_starting_runtime(self):
        import ast
        path=Path(__file__).resolve().parents[1]/'skibo/engine.py'
        module=ast.parse(path.read_text(encoding='utf-8'))
        calls=[node for node in ast.walk(module) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='SpecialKiboScanTask']
        self.assertEqual(len(calls),1)
        root=next(keyword.value for keyword in calls[0].keywords if keyword.arg=='data_root')
        self.assertEqual(ast.unparse(root),'self.root')
