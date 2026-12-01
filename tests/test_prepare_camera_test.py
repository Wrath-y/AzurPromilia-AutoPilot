"""只新建测试副本的准备工具合同：不碰原日志、配置、路线或输入。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.prepare_camera_test import create_profile


class PrepareCameraTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.workspace=Path(self.temp.name)
        self.source=self.workspace/'source';self.source.mkdir()
        (self.source/'assets/map').mkdir(parents=True)
        (self.source/'local-ocr').mkdir()
        (self.source/'configs').mkdir()
        (self.source/'special_kibo_outputs').mkdir()
        self.write('assets/map/felis.json',dict(name='弗利斯城邦',base_image='felis.png',world_size=[8192,8192],
            minimap={'radius_m':60},boundary=[[-1000,-1000],[1000,-1000],[1000,1000],[-1000,1000]],
            teleports=[{'x':0.,'y':0.,'name':'星脉节点'}]))
        (self.source/'assets/map/felis.png').write_bytes(b'fake-not-decoded')
        self.write('configs/SpecialKiboScanTask.json',{'米↔单位换算':3.275,'巡航航线':['207'],'小地图可信分数':0.})
        self.write('special_kibo_outputs/patrol_routes.json',{'schema_version':1,'maps':{'felis':{'routes':{'207':{
            'id':'207','name':'原路线','waypoints':[{'id':'tp','x':0.,'y':0.},{'id':'one','x':0.,'y':500.}]}}}}})
        for folder in ('logs','checkpoints','cache'):
            (self.source/folder).mkdir();(self.source/folder/'existing.txt').write_text('用户原记录',encoding='utf-8')
        self.before={p.relative_to(self.source).as_posix():p.read_bytes() for p in self.source.rglob('*') if p.is_file()}
        self.target=self.workspace/'out/new-camera-test'
    def write(self,relative,value):
        (self.source/relative).write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')
    def test_source_is_untouched_and_history_is_not_inherited(self):
        report=create_profile(self.source,self.target,workspace=self.workspace)
        after={p.relative_to(self.source).as_posix():p.read_bytes() for p in self.source.rglob('*') if p.is_file()}
        self.assertEqual(after,self.before)
        self.assertFalse((self.target/'logs').exists())
        self.assertFalse((self.target/'checkpoints').exists())
        self.assertFalse((self.target/'special_kibo_outputs/tp_observations.json').exists())
        self.assertEqual(report['selected_route'],'g37-straight')
        config=json.loads((self.target/'configs/SpecialKiboScanTask.json').read_text(encoding='utf-8'))
        self.assertEqual(config['巡航航线'],['g37-straight'])
        self.assertEqual(config['_全图巡航时长上限(秒)'],90)
        self.assertFalse(config['冲刺加速'])
    def test_existing_output_is_never_overwritten(self):
        self.target.mkdir(parents=True);(self.target/'keep.txt').write_text('不要动',encoding='utf-8')
        with self.assertRaises(ValueError):create_profile(self.source,self.target,workspace=self.workspace)
        self.assertEqual((self.target/'keep.txt').read_text(encoding='utf-8'),'不要动')
    def test_output_outside_out_or_inside_source_is_rejected(self):
        for target in (self.workspace/'outside',self.workspace/'out',self.source/'out/new'):
            with self.subTest(target=target),self.assertRaises(ValueError):
                create_profile(self.source,target,workspace=self.workspace)
    def test_default_launcher_is_mock_and_real_requires_manual_confirmation(self):
        create_profile(self.source,self.target,workspace=self.workspace)
        script=(self.target/'启动镜头短测试.ps1').read_text(encoding='utf-8-sig')
        self.assertIn('param([switch]$Real)',script)
        self.assertIn('Read-Host',script)
        self.assertIn("-cne 'REAL'",script)
        self.assertIn('if ($Real)',script)
        self.assertNotIn('Start-Process',script)
        self.assertIn('--preflight',script)
    def test_two_routes_have_real_geometry_and_no_ground_or_altitude_actions(self):
        report=create_profile(self.source,self.target,workspace=self.workspace)
        routes=report['routes'];self.assertEqual([len(r['waypoints']) for r in routes],[2,3])
        self.assertAlmostEqual(routes[0]['waypoints'][1]['y']/3.275,50.,places=3)
        self.assertTrue(all(not p['ground_arrival'] and not p['must_reach'] and p['altitude_seconds']==0.
                            for r in routes for p in r['waypoints']))


    def test_201_profile_uses_201_coordinates_without_changing_source(self):
        original=json.loads((self.source/'special_kibo_outputs/patrol_routes.json').read_text(encoding='utf-8'))
        route=dict(original['maps']['felis']['routes']['207'])
        route['id']='201'
        route['waypoints']=[{'id':'tp201','x':100.,'y':0.},{'id':'end201','x':100.,'y':600.}]
        original['maps']['felis']['routes']['201']=route
        self.write('special_kibo_outputs/patrol_routes.json',original)
        before=(self.source/'special_kibo_outputs/patrol_routes.json').read_bytes()
        report=create_profile(self.source,self.target,workspace=self.workspace,source_route='201')
        self.assertEqual(report['source_route'],'201')
        self.assertEqual(report['routes'][0]['waypoints'][0]['x'],100.)
        self.assertIn('G40-01',report['routes'][0]['name'])
        self.assertEqual((self.source/'special_kibo_outputs/patrol_routes.json').read_bytes(),before)

    def test_unknown_source_route_is_rejected_before_creating_output(self):
        with self.assertRaises(ValueError):
            create_profile(self.source,self.target,workspace=self.workspace,source_route='999')
        self.assertFalse(self.target.exists())


if __name__=='__main__':unittest.main()
