"""G11夹具/结果解析契约；仅进程内HTTP、MockRuntime与临时数据，不启动浏览器。"""
from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from tools.check_frontend_ui import cli_command, parse_result, validate_browser_result, disk_changes, saved_route_on_disk, verify_guide_images, verify_name_image, browser_source
from tools import check_frontend_ui as runner
from tools.desktop_fixture import snapshot_tree
from tools.frontend_ui_fixture import seed_name_fixture, seed_discovery_evidence, seed_ui_fixture, create_ui_app, BEFORE_REFRESH, AFTER_REFRESH
from viewer.data import kibo_cycle_start


class FrontendUiContracts(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        seed_ui_fixture(self.root)

    def client(self, readonly):
        app,runtime=create_ui_app(self.root,token='ui-test',readonly=readonly,static_dir=self.root/'no-build')
        self.addCleanup(runtime.shutdown)
        return self.enterContext(TestClient(app,base_url='http://127.0.0.1'))

    def values(self,client):
        schema=client.get('/api/config/schema').json()
        return {item['key']:item for category in schema['categories'] for item in category['items']}

    def test_fixture_is_synthetic_double_map_with_full_metadata(self):
        before=snapshot_tree(self.root)
        client=self.client(True)
        maps=client.get('/api/maps').json()['maps']
        self.assertEqual({item['id'] for item in maps},{'island','forest'})
        from src.experiment_registry import KEYS, MODULES
        values = self.values(client)
        self.assertEqual(len(values.keys()-KEYS),71)  # 普通设置与起飞／失败处理等标记。
        self.assertTrue(KEYS <= values.keys())
        for module in MODULES:
            self.assertEqual(values[module['key']]['default'],module['default'])
        tap_scale=values['B转身点按时长倍率']
        self.assertEqual((tap_scale['type'],tap_scale['default'],tap_scale['value']),('float',1.0,1.0))
        self.assertEqual((tap_scale['min'],tap_scale['max'],tap_scale['step']),(0.6,1.6,0.05))
        self.assertEqual(self.values(client)['镜头导航方案']['value'],'方案 AA Autopilot（及时领取实验）')
        for key in ('A大角快速转向','A跟随宽容恢复','B大角两阶段转向','B预测偏航恢复'):
            self.assertIs(self.values(client)[key]['value'],False,key)
        for key in ('B实测航迹镜头纠正','失败截图调试'):
            self.assertIs(self.values(client)[key]['value'],True,key)
        self.assertEqual(self.values(client)['地图']['value'],'验收甲地图')
        self.assertEqual((self.values(client)['急停热键']['type'],self.values(client)['急停热键']['value']),('hotkey',''))
        self.assertNotIn('爬升时间(秒)',self.values(client))  # 起飞爬升改由航线起飞点升降决定
        for mid in ('island','forest'):
            routes=client.get(f'/api/maps/{mid}/routes').json()['route_store']['routes']
            self.assertEqual({route['id'] for route in routes},{'201','202'})
            groups=client.get(f'/api/maps/{mid}/sightings').json()['data']['groups']
            self.assertEqual(len(groups),1)
            self.assertTrue(groups[0]['position_allowed'])
            self.assertIsNotNone(groups[0]['position'])
        self.assertEqual(snapshot_tree(self.root),before)

    def test_fixture_supplies_generated_authenticated_map_icon(self):
        client=self.client(True)
        self.assertEqual(client.get('/api/map-icons/special').status_code,401)
        response=client.get('/api/map-icons/special',headers={'X-Kibo-Token':'ui-test'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.headers['content-type'],'image/png')
        self.assertTrue(response.content.startswith(b'\x89PNG\r\n\x1a\n'))

    def test_fixture_report_viewer_uses_waypoint_records_not_boolean(self):
        client=self.client(True)
        for mid in ('island','forest'):
            for run in (0,1):
                with self.subTest(map_id=mid,run=run):
                    response=client.get(f'/api/maps/{mid}/viewer?run=g11-{mid}-{run}')
                    self.assertEqual(response.status_code,200)
                    body=response.json()
                    self.assertIsNot(body.get('ok'),False)
                    state=body['state']
                    self.assertEqual(state['run_id'],f'g11-{mid}-{run}')
                    self.assertIsInstance(state['run_passed'],list)
                    self.assertEqual(len(state['run_passed']),2 if run==0 else 0)

    def test_retired_altitude_key_stays_on_disk_but_is_not_a_setting_or_launch_requirement(self):
        path=self.root/'configs/SpecialKiboScanTask.json'
        values=json.loads(path.read_text(encoding='utf-8'))
        values['AA平滑升降']='未知旧值'
        path.write_text(json.dumps(values,ensure_ascii=False),encoding='utf-8')
        before=snapshot_tree(self.root)
        client=self.client(True)
        schema=client.get('/api/config/schema').json()
        self.assertNotIn('AA平滑升降',self.values(client))
        self.assertNotIn('smooth_altitude',[m['id'] for m in schema['experiments']['modules']])
        api=client.app.state.api
        self.assertTrue(api.command('start')['ok'])
        self.assertTrue(api.command('stop')['ok'])
        self.assertEqual(snapshot_tree(self.root),before)

    def test_readonly_controls_never_modify_fixture_files(self):
        before=snapshot_tree(self.root)
        client=self.client(True)
        for path,body in [('/api/config',{'key':'飞行速度(单位)','value':33}),
                          ('/api/maps/island/routes/reset',{})]:
            result=client.post(path,json=body,headers={'X-Kibo-Token':'ui-test'}).json()
            self.assertTrue(result['ok'])
            self.assertTrue(result['readonly'])
        self.assertEqual(self.values(client)['飞行速度(单位)']['value'],33)
        self.assertEqual(snapshot_tree(self.root),before)

    def test_writable_metadata_config_persists_only_inside_temp_root(self):
        client=self.client(False)
        result=client.post('/api/config',json={'key':'飞行速度(单位)','value':34},headers={'X-Kibo-Token':'ui-test'}).json()
        self.assertTrue(result['ok'])
        self.assertEqual(json.loads((self.root/'configs/SpecialKiboScanTask.json').read_text(encoding='utf-8'))['飞行速度(单位)'],34)

    def test_fixture_keeps_token_and_host_guards(self):
        client=self.client(True)
        self.assertEqual(client.post('/api/config',json={}).status_code,401)
        self.assertEqual(client.get('/api/health',headers={'Host':'evil.example'}).status_code,403)
        self.assertTrue(client.get('/api/health').json()['simulate'])

    def test_refresh_clock_crosses_beijing_0400_without_host_clock_changes(self):
        from datetime import datetime
        before=datetime.fromisoformat(BEFORE_REFRESH).timestamp()
        after=datetime.fromisoformat(AFTER_REFRESH).timestamp()
        self.assertEqual(after-before,3)
        self.assertEqual(kibo_cycle_start(after)-kibo_cycle_start(before),86400)

    def test_browser_result_is_required_not_just_zero_cli_exit(self):
        for stdout in ('### Ran Playwright code\ncode only','### Result\nnot-json'):
            with self.assertRaises(ValueError):parse_result(stdout)
        self.assertEqual(parse_result('### Result\n{"ok":false,"checks":[]}\n### Page'),{'ok':False,'checks':[]})
        self.assertEqual(parse_result('### Result\n```json\n{"ok":true}\n```'),{'ok':True})

    def test_cli_is_pinned_offline_and_does_not_download_dependencies(self):
        with patch('tools.check_frontend_ui.shutil.which',return_value='cached-npx'):
            args=cli_command()
        self.assertIn('--offline',args)
        self.assertIn('--no-install',args)
        self.assertIn('@playwright/cli@0.1.22',args)
        entry=(Path(__file__).resolve().parents[1]/'frontend/scripts/check-ui-flows.mjs').read_text(encoding='utf-8')
        self.assertIn('spawnSync(process.execPath',entry)
        self.assertIn('process.env.npm_execpath',entry)
        with patch('tools.check_frontend_ui.shutil.which',return_value=None),self.assertRaises(RuntimeError):cli_command()


    def test_partial_browser_success_cannot_be_reported_as_full_acceptance(self):
        for value in ({'ok':True,'checks':[]}, {'ok':'true','checks':[]}, ['not-an-object']):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_browser_result(value,True)
        self.assertEqual(validate_browser_result({'ok':False,'checks':[]},False),{'ok':False,'checks':[]})

    def test_readonly_detects_even_new_empty_directories(self):
        changed,ok=disk_changes({'existing/':None},{'existing/':None,'unexpected/':None},True,None)
        self.assertEqual(changed,['unexpected/'])
        self.assertFalse(ok)
        self.assertTrue(disk_changes({}, {}, True, None)[1])

    def test_writable_allows_only_current_saved_route_corridor(self):
        rid='custom-12345678-1234-1234-1234-123456789abc'
        paths={'configs/SpecialKiboScanTask.json':(1,1,'fixture'),
            'special_kibo_outputs/patrol_routes.json':(1,1,'fixture'),
            f'special_kibo_outputs/route_corridors/island/{rid}.png':(1,1,'fixture')}
        self.assertTrue(disk_changes({},paths,False,rid)[1])
        self.assertFalse(disk_changes({},paths,False,None)[1])
        paths['special_kibo_outputs/foreign.json']=(1,1,'fixture')
        self.assertFalse(disk_changes({},paths,False,rid)[1])


    def test_writable_display_generations_allow_only_new_bounded_objects(self):
        base={'configs/SpecialKiboScanTask.json':(1,1,'fixture'),
              'special_kibo_outputs/patrol_routes.json':(1,1,'fixture')}
        prefix='resource_setup/display_generations/'+'a'*24+'/'
        generation=prefix+'b'*32+'/'
        files={**base,'resource_setup/':None,'resource_setup/display_generations/':None,
               prefix:None,prefix+'active.json':(1,1,'fixture'),generation:None,
               generation+'meta.json':(1,1,'fixture'),generation+'0/':None,
               generation+'0/0_0.jpg':(1,1,'fixture'),generation+'4/':None,
               generation+'4/15_15.webp':(1,1,'fixture')}
        self.assertTrue(disk_changes({},files,False,None)[1])
        self.assertFalse(disk_changes({},files,True,None)[1])
        for name in ('resource_setup/foreign.json','cache/map_tiles/a/0/0_0.jpg',
                     prefix+'../active.json',prefix+'arbitrary.txt',generation+'5/0_0.jpg',
                     generation+'4/16_0.jpg',generation+'0/1_0.jpg',generation+'4/0_0.png',
                     generation+'4/00_00.jpg',generation+'4/0_0.jpg/../configs/x.json',
                     generation.replace('/','\\')+'meta.json'):
            with self.subTest(name=name):
                self.assertFalse(disk_changes({}, {**base,name:(1,1,'fixture')},False,None)[1])
        original=generation+'4/15_15.webp'
        self.assertFalse(disk_changes({original:(1,1,'old')},files,False,None)[1])
        self.assertFalse(disk_changes({original:(1,1,'old')},base,False,None)[1])
        self.assertFalse(disk_changes({'assets/map/original.png':(1,1,'old')},files,False,None)[1])

    def test_missing_cli_produces_failed_report_not_empty_success(self):
        output=self.root/'runner/out/case'
        with patch.object(runner,'ROOT',self.root/'runner'), patch.object(runner,'cli_command',side_effect=RuntimeError('无缓存CLI')), \
             patch.object(sys,'argv',['check-ui','--output',str(output)]), patch('builtins.print'):
            self.assertEqual(runner.main(),1)
        report=json.loads((output/'result.json').read_text(encoding='utf-8'))
        self.assertFalse(report['ok'])
        self.assertEqual(report['cases'],[])
        self.assertIn('无缓存CLI',report['reason'])


    def test_disk_evidence_requires_saved_custom_route_not_just_browser_reload(self):
        self.assertFalse(saved_route_on_disk(self.root,None))
        rid='custom-12345678-1234-1234-1234-123456789abc'
        self.assertFalse(saved_route_on_disk(self.root,rid))
        path=self.root/'special_kibo_outputs/patrol_routes.json'
        store=json.loads(path.read_text(encoding='utf-8'))
        route=dict(store['maps']['island']['routes']['201'],id=rid)
        store['maps']['island']['routes'][rid]=route
        path.write_text(json.dumps(store),encoding='utf-8')
        self.assertTrue(saved_route_on_disk(self.root,rid))
        self.assertFalse(disk_changes({}, {'configs/SpecialKiboScanTask.json':(1,1,'x')},False,rid)[1])


    def test_windows_loop_factory_uses_selector_without_global_policy_change(self):
        from skibo.server import event_loop
        with patch.object(event_loop.sys,'platform','win32'), patch.object(event_loop.asyncio,'SelectorEventLoop',return_value='selector') as factory, \
             patch.object(event_loop.asyncio,'set_event_loop_policy') as policy:
            self.assertEqual(event_loop.create_event_loop(),'selector')
        factory.assert_called_once_with()
        policy.assert_not_called()

    def test_other_platforms_keep_standard_loop_factory(self):
        from skibo.server import event_loop
        with patch.object(event_loop.sys,'platform','linux'), patch.object(event_loop.asyncio,'new_event_loop',return_value='standard') as factory:
            self.assertEqual(event_loop.create_event_loop(),'standard')
        factory.assert_called_once_with()

    def test_uvicorn_resolves_same_explicit_loop_factory(self):
        from uvicorn import Config
        from skibo.server.event_loop import LOOP_FACTORY,create_event_loop
        config=Config(app=object(),loop=LOOP_FACTORY,log_config=None)
        self.assertIs(config.get_loop_factory(),create_event_loop)

    def test_launcher_and_fixture_wire_same_loop_without_importing_launcher(self):
        project=Path(__file__).resolve().parents[1]
        for relative in ('app_desktop.py','tools/check_frontend_ui.py','tools/preview_frontend.py'):
            source=(project/relative).read_text(encoding='utf-8')
            self.assertIn('from skibo.server.event_loop import LOOP_FACTORY',source)
            self.assertIn('loop=LOOP_FACTORY',source)


    def guide_evidence(self, scale=1):
        from PIL import Image
        folder=self.root/'pixels';folder.mkdir(exist_ok=True)
        off=Image.new('RGB',(200,200),(20,40,60))
        coverage_off=off.copy()
        shade=tuple(round(.75*background+.25*color) for background,color in zip((20,40,60),(46,230,255)))
        for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
            off.putpixel((30+dx,30+dy),shade)
        coverage_on=off.copy()
        landmarks=[]
        for x,core,rim in [(80,(61,143,224),(120,200,255)),(140,(224,90,90),(255,89,100))]:
            off.putpixel((x,80),core);off.putpixel((x+5,80),(255,255,255));off.putpixel((x+7,80),rim)
            landmarks.append({'name':str(x),'center':[x,80],'core':core,'rim':rim})
        samples=[[20,140],[60,140],[100,140]]
        on=off.copy()
        for point in samples:on.putpixel(tuple(point),(100,130,150))
        if scale!=1:
            off=off.resize((200*scale,200*scale),Image.Resampling.NEAREST)
            on=on.resize((200*scale,200*scale),Image.Resampling.NEAREST)
            coverage_off=coverage_off.resize((200*scale,200*scale),Image.Resampling.NEAREST)
            coverage_on=coverage_on.resize((200*scale,200*scale),Image.Resampling.NEAREST)
        off.save(folder/'off.png');on.save(folder/'on.png')
        coverage_off.save(folder/'coverage-off.png');coverage_on.save(folder/'coverage-on.png')
        return {'offImage':str(folder/'off.png'),'onImage':str(folder/'on.png'),'viewport':[200,200],
            'samples':samples,'covered':[30,30],'bare':[10,10],'landmarks':landmarks,'canvasRatio':scale,
            'coverageOffImage':str(folder/'coverage-off.png'),'coverageOnImage':str(folder/'coverage-on.png'),
            'coverageColor':[46,230,255],'coverageAlpha':.25}

    def test_visible_guide_pixels_and_concentric_symbols_at_two_dprs(self):
        for scale in (1,2):
            evidence=self.guide_evidence(scale)
            report=verify_guide_images(evidence,self.root)
            self.assertTrue(report['ok'],report)
            self.assertEqual(report['screenshot_scale'],scale)

    def test_nonvisible_grid_or_missing_coverage_cannot_pass_on_canvas_metadata(self):
        from PIL import Image
        evidence=self.guide_evidence()
        with Image.open(evidence['offImage']) as image:image.save(evidence['onImage'])
        self.assertFalse(verify_guide_images(evidence,self.root)['ok'])
        evidence=self.guide_evidence()
        with Image.open(evidence['coverageOffImage']) as raw:
            raw.save(evidence['coverageOnImage'])
        self.assertFalse(verify_guide_images(evidence,self.root)['coverage_visible'])

    def test_coverage_same_point_contract_is_theme_independent_and_rejects_global_changes(self):
        from PIL import Image
        evidence=self.guide_evidence()
        for background in ((236,239,241),(20,40,60)):
            before=Image.new('RGB',(200,200),background)
            after=before.copy()
            shade=tuple(round(.75*a+.25*b) for a,b in zip(background,(46,230,255)))
            for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
                after.putpixel((30+dx,30+dy),shade)
            before.save(evidence['coverageOffImage']);after.save(evidence['coverageOnImage'])
            self.assertTrue(verify_guide_images(evidence,self.root)['coverage_visible'])
            after.putpixel((10,10),(0,0,0));after.save(evidence['coverageOnImage'])
            self.assertFalse(verify_guide_images(evidence,self.root)['coverage_visible'])
        evidence.pop('coverageOffImage')
        self.assertFalse(verify_guide_images(evidence,self.root)['ok'])

    def test_screenshot_path_outside_artifact_root_is_rejected(self):
        evidence=self.guide_evidence()
        evidence['offImage']=str(self.root.parent/'outside.png')
        self.assertFalse(verify_guide_images(evidence,self.root)['ok'])

    def test_browser_program_includes_map_aids_not_unexecuted_module_imports(self):
        source=browser_source()
        self.assertIn('async function mapAids',source)
        self.assertIn('guideEvidence = await mapAids',source)
        self.assertNotIn('import mapAids ',source)
        self.assertNotIn('export default ',source)

    def test_nonsquare_fixture_and_boss_catalog_have_explicit_geometry(self):
        client=self.client(True)
        geometry=client.get('/api/maps/forest/geometry').json()['map']
        self.assertEqual(geometry['world_size'],[600,300])
        self.assertEqual(geometry['bosses'][0]['name'],'验收乙Boss')
        self.assertEqual(geometry['minor_bosses'],[])  # 验收地图不在小Boss黑名单里


    def test_browser_program_executes_structured_evidence_helper(self):
        source=browser_source()
        self.assertIn('async function discoveryEvidence',source)
        self.assertIn('await discoveryEvidence(page, options',source)
        self.assertNotIn('import discoveryEvidence ',source)
        self.assertIn('人工确认坐标不伪称自动门控通过',source)
        self.assertIn('指纹失配锚点不恢复自动或人工坐标',source)

    def test_extended_evidence_fixture_keeps_one_current_island_group(self):
        seed_discovery_evidence(self.root)
        client=self.client(True)
        data=client.get('/api/maps/island/sightings').json()['data']
        self.assertEqual(data['located_count'],1)
        self.assertGreater(data['unlocated_count'],0)
        group=next(group for group in data['groups'] if group['position_allowed'])
        self.assertEqual(group['member_count'],2)
        self.assertIn('seed_discovery_evidence(root)',(Path(__file__).resolve().parents[1]/'tools/check_frontend_ui.py').read_text(encoding='utf-8'))


    def test_browser_program_gates_first_document_not_just_reload(self):
        source=browser_source()
        self.assertIn('async function mapStartup',source)
        self.assertIn('startupEvidence = await mapStartup',source)
        self.assertNotIn('import mapStartup ',source)
        self.assertIn("page.goto(options.base + '/?t='",source)
        runner_source=(Path(__file__).resolve().parents[1]/'tools/check_frontend_ui.py').read_text(encoding='utf-8')
        self.assertIn("'open','about:blank'",runner_source)

    def test_startup_cases_include_delay_missing_persisted_id_empty_and_recovery(self):
        source=browser_source()
        for evidence in ('目录未确认前六类地图读取均未发送','空目录不读取任何地图子资源',
                         '目录失败不继续读取地图子资源','目录重试成功后恢复有效地图读取',
                         '全部首屏场景均无失效地图请求','deleted-map'):
            self.assertIn(evidence,source)

    def test_injected_startup_failure_is_scoped_to_exact_directory_endpoint(self):
        source=browser_source()
        self.assertIn("message.location().url === options.base + '/api/maps'",source)
        self.assertIn('/status of 503/',source)
        self.assertIn('expectedStartupErrors',source)
        self.assertIn('startupFault = active',source)


    def test_map_loading_state_does_not_unmount_route_leave_guard(self):
        project=Path(__file__).resolve().parents[1]
        source=(project/'frontend/src/features/routes/RoutesPanel.tsx').read_text(encoding='utf-8')
        self.assertIn('if (!mapContext.ready)',source)
        self.assertIn('两份编辑草稿保留',source)
        app=(project/'frontend/src/App.tsx').read_text(encoding='utf-8')
        shell=app[app.index('export default function App()'):]
        self.assertLess(shell.index('useDesktopCloseGuard()'),shell.index('return ('))
        guard=(project/'frontend/src/lib/useDesktopCloseGuard.ts').read_text(encoding='utf-8')
        self.assertIn("window.addEventListener('beforeunload', beforeUnload)",guard)
        self.assertIn('useRouteDraft.getState().anyDirty()',guard)
        self.assertNotIn('useMapReadiness',app)
        browser=browser_source()
        self.assertIn('目录失败时运行控制仍可达',browser)
        self.assertIn('目录失败可暂停继续停止但不能重新启动',browser)


    def test_name_fixture_is_explicit_5000_point_catalog_not_user_assets(self):
        seed_name_fixture(self.root)
        client=self.client(True)
        before=snapshot_tree(self.root)
        geometry=client.get('/api/maps/forest/geometry').json()['map']
        self.assertEqual(len(geometry['spawns']),5000)
        self.assertEqual(len({point['point_id'] for point in geometry['spawns']}),5000)
        self.assertTrue(any(len(point['name'])>60 for point in geometry['spawns']))
        self.assertTrue(any(point['name'].startswith('<img') for point in geometry['spawns']))
        self.assertEqual(snapshot_tree(self.root),before)

    def test_name_flow_is_executed_and_required_not_only_imported(self):
        source=browser_source()
        self.assertIn('async function nameLabels',source)
        self.assertIn('nameEvidence = await nameLabels',source)
        self.assertNotIn('import nameLabels ',source)
        self.assertIn('平移复用保留的名称节点且不重建地图',source)
        self.assertIn('稀疏地图有空间时显示全部名称',source)

    def test_hidden_name_does_not_hide_points_in_actual_screenshot(self):
        from PIL import Image
        for ratio in (1,2):
            folder=self.root/f'name-pixels-{ratio}';folder.mkdir()
            image=Image.new('RGB',(100*ratio,100*ratio),(35,70,20))
            points=[{'id':str(i),'x':10+i*20,'y':20} for i in range(3)]
            for point in points:image.putpixel((point['x']*ratio,point['y']*ratio),(0,215,230))
            path=folder/'names.png';image.save(path)
            evidence={'image':str(path),'viewport':[100,100],'points':points}
            report=verify_name_image(evidence,self.root)
            self.assertTrue(report['ok'],report)
            self.assertEqual(report['screenshot_scale'],ratio)
            image.putpixel((points[0]['x']*ratio,points[0]['y']*ratio),(35,70,20));image.save(path)
            self.assertFalse(verify_name_image(evidence,self.root)['ok'])

    def test_name_screenshot_missing_evidence_or_escaping_path_is_not_success(self):
        self.assertFalse(verify_name_image(None,self.root)['ok'])
        self.assertFalse(verify_name_image({'image':str(self.root.parent/'outside.png')},self.root)['ok'])

    def test_name_canvas_counter_cannot_replace_screenshot_samples(self):
        from PIL import Image
        path=self.root/'forged-names.png'
        Image.new('RGB',(100,100),(35,70,20)).save(path)
        evidence={'image':str(path),'viewport':[100,100],'points':[],'pointPixels':500000}
        self.assertFalse(verify_name_image(evidence,self.root)['ok'])

    def test_name_screenshot_samples_require_distinct_ids_and_finite_coordinates(self):
        from PIL import Image
        path=self.root/'invalid-name-samples.png'
        Image.new('RGB',(100,100),(0,215,230)).save(path)
        for points in ([{'id':'a','x':20,'y':20}]*3,
                       [{'id':str(i),'x':float('nan'),'y':20} for i in range(3)]):
            evidence={'image':str(path),'viewport':[100,100],'points':points}
            self.assertFalse(verify_name_image(evidence,self.root)['ok'])


    def test_workspace_polish_flow_is_inlined_and_executed(self):
        source=browser_source()
        self.assertIn('async function workspacePolish',source)
        self.assertIn('await workspacePolish(page, options',source)
        self.assertNotIn('import workspacePolish ',source)
        self.assertIn('document.elementFromPoint',source)
        self.assertIn('两点间直接加号插入新航点',source)
        self.assertIn('页面独立图层缓存重载后恢复',source)

    def test_polish_and_smooth_altitude_checks_cannot_be_omitted_from_browser_acceptance(self):
        tree=ast.parse(inspect.getsource(validate_browser_result))
        required=next(node.value for node in ast.walk(tree) if isinstance(node,ast.Assign)
                      and any(isinstance(target,ast.Name) and target.id=='required' for target in node.targets))
        polish={'无偏好时默认新芽绿','列表圈号加号与移动切换紧凑且无重复段号','主题弹窗期间快捷键不切页或改后台草稿','主题弹窗实际颜色与取消焦点：深色/新芽绿','真实聚焦动画中覆盖位图与航点逐帧同步且有实际像素','减少动画聚焦后覆盖直接对齐且保持原始分辨率','弹窗Esc只取消确认不穿透停止任务','发现页修改不污染巡航页独立图层','页面独立图层缓存重载后恢复',
                '两点间直接加号插入新航点','整条陆行可将飞行航线转换为陆行',
                '独立外观导航同样保护未保存草稿',
                '提示实际浮在整页面板前且不被裁切：engine',
                '提示实际浮在整页面板前且不被裁切：logs'}
        smooth_altitude={'11项AA模块不再包含全局升降','实验设置不再提供全局升降开关',
                         '升降秒数自动跨阈值，手动选择可撤销重做或恢复自动','未选航点显示升降和停不停两个标签，零秒不显示'}
        mandatory=polish|smooth_altitude
        for readonly in (True,False):
            checks=[eval(compile(ast.Expression(node),'<browser-required>','eval'),{'readonly':readonly})
                    for node in required.elts]
            self.assertTrue(mandatory.issubset(checks))
            self.assertTrue(validate_browser_result({'ok':True,'checks':checks},readonly)['ok'])
            for missing in mandatory:
                with self.subTest(readonly=readonly,missing=missing),self.assertRaises(ValueError):
                    validate_browser_result({'ok':True,'checks':[name for name in checks if name!=missing]},readonly)


    def test_motion_checks_use_advancing_clock_then_restore_cycle_clock(self):
        source=browser_source()
        self.assertIn('await page.clock.setSystemTime(',source)
        self.assertLess(source.index('await page.clock.setSystemTime('),source.index('window.__coverageMotion ='))
        self.assertIn('await page.clock.setFixedTime(new Date(options.before))',source)
        self.assertIn('polishEvidence = await workspacePolish',source)
        self.assertIn('getImageData(u, v, 1, 1)',source)


    def test_workbench_flow_is_inlined_and_executed_with_long_routes(self):
        source=browser_source()
        self.assertIn('async function routeWorkbench',source)
        self.assertIn('workbenchEvidence = await routeWorkbench(page, options',source)
        self.assertNotIn('import routeWorkbench ',source)
        self.assertIn('for (const count of [30, 100])',source)
        self.assertIn('data-waypoint-properties',source)
        self.assertIn('长航线工作台编辑从未自动写入航线库',source)
        self.assertIn('100点地图键盘选点联动列表最小滚动',inspect.getsource(validate_browser_result))

    def test_long_route_import_is_validated_but_does_not_persist(self):
        before=snapshot_tree(self.root)
        client=self.client(False)
        for count in (30,100):
            document={'schema_version':1,'map_id':'island','route':{
                'id':f'custom-workbench-{count}','name':f'合成长航线{count}',
                'waypoints':[{'id':f'point-{i}','name':str(i+1),'x':-135+i%10*30,
                    'y':-120+i//10*24,'must_reach':i==0,'altitude_seconds':0,
                    'ground_arrival':i%3==1} for i in range(count)]}}
            response=client.post('/api/maps/island/routes/import',json=document,headers={'X-Kibo-Token':'ui-test'})
            self.assertEqual(response.status_code,200)
            payload=response.json()
            self.assertTrue(payload['ok'],payload)
            self.assertEqual(len(payload['route']['waypoints']),count)
        self.assertEqual(snapshot_tree(self.root),before)

    def test_workbench_uses_opt_in_non_scrolling_panel_without_changing_other_pages(self):
        project=Path(__file__).resolve().parents[1]
        panel=(project/'frontend/src/components/shell/Panel.tsx').read_text(encoding='utf-8')
        routes=(project/'frontend/src/features/routes/RoutesPanel.tsx').read_text(encoding='utf-8')
        self.assertIn('scrollBody = true',panel)
        self.assertIn('scrollBody={false}',routes)
        self.assertIn('data-route-edit-dock',routes)
        self.assertIn('properties={(selected, index)',routes)


    def test_editing_flow_runs_natural_keys_redo_and_real_error_pixels(self):
        source=browser_source()
        self.assertIn('async function routeEditing',source)
        self.assertIn('editingEvidence = await routeEditing(page, options',source)
        self.assertNotIn('import routeEditing ',source)
        self.assertIn("await number.press('-')",source)
        self.assertIn("await page.keyboard.type('1.5')",source)
        self.assertIn('Ctrl+Shift+Z真正重做而不是继续撤销',source)
        self.assertIn('异常航段实际Canvas像素为红色而非只存在诊断节点',source)

    def test_new_editing_checks_are_required_not_just_optional_report_labels(self):
        source=inspect.getsource(validate_browser_result)
        for name in ('逐键负号不会被改写为零','一次名称输入合并为一个撤销事务',
                     '过期目录诊断被拒绝且不会残留通过状态','自然输入撤销与诊断都没有自动写入航线库'):
            self.assertIn(name,source)


    def test_settings_flow_covers_current_groups_and_session_unlock(self):
        source=browser_source()
        required=inspect.getsource(validate_browser_result)
        for name in ('使用不含退役升降配置的真实81字段元数据','44项设置外配置仍保留在API schema中',
                     '普通与实验设置分组无重复遗漏','23项普通设置均可访问','航线失败配置使用后端的下拉值和选项标签，不再发出旧布尔字段','界面演示不允许失败后继续',
                     '实验入口默认隐藏','14项实验与兼容设置解锁后可访问','实验入口可重新关闭',
                     '巡航页没有掩膜开关','普通定位设置直接提供一个默认关闭的掩膜开关',
                     '11项AA模块不再包含全局升降','实验设置不再提供全局升降开关',
                     '升降秒数自动跨阈值，手动选择可撤销重做或恢复自动','未选航点显示升降和停不停两个标签，零秒不显示'):
            self.assertIn(name,source)
            self.assertIn(name,required)
        self.assertNotIn('使用真实58字段元数据',required)

    def test_evidence_and_environment_flows_do_not_return_before_checks(self):
        root=Path(__file__).resolve().parents[1]/'frontend/scripts'
        for filename in ('discovery-evidence-flows.mjs','environment-flows.mjs'):
            source=(root/filename).read_text(encoding='utf-8')
            self.assertNotIn('return { peerEvidence: true }',source)
            self.assertNotIn('return { environmentPageReached: true }',source)
        self.assertIn('await openDiagnostics()',browser_source())
        self.assertIn("page.locator('fieldset:not([disabled])').count()",browser_source())

    def test_environment_flow_is_inlined_and_executes_privacy_boundaries(self):
        source=browser_source()
        self.assertIn('async function environmentFlows',source)
        self.assertIn('environmentEvidence = await environmentFlows',source)
        self.assertNotIn('import environmentFlows ',source)
        for name in ('环境详情GET也保持令牌和Host保护','脱敏摘要不含本机路径令牌日志或配置内容',
                     '只有明确确认才复制路径且仍不含令牌','重新核对失败不能把缓存信息复制为最新结果',
                     '任务元数据未就绪时关于诊断仍独立可达','任务运行中环境诊断不受配置写锁禁用'):
            self.assertIn(name,source)
            self.assertIn(name,inspect.getsource(validate_browser_result))
