"""G11合成双地图夹具：仅MockRuntime/metadata_only，不复制真实用户目录或游戏素材。"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import copy
import hashlib
import json
from pathlib import Path

from PIL import Image
from tools.desktop_fixture import seed_fixture

BEFORE_REFRESH = '2026-10-25T03:59:58+08:00'
AFTER_REFRESH = '2026-10-25T04:00:01+08:00'


def write_json(root, relative, payload):
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')


def seed_ui_fixture(root: Path):
    seed_fixture(root, '验收甲', 21)
    portraits=root/'assets/map/portraits'
    portraits.mkdir(parents=True,exist_ok=True)
    Image.new('RGBA',(16,16),(40,160,120,255)).save(portraits/'special.png')
    icon=(portraits/'special.png').read_bytes()
    write_json(root,'assets/map/portraits/manifest.json',{'schema':1,'assets':{
        'special':{'path':'special.png','bytes':len(icon),'sha256':hashlib.sha256(icon).hexdigest()}}})
    store = {'schema_version': 1, 'maps': {}}
    stamp = datetime(2026, 10, 25, 3, 59, 30, tzinfo=timezone(timedelta(hours=8))).timestamp()
    for index, (mid, name) in enumerate([('island', '验收甲地图'), ('forest', '验收乙地图')]):
        if mid == 'forest':
            write_json(root, 'assets/map/forest.json', {
                'name': name, 'world_size': [600, 300], 'base_image': 'forest.png',
                'boundary': [[-270,-135],[270,-135],[270,135],[-270,135]],
                'teleports': [{'name':'验收乙TP','x':0,'y':0}]})
            Image.new('RGB', (128,64), (35,70,20)).save(root / 'assets/map/forest.png')
        document=json.loads((root/f'assets/map/{mid}.json').read_text(encoding='utf-8'))
        document['bosses']=[{'name':('验收甲Boss' if mid=='island' else '验收乙Boss'),'x':-80,'y':40}]
        write_json(root,f'assets/map/{mid}.json',document)
        routes = {}
        for number in (201, 202):
            rid = str(number)
            routes[rid] = {'id':rid, 'name': f'{name}航线{rid}', 'waypoints':[
                {'id':rid+'a','x':0,'y':0,'name':'TP起点','must_reach':True},
                {'id':rid+'b','x':30+index*10,'y':20+(number-201)*40,'name':'合成终点'}]}
        store['maps'][mid] = {'active_route_id':'201', 'routes':routes}
        for run in (0,1):
            route = routes[str(201+run)]
            folder = f'checkpoints/short_full_patrol/g11-{mid}-{run}'
            write_json(root, folder+'/summary.json', {'map_id':mid,'status':f'{name}报告{run}',
                'planned_routes':[route], 'trajectory':[{**p,'kind':'verified','segment_id':0} for p in route['waypoints']],
                'units_per_meter':1,'run_passed':[
                    {**point,'point_id':point['id'],'kind':'verified'} for point in route['waypoints']
                ] if run==0 else [],'pulse_count':run+7})
            if run == 0:
                record={'id':'g11-special','first_seen':stamp-1,'last_seen':stamp,'estimated_world':[30,20],
                    'world_estimate':[30,20],'player_pose':[30,20],'observations':3,'uncertainty_units':1,
                    'icon':{'pixel_offset':[0,0]},'scale_assumption':{'radius_m':60,'effective_radius_px':84.8,'north_up':True}}
                write_json(root, folder+'/special_icons/sightings.json', {'map_id':mid,'sightings':[record]})
                write_json(root, folder+'/eggs.json', {'map_id':mid,'eggs':[record]})
    write_json(root,'special_kibo_outputs/patrol_routes.json',store)
    write_json(root,'configs/SpecialKiboScanTask.json', {'地图':'验收甲地图','飞行速度(单位)':21,
        '米↔单位换算':1,'运行模式':'全地图巡航','扫描方式':'航点位巡航','巡航航线':[]})



def seed_discovery_evidence(root: Path):
    """G13只扩充合成夹具；旧基础夹具的计数契约仍可独立验证。"""
    folder = 'checkpoints/short_full_patrol/g11-island-0'
    path = root / (folder + '/special_icons/sightings.json')
    document = json.loads(path.read_text(encoding='utf-8'))
    base = document['sightings'][0]
    base['classification'] = 'special'
    stamp = base['last_seen']
    peer = {**copy.deepcopy(base), 'id': 'g13-peer', 'first_seen': stamp-12,
            'last_seen': stamp-2, 'observations': 2, 'estimated_world': [999,999],
            'icon': {'pixel_offset': [70,0]}}
    peer['coordinate_anchor'] = {
        'position': [31,20], 'timestamp': stamp-10, 'uncertainty_units': 1,
        'coordinate_policy_version': 1, 'coordinate_eligible': True,
        'coordinate_status': 'near_center_anchor', 'trusted_radius_m': 35,
        'player_pose': [31,20], 'player_pose_verified': True,
        'player_pose_uncertainty_units': 1, 'apparent_distance_m': 0,
        'icon': {'pixel_offset': [0,0], 'edge_clamped': False, 'confidence': 0},
        'scale_assumption': {'radius_m':60,'effective_radius_px':84.8,'north_up':True}}
    outside = {**copy.deepcopy(base), 'id':'g13-outside', 'classification':'unknown',
               'estimated_world':[999,999], 'icon':{'pixel_offset':[70,0]},
               'first_seen':stamp-5, 'last_seen':stamp-1}
    puzzle = {**copy.deepcopy(base), 'id':'g13-puzzle', 'classification':'special_kibo_candidate'}
    reclassified = {**copy.deepcopy(base), 'id':'g13-reclassified',
                    'estimated_world':[140,-140], 'player_pose':[140,-140]}
    document['sightings'] = [base, peer, outside, puzzle, reclassified]
    write_json(root, folder+'/special_icons/sightings.json', document)
    write_json(root, folder+'/special_icons/classifications.json', {'schema':1,'records':{
        'g13-peer':{'classification':'unknown','reason':'仅留复核说明，不覆盖原记录','score':0},
        'g13-puzzle':{'classification':'puzzle','reason':'合成谜题排除依据 <b>仅文本</b>','threshold':0.8,'constructor':'合成未知字段'},
        'g13-reclassified':{'classification':'egg','reason':'合成重分类依据'}}})
    eggs=json.loads((root/(folder+'/eggs.json')).read_text(encoding='utf-8'))
    eggs['eggs'][0]['classification']='egg'
    eggs['eggs'].append({**copy.deepcopy(base),'id':'g13-egg-background'})
    write_json(root, folder+'/eggs.json', eggs)
    write_json(root, folder+'/egg_classifications.json', {'schema':1,'records':{
        '1':{'classification':'background','reason':'合成蛋背景排除依据'}}})
    write_json(root, 'checkpoints/short_full_patrol/g13-orphan/special_icons/sightings.json',
               {'map_id':'island','units_per_meter':1,'sightings':[{**outside,'id':'g13-no-report'}]})

    run='g13-forest-review'
    review_folder='checkpoints/short_full_patrol/'+run
    write_json(root, review_folder+'/summary.json', {'map_id':'forest','status':'合成人工复核报告'})
    manual={**copy.deepcopy(base),'id':'g13-manual','estimated_world':[80,45],'player_pose':[80,45]}
    rejected={**copy.deepcopy(base),'id':'g13-rejected','estimated_world':[110,65],'player_pose':[110,65]}
    write_json(root, review_folder+'/special_icons/sightings.json',
               {'map_id':'forest','units_per_meter':1,'sightings':[manual,rejected]})
    fingerprint=hashlib.sha256(json.dumps(manual,sort_keys=True,ensure_ascii=False,
                              separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
    write_json(root, 'special_kibo_outputs/viewer_coordinate_corrections/'+run+'.json', {
        'schema':1,'run_id':run,'map_id':'forest','kinds':{'sightings':{
            'default_action':'unlocated','reason':'合成逐条人工复核，未确认保持未定位','anchors':{
                run+':0:g13-manual':{'basis':'user_confirmed','record_sha256':fingerprint,
                    'record_id':'g13-manual','record_index':0,'position':[90,45],'source':'合成确认记录'},
                run+':1:g13-rejected':{'basis':'user_confirmed','record_sha256':'0'*64,
                    'record_id':'g13-rejected','record_index':1,'position':[999,999]}}}}})


def seed_name_fixture(root: Path):
    """G16只加合成5000点到验收乙地图；甲地图像素/历史契约保持原样。"""
    catalog=json.loads((root/'assets/map/patrol_species.json').read_text(encoding='utf-8'))
    names=['密集名称 Alpha','很长的刷新点名称用于检验省略和避让而不是遮住相邻点位'*3,'短名',
           '<img src=x onerror="alert(1)">仅文本','重复名称']
    for index,name in enumerate(names):catalog['types'][str(701+index)]={'markTypeName':name,'type':'合成名称压力点'}
    write_json(root,'assets/map/patrol_species.json',catalog)
    write_json(root,'assets/map/patrol_points_forest.json',{'units_per_meter':1,'points':[
        {'id':f'name-{index}','markType':701+index%len(names),'x':-255+(index%100)*5.1,'y':-125+(index//100)*5.1}
        for index in range(5000)]})


def create_ui_app(root: Path, *, token: str, readonly: bool, static_dir: Path):
    from skibo.server.mock_runtime import MockRuntime
    from skibo.server.app import create_app
    from src.core.config import Config
    from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask

    runtime = MockRuntime(root)
    task = SpecialKiboScanTask(metadata_only=True, data_root=root)
    task.after_init()
    task.config = Config(str(root/'configs/SpecialKiboScanTask.json'), task.default_config, auto_save=not readonly)
    app = create_app(runtime, root, token=token, readonly=readonly, static_dir=static_dir)
    api = app.state.api
    api._meta_task = task
    api._meta_ready.set()
    api.warmup_async = lambda: None
    # 仅隔离夹具为Mock放行演示门控，不改生产实现，安全中间件原样保留。
    api.gates = lambda: {'ok':True,'readonly':readonly,'rows':[{'name':'隔离UI验收','ok':True,'text':'仅MockRuntime/临时目录'}]}
    runtime.boot_async()
    return app, runtime
