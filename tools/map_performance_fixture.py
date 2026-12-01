"""G14高密度合成夹具；调用者必须提供新临时目录，不读取用户数据。"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import math
from pathlib import Path
import time

from PIL import Image, ImageDraw
from tools.frontend_ui_fixture import seed_ui_fixture, write_json, create_ui_app

WORKLOAD = {'spawns':5000, 'landmarks':80, 'discoveries':200, 'routes':12,
            'waypoints_per_route':60, 'trajectory':4000}


def seed_performance_fixture(root: Path):
    seed_ui_fixture(root)
    write_json(root,'checkpoints/short_full_patrol/g11-island-0/special_icons/sightings.json',{'map_id':'island','sightings':[]})
    write_json(root,'checkpoints/short_full_patrol/g11-island-0/eggs.json',{'map_id':'island','eggs':[]})
    boundary=[[-1980,-950],[1980,-950],[1980,950],[-1980,950]]
    write_json(root,'assets/map/island.json',{'name':'验收甲地图','world_size':[4096,2048],
        'base_image':'island.png','boundary':boundary,
        'holes':[[[-180,-100],[180,-100],[180,100],[-180,100]]],
        'teleports':[{'name':f'合成TP{i}','x':-1700+(i%10)*340,'y':-750+(i//10)*500} for i in range(40)],
        'bosses':[{'name':f'合成Boss{i}','x':-1600+(i%10)*340,'y':-680+(i//10)*420} for i in range(40)]})
    points=[{'id':f'point-{i}','markType':101,'x':-1950+(i%100)*39,'y':-920+(i//100)*37} for i in range(5000)]
    write_json(root,'assets/map/patrol_points_island.json',{'units_per_meter':1,'points':points})
    image=Image.new('RGB',(2048,1024),(21,45,54));draw=ImageDraw.Draw(image)
    for x in range(0,2048,64):draw.line((x,0,x,1024),fill=(30,60,65))
    for y in range(0,1024,64):draw.line((0,y,2048,y),fill=(30,60,65))
    image.save(root/'assets/map/island.png')
    routes=[]
    for index in range(12):
        waypoints=[{'id':f'p-{index}-{i}','x':-1700+(i%20)*170,
            'y':(-800+(index%6)*280 if index%6!=3 else 140)+(i//20)*18,'name':f'合成航点{i}',
            'ground_arrival':i%9==0,'must_reach':i%17==0} for i in range(60)]
        routes.append({'id':str(201+index),'name':f'性能航线{201+index}','waypoints':waypoints})
    write_json(root,'special_kibo_outputs/patrol_routes.json',{'schema_version':1,'maps':{
        'island':{'active_route_id':'201','routes':{row['id']:row for row in routes}}}})
    trajectory=[{'x':-1850+(i%200)*18.5,'y':-850+(i//200)*85,
        'kind':'verified' if i%25==0 else 'estimated','segment_id':i//200} for i in range(4000)]
    # 选择时间固定的合成运行；不从实际历史报告复制轨迹或发现。
    stamp=datetime(2026,10,25,12,tzinfo=timezone(timedelta(hours=8))).timestamp()
    folder='checkpoints/short_full_patrol/g14-dense'
    write_json(root,folder+'/summary.json',{'map_id':'island','status':'高密度合成报告',
        'planned_routes':routes,'trajectory':trajectory,'units_per_meter':1,
        'daily_progress':{'radius_units':45}})
    def record(i,egg=False):
        x=-1780+(i%20)*175;y=-780+(i//20)*310+(90 if egg else 0)
        return {'id':f'g14-{"egg" if egg else "special"}-{i}', 'classification':'egg' if egg else 'special',
            'first_seen':stamp-i,'last_seen':stamp-i,'estimated_world':[x,y],'world_estimate':[x,y],
            'player_pose':[x,y],'observations':i%4+1,'uncertainty_units':1,
            'icon':{'pixel_offset':[0,0]},'scale_assumption':{'radius_m':60,'effective_radius_px':84.8,'north_up':True}}
    write_json(root,folder+'/special_icons/sightings.json',{'map_id':'island','units_per_meter':1,'sightings':[record(i) for i in range(100)]})
    write_json(root,folder+'/eggs.json',{'map_id':'island','units_per_meter':1,'eggs':[record(i,True) for i in range(100)]})
    write_json(root,'configs/SpecialKiboScanTask.json',{'地图':'验收甲地图','米↔单位换算':1,
        '运行模式':'全地图巡航','扫描方式':'航点位巡航','巡航航线':[]})
    return dict(WORKLOAD)


def create_performance_app(root, *, token, static_dir):
    app,runtime=create_ui_app(root,token=token,readonly=True,static_dir=static_dir)
    api=app.state.api
    original=api.viewer_state
    started=time.monotonic()
    calls={'viewer':0}
    def viewer(mid,run_id=None):
        result=original(mid,run_id)
        if result.get('ok') and mid=='island' and run_id is None:
            calls['viewer']+=1
            # 动态目标走正常HTTP刷新；规模不增长，能定位无意义整图重建。
            angle=(time.monotonic()-started)*0.2
            result['state']['current_target']={'x':1200*math.sin(angle),'y':600*math.cos(angle)}
        return result
    api.viewer_state=viewer
    return app,runtime,calls
