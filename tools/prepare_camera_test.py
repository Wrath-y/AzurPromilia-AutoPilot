"""新建隔离镜头短实测目录；只读来源，不启动引擎/截图/输入，不覆盖已有目录。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.map.geometry import Point
from src.map.map_data import load_map
from src.map.patrol_routes import validate_route


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def create_profile(source,output,*,workspace=ROOT,source_route='207'):
    source,output,workspace=Path(source).resolve(),Path(output).resolve(),Path(workspace).resolve()
    allowed=(workspace/'out').resolve()
    if output==allowed or not output.is_relative_to(allowed) or output.exists():
        raise ValueError('测试目录须为 out 下尚不存在的新子目录，拒绝覆盖/删除')
    if output==source or output.is_relative_to(source):
        raise ValueError('测试输出不能写进来源用户目录')
    route_path=source/'special_kibo_outputs/patrol_routes.json'
    config_path=source/'configs/SpecialKiboScanTask.json'
    original_route=route_path.read_bytes();original_config=config_path.read_bytes()
    if source_route not in ('201','207'):
        raise ValueError('短实测源路线只接受已确认的201/207，不猜测其他TP')
    route=read_json(route_path)['maps']['felis']['routes'][source_route]
    a,b=route['waypoints'][:2]
    ux,uy=b['x']-a['x'],b['y']-a['y']
    length=math.hypot(ux,uy)
    if length<=0:raise ValueError('来源 207 首段没有有效方向')
    ux,uy=ux/length,uy/length
    config=read_json(config_path)
    units=float(config.get('米↔单位换算',3.275))
    if not math.isfinite(units) or not .01<=units<=100:raise ValueError('来源单位换算非法')
    first=Point(a['x']+ux*50.*units,a['y']+uy*50.*units)
    corner=Point(a['x']+ux*40.*units,a['y']+uy*40.*units)
    end=Point(corner.x-uy*20.*units,corner.y+ux*20.*units)
    def waypoint(identity,x,y,name):
        return dict(id=identity,x=round(x,3),y=round(y,3),name=name,must_reach=False,
                    altitude_seconds=0.,ground_arrival=False)
    tp_label='简易星脉' if source_route=='201' else '星脉节点'
    start=waypoint('g37-tp',a['x'],a['y'],f'TP 起点 · 沿用 {source_route} 的{tp_label}')
    straight=dict(id='g37-straight',name='G37-01 起飞对齐与直线 · 50m（先测这一条）',
                  waypoints=[start,waypoint('g37-end',first.x,first.y,'直线终点 · 大地图确认')])
    turn=dict(id='g37-turn',name='G37-02 单次转弯 · 40m + 20m（直线通过后再测）',
              waypoints=[start,waypoint('g37-corner',corner.x,corner.y,'转弯航点'),
                         waypoint('g37-turn-end',end.x,end.y,'转弯终点 · 大地图确认')])
    world=load_map(source/'assets/map/felis.json')
    validate_route(straight,world);validate_route(turn,world)
    for relative in ('assets','local-ocr'):
        directory=source/relative
        if not directory.is_dir():raise ValueError(f'来源资源目录缺失：{relative}')
        if any(p.is_symlink() for p in directory.rglob('*')):
            raise ValueError('资源目录含符号链接，停止而不复制目录外数据')
    # 先完成所有形状/路径检查，再新建只属于本次短测试的目录。
    output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(source/'assets',output/'assets')
    shutil.copytree(source/'local-ocr',output/'local-ocr')
    (output/'configs').mkdir()
    (output/'special_kibo_outputs').mkdir()
    config.update({'地图':'弗利斯城邦','运行模式':'全地图巡航','扫描方式':'航点位巡航',
        '巡航控制方式':'转镜头 + W（实验）','校准策略':'大地图+小地图',
        '小地图可信分数':.35,'小地图警戒分数':.25,'小地图图标遮挡掩膜':False,
        '镜头转向死区(度)':6.,'镜头单次转向上限(像素)':360,
        '巡航测试按键时长(秒)':.35,'巡航航线':['g37-straight'],
        '_全图巡航时长上限(秒)':90,'冲刺加速':False,'TP落地朝向覆盖':{}})
    (output/'configs/SpecialKiboScanTask.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ('Game Hotkey Config.json','Ensure Main Once Action Sleep.json'):
        path=source/'configs'/name
        if path.is_file():shutil.copyfile(path,output/'configs'/name)
    # 不复制旧日志、检查点、每日进度或 TP 位置缓存，落地重新观察，不能继承坏锚点。
    document={'schema_version':1,'maps':{'felis':{'active_route_id':'g37-straight',
                    'routes':{'g37-straight':straight,'g37-turn':turn}}}}
    if source_route=='201':
        straight['name']='G40-01 黄土地形直线 · 50m（先测这一条）'
        turn['name']='G40-02 黄土地形单次转弯 · 40m + 20m（直线通过后）'
    (output/'special_kibo_outputs/patrol_routes.json').write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding='utf-8')
    baseline=source/'special_kibo_outputs/patrol_routes_baseline.json'
    if baseline.is_file():shutil.copyfile(baseline,output/'special_kibo_outputs'/baseline.name)
    speed=source/'flight_speed_reference.json'
    if speed.is_file():shutil.copyfile(speed,output/speed.name)
    def psquote(value):return "'"+str(value).replace("'","''")+"'"
    script="""# 默认演示；只有用户明确 -Real 并手动确认后才连接真实引擎。
param([switch]$Real)
$ErrorActionPreference = 'Stop'
"""
    script+=f'$python = {psquote(workspace/".venv/Scripts/python.exe")}\n'
    script+=f'$app = {psquote(workspace/"app_desktop.py")}\n'
    script+=f'$data = {psquote(output)}\n'
    script+=f'$models = {psquote(output/"local-ocr")}\n'
    script+="""& $python -B $app --data-root $data --ocr-model-dir $models --preflight
if ($LASTEXITCODE -ne 0) { throw '只读前置检查失败，未启动真实引擎。' }
if ($Real) {
    if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw '请用户自行打开管理员 PowerShell；不会自动提权。' }
    if ((Read-Host '仅测勾选的 G37-01 50m 短线；输入 REAL 确认，界面仍需手动开始任务') -cne 'REAL') { exit 1 }
    & $python -B $app --data-root $data --ocr-model-dir $models --real
} else {
    & $python -B $app --data-root $data --ocr-model-dir $models
}
exit $LASTEXITCODE
"""
    # PowerShell 5.1 需要 UTF-8 BOM 正确显示中文确认，不影响 Python JSON。
    if source_route=='201':
        script=script.replace('G37-01','G40-01')
    (output/'启动镜头短测试.ps1').write_text(script,encoding='utf-8-sig')
    manifest=dict(scope='新建隔离短实测目录；未运行游戏输入',source=str(source),output=str(output),
        selected_route='g37-straight',source_route=source_route,routes=[straight,turn],
        copied_existing_logs=False,copied_existing_progress=False,copied_TP_cache=False,
        source_route_sha256=hashlib.sha256(original_route).hexdigest(),
        source_config_sha256=hashlib.sha256(original_config).hexdigest(),
        safety=dict(max_task_seconds=90,blind_held_seconds=8,blind_distance_m=60,sprint=False),
        caveat='50m/40m+20m按来源换算系数生成，地图几何校验不证明真实地形可飞；只用于用户可观察短测试')
    (output/'准备说明.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    if route_path.read_bytes()!=original_route or config_path.read_bytes()!=original_config:
        raise RuntimeError('来源数据在准备期间发生变动，请人工核对；本工具从未写入来源')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-route',choices=['201','207'],default='207')
    args=parser.parse_args()
    print(json.dumps(create_profile(args.source_data_root,args.output,source_route=args.source_route),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
