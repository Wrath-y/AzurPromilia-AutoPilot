"""建立新的私有实测目录，只复制明确白名单；从不覆盖用户源目录。"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from skibo.live_setup import MODEL_FILES, default_model_dir, inspect_setup

CONFIGS=('SpecialKiboScanTask.json','Game Hotkey Config.json','Ensure Main Once Action Sleep.json')
ROUTES=('patrol_routes.json','patrol_routes_baseline.json')


def prepare(source,output,*,model_dir=None,resources=ROOT):
    source,output=Path(source).resolve(strict=True),Path(output).resolve()
    if output.exists():raise ValueError('目标已存在，拒绝覆盖测试或用户数据')
    if source==output or source.is_relative_to(output):raise ValueError('测试目录不能包含源目录')
    files=[]
    def add_tree(relative):
        base=source/relative
        if base.is_symlink() or getattr(base,'is_junction',lambda:False)():raise ValueError('拒绝复制链接目录')
        if not base.is_dir():return
        for parent,dirs,names in __import__('os').walk(base,followlinks=False):
            for name in dirs:
                path=Path(parent)/name
                if path.is_symlink() or getattr(path,'is_junction',lambda:False)():raise ValueError('拒绝复制链接目录')
            for name in names:
                path=Path(parent)/name
                files.append((path,path.relative_to(source)))
    for relative in ('assets/map','assets/images','assets/lang','assets/ocr_fix'):add_tree(relative)
    for relative in ('assets/coco_annotations.json',*(f'configs/{name}' for name in CONFIGS),
                     *(f'special_kibo_outputs/{name}' for name in ROUTES)):
        path=source/relative
        if path.is_file():files.append((path,Path(relative)))
    models=Path(model_dir).resolve() if model_dir else default_model_dir()
    if models:
        for relative in MODEL_FILES:
            path=models/relative
            if path.is_file():files.append((path,Path('local-ocr')/relative))
    for path,_ in files:
        if path.is_symlink() or not path.resolve().is_relative_to(source if path.is_relative_to(source) else models):
            raise ValueError('源文件越界或为链接：'+str(path))
    output.mkdir(parents=True)
    copied=[]
    for path,relative in files:
        target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
        with path.open('rb') as reader,target.open('xb') as writer:shutil.copyfileobj(reader,writer)
        copied.append({'path':relative.as_posix(),'bytes':target.stat().st_size,
                       'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
    runtime=Path(resources).resolve()
    python=runtime/'.venv/Scripts/python.exe'
    entry=runtime/'app_desktop.py'
    ps=lambda value:"'"+str(value).replace("'","''")+"'"
    prefix=f"& {ps(python)} -B {ps(entry)} --data-root {ps(output)} --ocr-model-dir {ps(output/'local-ocr')}"
    # 生成供用户手动执行的启动器，本工具绝不执行--real或自动提升权限。
    script="$ErrorActionPreference = 'Stop'\n"+prefix+" --preflight\nif ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
    script+="if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw '请自行在管理员PowerShell中运行；不会自动提权。' }\n"
    script+="if ((Read-Host '输入 REAL 确认使用真实引擎；仍需在界面手动启动任务') -cne 'REAL') { exit 1 }\n"
    script+=prefix+" --real\nexit $LASTEXITCODE\n"
    (output/'启动真实测试.ps1').write_text(script,encoding='utf-8-sig')
    (output/'启动演示.ps1').write_text("$ErrorActionPreference = 'Stop'\n"+prefix+"\n",encoding='utf-8-sig')
    # 新测试目录内生成，不读取或重写用户已有瓦片cache；最高层直接来自原图无损PNG。
    from src.map.map_data import MapRegistry
    from src.map.map_tiles import TileIndex, build_tiles
    from PIL import Image
    import math
    tiles=[]
    registry=MapRegistry(output/'assets/map')
    for name in registry.names():
        world=registry.get(name)
        image=world.base_image_path
        if image is None:continue
        with Image.open(image) as raw:width,height=raw.size
        tile=512
        maximum=max(0,math.ceil(math.log2(max(width,height)/tile)))
        mid=world.source_path.stem
        index=TileIndex(output,mid,world.world_size,max_z=maximum,tile=tile)
        meta=build_tiles(image,index,fmt='png',lossless=True)
        tiles.append({'map_id':mid,'source_px':meta['source_px'],'max_z':maximum,'tiles':meta['tiles'],'format':'png'})
    report=inspect_setup(output,runtime,model_dir=output/'local-ocr')
    manifest={'schema':1,'scope':'用户私有实测副本，不是可分发素材包','source':str(source),'files':copied,
              'omitted':['checkpoints','logs','cache','历史发现/每日记录/TP缓存','devices.json','旧UI偏好'],
              'preflight':report,'tiles':tiles,'no_game_io':True,'commercial_status':'unapproved'}
    (output/'准备清单.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ocr-model-dir',type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to((ROOT/'out').resolve()):raise SystemExit('准备目录必须是项目out下的新目录')
    result=prepare(args.source_root,output,model_dir=args.ocr_model_dir)
    print(json.dumps({'prepared':True,'output':str(output),'files':len(result['files']),
                      'preflight_ok':result['preflight']['offline_prerequisites_ok'],'no_game_io':True},ensure_ascii=False))


if __name__=='__main__':main()
