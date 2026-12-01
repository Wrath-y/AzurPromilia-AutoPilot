"""G11生产UI流程验收：离线缓存Playwright CLI + Edge，仅合成临时目录与MockRuntime。"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.desktop_fixture import snapshot_tree
from tools.frontend_ui_fixture import seed_name_fixture, seed_discovery_evidence, seed_ui_fixture, create_ui_app, BEFORE_REFRESH, AFTER_REFRESH


def cli_command():
    executable = shutil.which('npx.cmd' if os.name=='nt' else 'npx')
    if not executable:
        raise RuntimeError('请先安装Node/npm与已授权的Playwright CLI；本命令不会下载依赖')
    return [executable,'--offline','--no-install','--package','@playwright/cli@0.1.22','playwright-cli']


def cli_run(command, arguments, output, *, timeout=240):
    process = subprocess.run(command+arguments, cwd=ROOT, capture_output=True, text=True,
                             encoding='utf-8',errors='replace',timeout=timeout)
    output.write_text(process.stdout+'\n'+process.stderr,encoding='utf-8')
    if process.returncode != 0:
        raise RuntimeError(f'Playwright CLI失败，见{output}')
    return process.stdout


def parse_result(stdout):
    match=re.search(r'### Result\s*\n',stdout)
    if not match:
        raise ValueError('浏览器未返回可验证的结果')
    text=stdout[match.end():].lstrip()
    if text.startswith('```'):
        text=text.split('\n',1)[1]
    return json.JSONDecoder().raw_decode(text)[0]


def validate_browser_result(result, readonly):
    if not isinstance(result,dict) or type(result.get('ok')) is not bool or not isinstance(result.get('checks'),list):
        raise ValueError('浏览器结果结构无效')
    if result['ok']:
        required={'100点滚动首中末不移动底栏或航线选择','100点选择后属性就地展开且底部操作对象一致','100点修改升降不丢焦点或跳列表','100点删除后选相邻航点而非首点','100点地图键盘选点联动列表最小滚动','长航线工作台编辑从未自动写入航线库','环境身份明确源码与模拟/只读模式不伪称EXE版本','本机路径默认折叠且不进入初始页面文本','环境详情GET也保持令牌和Host保护','脱敏摘要不含本机路径令牌日志或配置内容','只有明确确认才复制路径且仍不含令牌','重新核对失败不能把缓存信息复制为最新结果','任务元数据未就绪时关于诊断仍独立可达','任务运行中环境诊断不受配置写锁禁用','问题定位返回原航点并保留未完成文本与焦点','取消未完成文本后仍能重做关闭前的数值事务','逐键负号不会被改写为零','Ctrl+Shift+Z真正重做而不是继续撤销','一次名称输入合并为一个撤销事务','异常航段实际Canvas像素为红色而非只存在诊断节点','过期目录诊断被拒绝且不会残留通过状态','自然输入撤销与诊断都没有自动写入航线库','令牌与Host保护保持','使用不含退役升降配置的真实81字段元数据','44项设置外配置仍保留在API schema中','普通与实验设置分组无重复遗漏','23项普通设置均可访问','航线失败配置使用后端的下拉值和选项标签，不再发出旧布尔字段','界面演示不允许失败后继续','实验入口默认隐藏','14项实验与兼容设置解锁后可访问','实验入口可重新关闭','巡航页没有掩膜开关','普通定位设置直接提供一个默认关闭的掩膜开关',
                     '11项AA模块不再包含全局升降','实验设置不再提供全局升降开关',
                     '升降秒数自动跨阈值，手动选择可撤销重做或恢复自动','未选航点显示升降和停不停两个标签，零秒不显示',
                     '没有探索偏好也能直接启动演示，不弹探索度对话框','六页切换保持同图地图实例','延迟下配置写入最大并发为1',
            'HTTP200业务失败未修改后端且UI回滚','取消切图不改任务地图','运行中API同样拒绝配置写入',
            '运行中指定历史不进入实时轮询','重连刷新不覆盖草稿','04:00后地图高亮同步过期',
            '没有未预期页面/控制台错误','参考Canvas不参与点击命中','同心符号可用键盘打开目录详情','网格与目录符号不抢航线编辑点击','最小窗口图例浮层不越界','最新观测与所用坐标门控分别展示','未定位成员禁止借用原始或组代表坐标','人工确认坐标不伪称自动门控通过','指纹失配锚点不恢复自动或人工坐标','查看复制与跳转没有改变发现证据或统计','从空白页开始监听首个应用文档','目录未确认前六类地图读取均未发送','空目录不读取任何地图子资源','目录失败不继续读取地图子资源','目录重试成功后恢复有效地图读取','全部首屏场景均无失效地图请求','目录失败时运行控制仍可达','目录失败可暂停继续停止但不能重新启动','高密度名称验收确有5000个目录点','平移复用保留的名称节点且不重建地图','长名称省略但搜索详情保留完整名称','稀疏地图有空间时显示全部名称','名称取舍没有改变目录全集或坐标','旧后端未声明运行模式时禁止误启动','演示模式有持续可见的非游戏说明','演示计时更新不重挂状态面板或地图','演示遥测不展示虚构地名命中或性能','Mock接口只返回演示说明不编造游戏业务结果','导航状态灯明确演示而非真实巡航','地图悬浮提示适配主题：深色/新芽绿','弹窗Esc只取消确认不穿透停止任务','无偏好时默认新芽绿','列表圈号加号与移动切换紧凑且无重复段号','主题弹窗期间快捷键不切页或改后台草稿','主题弹窗实际颜色与取消焦点：深色/新芽绿','真实聚焦动画中覆盖位图与航点逐帧同步且有实际像素','减少动画聚焦后覆盖直接对齐且保持原始分辨率','发现页修改不污染巡航页独立图层','页面独立图层缓存重载后恢复','两点间直接加号插入新航点','整条陆行可将飞行航线转换为陆行','独立外观导航同样保护未保存草稿','提示实际浮在整页面板前且不被裁切：engine','提示实际浮在整页面板前且不被裁切：logs', '只读保存不增加航线' if readonly else '显式保存只新增一条航线'}
        if not required.issubset(result['checks']):
            raise ValueError('浏览器未完成全部必验流程')
    return result


def disk_changes(before, after, readonly, route_id):
    changed=sorted(name for name in set(before)|set(after)
                   if name not in before or name not in after or before[name]!=after[name])
    allowed={'configs/SpecialKiboScanTask.json','special_kibo_outputs/patrol_routes.json'}
    if isinstance(route_id,str) and re.fullmatch(r'custom-[0-9a-f-]{36}',route_id):
        allowed.update({'special_kibo_outputs/route_corridors/', 'special_kibo_outputs/route_corridors/island/',
            f'special_kibo_outputs/route_corridors/island/{route_id}.json',
            f'special_kibo_outputs/route_corridors/island/{route_id}.png'})
    required={'configs/SpecialKiboScanTask.json','special_kibo_outputs/patrol_routes.json'}
    def new_display_path(name):
        # 只接受本次新建专用namespace；已有文件/目录任何修改或删除都不放行。
        if name in before or name not in after or '\\' in name:
            return False
        if name in ('resource_setup/', 'resource_setup/display_generations/'):
            return after[name] is None
        prefix = r'resource_setup/display_generations/[a-f0-9]{24}/'
        if re.fullmatch(prefix, name):
            return after[name] is None
        if re.fullmatch(prefix+r'active\.json', name):
            return after[name] is not None
        generation = prefix+r'[a-f0-9]{32}/'
        if re.fullmatch(generation, name) or re.fullmatch(generation+r'[0-4]/', name):
            return after[name] is None
        if re.fullmatch(generation+r'meta\.json', name):
            return after[name] is not None
        match = re.fullmatch(generation+r'([0-4])/(0|[1-9][0-9]?)_(0|[1-9][0-9]?)\.(jpg|webp)', name)
        return bool(match and after[name] is not None and
                    0 <= int(match[2]) < 2**int(match[1]) and
                    0 <= int(match[3]) < 2**int(match[1]))
    valid=not changed if readonly else required.issubset(changed) and all(
        name in allowed or new_display_path(name) for name in changed)
    return changed,valid


def saved_route_on_disk(root, route_id):
    if not isinstance(route_id,str) or not re.fullmatch(r'custom-[0-9a-f-]{36}',route_id):return False
    try:
        store=json.loads((root/'special_kibo_outputs/patrol_routes.json').read_text(encoding='utf-8'))
        route=store['maps']['island']['routes'][route_id]
        return route.get('id')==route_id and len(route.get('waypoints',[]))>=2
    except (OSError,ValueError,KeyError,TypeError):return False


def browser_source():
    shared=(ROOT/'frontend/scripts/map-display-helpers.mjs').read_text(encoding='utf-8').replace('export ', '')
    helpers=[shared]
    for name in ('map-aids-flows.mjs','discovery-evidence-flows.mjs','map-startup-flows.mjs','name-label-flows.mjs','workspace-polish-flows.mjs','route-workbench-flows.mjs','route-editing-flows.mjs','environment-flows.mjs'):
        helper=(ROOT/'frontend/scripts'/name).read_text(encoding='utf-8').replace('export default ','',1)
        helpers.append('\n'.join(line for line in helper.splitlines() if not line.startswith('import ')))
    source=(ROOT/'frontend/scripts/ui-flows.mjs').read_text(encoding='utf-8').replace('export default ','',1)
    source='\n'.join(line for line in source.splitlines() if not line.startswith('import '))
    return '\n'.join([*helpers,source])


def verify_guide_images(evidence, media):
    from PIL import Image
    if not isinstance(evidence,dict):return {'ok':False,'reason':'缺少真实坐标参考截图证据'}
    paths=[]
    for key in ('offImage','onImage'):
        path=Path(evidence.get(key,'')).resolve()
        if not path.is_relative_to(media.resolve()) or not path.is_file():return {'ok':False,'reason':'截图路径缺失或越界'}
        paths.append(path)
    with Image.open(paths[0]) as raw_off,Image.open(paths[1]) as raw_on:
        off=raw_off.convert('RGB');on=raw_on.convert('RGB')
    viewport=evidence.get('viewport',[])
    if len(viewport)!=2 or off.size!=on.size or min(viewport)<=0:return {'ok':False,'reason':'截图/视口尺寸无效'}
    sx,sy=off.width/viewport[0],off.height/viewport[1]
    def pixel(image,point,dx=0):
        x=max(0,min(image.width-1,round((point[0]+dx)*sx)))
        y=max(0,min(image.height-1,round(point[1]*sy)))
        return image.getpixel((x,y))
    samples=evidence.get('samples',[])
    if not 3<=len(samples)<=40:return {'ok':False,'reason':'网格可见样本不足'}
    changed=0
    for point in samples:
        if len(point)!=2 or not(0<=point[0]<viewport[0] and 0<=point[1]<viewport[1]):return {'ok':False,'reason':'像素样本越界'}
        if max(abs(a-b) for a,b in zip(pixel(off,point),pixel(on,point)))>=5:changed+=1
    coverage_paths=[Path(evidence.get(key,'')).resolve() for key in ('coverageOffImage','coverageOnImage')]
    if any(not path.is_relative_to(media.resolve()) or not path.is_file() for path in coverage_paths):
        return {'ok':False,'reason':'缺少覆盖同点开关截图；旧不同位置亮度不能替代'}
    with Image.open(coverage_paths[0]) as raw_before,Image.open(coverage_paths[1]) as raw_after:
        coverage_off=raw_before.convert('RGB');coverage_on=raw_after.convert('RGB')
    if coverage_off.size!=off.size or coverage_on.size!=off.size:
        return {'ok':False,'reason':'覆盖对照截图尺寸不一致'}
    if evidence.get('coverageColor') != [46,230,255] or evidence.get('coverageAlpha') != .25:
        return {'ok':False,'reason':'覆盖绘制合同颜色或透明度不符'}
    inside=[];outside=[]
    for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
        a=[evidence['covered'][0]+dx,evidence['covered'][1]+dy]
        b=[evidence['bare'][0]+dx,evidence['bare'][1]+dy]
        before_pixel=pixel(coverage_off,a);after_pixel=pixel(coverage_on,a)
        delta=max(abs(x-y) for x,y in zip(before_pixel,after_pixel))
        error=max(abs(actual-(.75*background+.25*shade)) for actual,background,shade in
                  zip(after_pixel,before_pixel,(46,230,255)))
        inside.append({'delta':delta,'alpha_error':error,'off':before_pixel,'on':after_pixel})
        outside.append(max(abs(x-y) for x,y in zip(pixel(coverage_off,b),pixel(coverage_on,b))))
    coverage_visible=all(item['delta']>=15 and item['alpha_error']<=8 for item in inside) and max(outside)<=3
    landmarks=[]
    for item in evidence.get('landmarks',[]):
        center=pixel(off,item['center']);white=pixel(off,item['center'],5);rim=pixel(off,item['center'],7)
        valid=max(abs(a-b) for a,b in zip(center,item['core']))<=25 and min(white)>=220 and max(abs(a-b) for a,b in zip(rim,item['rim']))<=25
        landmarks.append({'name':item['name'],'ok':valid,'core':center,'white':white,'rim':rim})
    return {'ok':changed>=3 and coverage_visible and len(landmarks)==2 and all(item['ok'] for item in landmarks),
            'visible_grid_samples':changed,'sample_count':len(samples),'coverage_visible':coverage_visible,
            'landmarks':landmarks,'screenshot_scale':sx,'canvas_scale':evidence.get('canvasRatio'),
            'coverage_inside_samples':inside,'coverage_outside_deltas':outside}


def verify_name_image(evidence, media):
    from PIL import Image
    if not isinstance(evidence,dict):return {'ok':False,'reason':'缺少名称/未标名点位截图'}
    path=Path(evidence.get('image','')).resolve()
    if not path.is_relative_to(media.resolve()) or not path.is_file():return {'ok':False,'reason':'名称截图路径越界或缺失'}
    with Image.open(path) as raw:image=raw.convert('RGB')
    viewport=evidence.get('viewport',[])
    if len(viewport)!=2 or any(type(value) is not int or value<=0 for value in viewport):return {'ok':False,'reason':'名称截图视口无效'}
    points=evidence.get('points',[])
    if not isinstance(points,list) or len(points)<3:
        return {'ok':False,'reason':'至少需要三个未标名目录点的独立截图样本'}
    sx,sy=image.width/viewport[0],image.height/viewport[1]
    if abs(sx-sy)>.01:return {'ok':False,'reason':'名称截图比例不一致'}
    pixels=[]
    for point in points:
        if not isinstance(point,dict) or any(type(point.get(key)) not in (int,float) or not math.isfinite(point[key]) for key in ('x','y')):
            return {'ok':False,'reason':'名称点位样本无效'}
        x,y=round(point['x']*sx),round(point['y']*sy)
        if not (0<=x<image.width and 0<=y<image.height):return {'ok':False,'reason':'名称点位采样越界'}
        # Leaflet投影按CSS像素取整；只在点心附近2个CSS像素内核对实际截图，不接受Canvas自报数量。
        radius=max(1,round(2*sx))
        colors=[image.getpixel((px,py)) for px in range(max(0,x-radius),min(image.width,x+radius+1))
                for py in range(max(0,y-radius),min(image.height,y+radius+1))]
        valid=any(color[0]<60 and color[1]>150 and color[2]>150 for color in colors)
        pixels.append({'id':point.get('id'),'color':image.getpixel((x,y)),'ok':valid})
    distinct=len({point.get('id') for point in points if isinstance(point.get('id'),str)})>=3
    return {'ok':distinct and all(point['ok'] for point in pixels),'points':pixels,'screenshot_scale':sx}



def run_case(command, output, media, readonly, headed, guide_smoke=False):
    import uvicorn
    from skibo.server.event_loop import LOOP_FACTORY
    label='readonly' if readonly else 'writable'
    case_dir=output/label;case_dir.mkdir()
    session='kibo-g11-'+label+'-'+uuid.uuid4().hex[:6]
    report={'ok':False,'readonly':readonly}
    with tempfile.TemporaryDirectory(prefix='kibo-g11-'+label+'-') as directory:
        root=Path(directory)
        seed_ui_fixture(root)
        seed_discovery_evidence(root)
        seed_name_fixture(root)
        before=snapshot_tree(root)
        token=secrets.token_urlsafe(24)
        app,runtime=create_ui_app(root,token=token,readonly=readonly,static_dir=ROOT/'frontend/dist')
        with socket.socket() as listener:
            listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
        backend_log=case_dir/'backend.log'
        log_config={'version':1,'disable_existing_loggers':False,
            'formatters':{'case':{'format':'%(asctime)s %(levelname)s %(message)s'}},
            'handlers':{'case':{'class':'logging.FileHandler','filename':str(backend_log),
                                'encoding':'utf-8','formatter':'case'}},
            'loggers':{name:{'handlers':['case'],'level':'ERROR','propagate':False}
                       for name in ('uvicorn','uvicorn.error','asyncio')}}
        server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,log_level='error',
            access_log=False,timeout_graceful_shutdown=12,log_config=log_config,loop=LOOP_FACTORY))
        thread=threading.Thread(target=server.run,name='g11-'+label,daemon=True);thread.start()
        try:
            deadline=time.monotonic()+15
            while not server.started and time.monotonic()<deadline:time.sleep(0.05)
            if not server.started:raise RuntimeError('隔离服务器未启动')
            report['event_loop']=app.state.hub._loop.__class__.__name__
            pixel_ratio=2 if readonly else 1
            config_file=case_dir/'browser.json'
            config_file.write_text(json.dumps({'browser':{'isolated':True,'contextOptions':{'deviceScaleFactor':pixel_ratio}}}),encoding='utf-8')
            args=['-s='+session,'open','about:blank','--browser','msedge','--config='+str(config_file)]
            if headed:args.append('--headed')
            cli_run(command,args,case_dir/'open.log')
            cli_run(command,['-s='+session,'snapshot','--filename='+str(case_dir/'initial.md')],case_dir/'snapshot.log')
            options={'base':f'http://127.0.0.1:{port}','token':token,'readonly':readonly,
                     'before':BEFORE_REFRESH,'after':AFTER_REFRESH,'pixelRatio':pixel_ratio,'media':str(media/label).replace('\\','/'),
                     'guideSmoke':guide_smoke}
            source=browser_source()
            script=case_dir/'flow.js'
            script.write_text('async (page) => {\n'+source+'\nreturn await run(page,'+json.dumps(options)+');\n}',encoding='utf-8')
            raw=cli_run(command,['-s='+session,'run-code','--filename='+str(script)],case_dir/'browser.log')
            browser_result=parse_result(raw)
            if guide_smoke:
                if not browser_result.get('ok'):
                    raise ValueError(browser_result.get('reason','局部专项失败'))
                if browser_result.get('scope') != 'guide-smoke-only' or not browser_result.get('checks'):
                    raise ValueError('局部专项结果结构无效')
                report.update(browser_result)
            else:
                report.update(validate_browser_result(browser_result,readonly))
            if not report.get('ok'):raise RuntimeError(report.get('reason','浏览器流程未通过'))
            report['guide_pixels']=verify_guide_images(report.get('guideEvidence'),media)
            if not report['guide_pixels']['ok']:raise RuntimeError('坐标参考/同心圈截图像素验收失败')
            if not guide_smoke:
                report['name_pixels']=verify_name_image(report.get('nameEvidence'),media)
                if not report['name_pixels']['ok']:raise RuntimeError('未标名业务点的实际截图像素未通过')
        except Exception as exc:
            report.update(ok=False,reason=str(exc))
            try:
                cli_run(command,['-s='+session,'snapshot','--filename='+str(case_dir/'failure.md')],case_dir/'failure.log',timeout=30)
                cli_run(command,['-s='+session,'screenshot','--filename='+str(media/(label+'-failure.png'))],case_dir/'failure-image.log',timeout=30)
            except Exception:pass
        finally:
            try:cli_run(command,['-s='+session,'close'],case_dir/'close.log',timeout=30)
            except Exception:pass
            runtime.shutdown();app.state.hub.publish({'type':'ping'});server.should_exit=True;thread.join(20)
            after=snapshot_tree(root)
            changed,valid=disk_changes(before,after,readonly,report.get('savedRouteId'))
            report['changed_files']=changed
            report['saved_route_on_disk']=saved_route_on_disk(root,report.get('savedRouteId'))
            if guide_smoke and not readonly:
                # 局部流程只改会话/夹具设置，不保存航线；原先已存在的文件删除仍拒绝。
                reduced_before={name:value for name,value in before.items() if name not in ('configs/SpecialKiboScanTask.json','special_kibo_outputs/patrol_routes.json')}
                reduced_after={name:value for name,value in after.items() if name not in ('configs/SpecialKiboScanTask.json','special_kibo_outputs/patrol_routes.json')}
                sentinel=(0,0,'仅满足完整流程必写门；不冒称本专项保存过航线')
                _,valid=disk_changes(reduced_before,{**reduced_after,'configs/SpecialKiboScanTask.json':sentinel,
                    'special_kibo_outputs/patrol_routes.json':sentinel},False,None)
                valid=valid and all(name in after for name in before)
            report['disk_policy_ok']=bool(valid and (guide_smoke or readonly or report['saved_route_on_disk']))
            report['server_stopped']=not thread.is_alive()
            backend_text=backend_log.read_text(encoding='utf-8') if backend_log.exists() else ''
            report['backend_log']=str(backend_log)
            report['connection_reset_observations']=backend_text.count('10054')
            report['graceful_shutdown_ok']='timeout graceful shutdown exceeded' not in backend_text
            report['ok']=bool(report.get('ok') and report['disk_policy_ok'] and report['server_stopped']
                              and report['graceful_shutdown_ok'])
        (case_dir/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--headed',action='store_true')
    parser.add_argument('--guide-smoke',action='store_true',help='仅坐标/覆盖像素专项，不替代完整UI流程')
    args=parser.parse_args()
    name='g11-ui-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:5]
    output=(args.output or ROOT/'out'/name).resolve()
    if output == (ROOT/'out').resolve() or not output.is_relative_to((ROOT/'out').resolve()) or output.exists():
        raise SystemExit('输出必须是out下尚不存在的新目录')
    output.mkdir(parents=True)
    media=ROOT/'output/playwright'/name;media.mkdir(parents=True)
    results=[]
    failure=None
    try:
        command=cli_command()
        cli_run(command,['--version'],output/'cli-version.log',timeout=30)
        results=[run_case(command,output,media,readonly,args.headed,args.guide_smoke) for readonly in (False,True)]
    except Exception as exc:
        failure=str(exc)
    result={'ok':len(results)==2 and all(case['ok'] for case in results) and failure is None,
            'browser':'msedge','runtime':'MockRuntime','cases':results,'reason':failure,
            'scope':'guide-smoke-only' if args.guide_smoke else 'full-ui',
            'screenshots':str(media),'commercial_status':'unapproved'}
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={**result,'report':str(output/'result.json'),'cases':[
        {key:case.get(key) for key in ('ok','readonly','step','reason','disk_policy_ok','server_stopped','graceful_shutdown_ok')}
        | {'checks':len(case.get('checks',[]))} for case in results]}
    print(json.dumps(summary,ensure_ascii=True,indent=2))
    return 0 if result['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
