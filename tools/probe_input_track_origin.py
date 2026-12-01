"""v20 故障帧只读台架。所有帧来自文件；重复静图只测计算，不代表连续实机证据。"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def probe(data):
    import cv2
    from src.core.ocr import OCREngine
    from src.core.task_engine import BaseTask
    from src.core.template_matcher import TemplateMatcher
    from src.core.base_mixin.runtime_mixin import RuntimeMixin
    from src.data.main_hud import MAIN_HUD_FEATURE
    from src.image.detection_assets import read_image
    from src.image.flight_pixel_detector import detect_flight_pixels
    from src.image.minimap_local import MinimapLocalMatcher
    from src.image.world_frame_guard import check_world_hud
    from src.map.input_timeline import compile_timeline
    from src.map.route_corridor import check_corridor
    from src.tasks.input_track_replay import TaskObserver
    from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Scan
    from src.tasks.screen_state import ScreenClassifier

    def read(p): return json.loads(p.read_text(encoding='utf8'))
    def timed(fn):
        t = time.perf_counter(); value = fn(); return value, round((time.perf_counter()-t)*1000, 2)

    assets = data/'assets'; maps = assets/'map'; map_id = 'sprout_valley'
    routes = read(data/'special_kibo_outputs/patrol_routes.json')['maps'][map_id]['routes']
    base_path = maps/(map_id+'.png'); base = read_image(base_path, cv2.IMREAD_COLOR)
    ocr = OCREngine(assets, data/'local-ocr'); ready, init_ms = timed(ocr.initialize)
    if not ready: raise RuntimeError(ocr.status)
    templates = TemplateMatcher(assets)
    feature = RuntimeMixin.get_feature_by_resolution(NS(width=1920), MAIN_HUD_FEATURE)
    template, bbox = templates.get_template(feature)

    class Pixels:
        TP_ARRIVAL_HUD_MIN_SCORE = Scan.TP_ARRIVAL_HUD_MIN_SCORE
        _world_hud_score = Scan._world_hud_score
        _match_features = BaseTask._match_features
        template_matcher = templates
        ocr_engine = ocr
        storage_root = data
        def _patrol_budget(self): pass
        def get_feature_by_resolution(self, name): return feature if name == MAIN_HUD_FEATURE else None
        def find_one(self, name, **kw): return BaseTask.find_one(self,self.get_feature_by_resolution(name),**kw)
        def _classify_screen(self, frame, **kw): return self.screen.classify(frame,ocr.ocr,**kw)
        def _first_fresh_frames(self, **kw):
            # 每次离线计算独立计时；这不是原始图像的采集时间，不把静图送给 play。
            yield self.frame.copy(), time.perf_counter()

    result = dict(ocr_init_ms=init_ms, mode='static_file_cpu_only', runs=[])
    for run in sorted((data/'checkpoints/short_full_patrol').iterdir()):
        summary=read(run/'summary.json'); route_id=summary['current_route']['route_id']; route=routes[route_id]
        units=summary['units_per_meter']; raw=route['input_track']; plan=compile_timeline(raw,route['waypoints'],air_speed=raw['reference_speed'])
        origin=NS(position=NS(as_tuple=lambda: tuple(read(run/'teleport_arrival.json')['world'])))
        task=Pixels(); task.screen=ScreenClassifier(); task._patrol_mask_snapshot=summary['minimap_icon_mask']
        task._minimap_matcher=MinimapLocalMatcher(base,plan.samples,units_per_meter=units,radius_m=read(maps/(map_id+'.json'))['minimap']['radius_m'],base_world_size=8192)
        stored=data/'special_kibo_outputs/route_corridors'/map_id/(route_id+'.png')
        record=dict(run=run.name, corridor=check_corridor(stored,base_path,[(p['x'],p['y']) for p in route['waypoints']])['status'],
                    bbox_world=task._minimap_matcher.corridor_bbox_world, source_origin=plan.expected(0)[0], tp_origin=origin.position.as_tuple(), samples=[])
        result['runs'].append(record)
        png=next(run.glob('failure_debug/*/latest_capture.png')); task.frame=read_image(png,cv2.IMREAD_COLOR)
        from src.autopilot.arrow import ArrowReader
        from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer
        from skibo.recording_observer import _TileCache
        def v20():
            loc=SiftCorridorLocalizer(CorridorImage.from_matcher(task._minimap_matcher,base),icon_mask_enabled=task._patrol_mask_snapshot)
            loc._tiles=_TileCache()
            return NS(matcher=loc,arrow=ArrowReader(asset_dir=maps),prior=origin.position.as_tuple())
        ob,record['v20_build_ms']=timed(v20)
        # 与录制器的整图重采样像素格比较，分开配准偏置与真实落点偏差。
        from src.autopilot.geometry import MINIMAP_RADIUS_PX
        from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer
        side=round(8192*MINIMAP_RADIUS_PX/(60*units)); scale=side/8192.; offset=4096.-.5/scale
        grid=SiftCorridorLocalizer(CorridorImage(cv2.resize(base,(side,side),interpolation=cv2.INTER_AREA),scale,-offset,offset),icon_mask_enabled=task._patrol_mask_snapshot)
        record['recording_grid']=grid.locate(task.frame,time.perf_counter(),prior=ob.prior,search_radius=180.).to_dict()
        del grid
        for _ in range(4):
            frame=task.frame.copy(); row={}; state,row['forced_ocr_ms']=timed(lambda:task._classify_screen(frame,force=True))
            hud,row['legacy_hud_ms']=timed(lambda:task._world_hud_score(frame)); phase,row['phase_ms']=timed(lambda:detect_flight_pixels(frame))
            fix,row['sift_ms']=timed(lambda:ob.matcher.locate(frame,time.perf_counter(),prior=ob.prior,search_radius=100.))
            arrow,row['arrow_ms']=timed(lambda:ob.arrow.read_frame(frame)); structure,row['world_roi_ms']=timed(lambda:check_world_hud(frame,template[:,:,:3],bbox))
            row.update(state=state.kind,ocr=ocr.status['last_call'],hud=hud,world_roi=structure.to_dict(),phase=phase.status,fix=fix.to_dict(),arrow=arrow.heading,arrow_reason=arrow.reason,arrow_raw=arrow.raw_heading)
            if fix.accepted: ob.prior=fix.position
            record['samples'].append(row)
        if hasattr(TaskObserver,'warmup'):
            ob,record['v21_build_ms']=timed(lambda:TaskObserver(task,origin,base)); _, record['warmup_ms']=timed(ob.warmup)
            record['warmup']=ob.diagnostics['last']; record['hot']=[]
            for i in range(9):
                time.sleep(.035)  # 跨越 OCR 刷新界限；睡眠不计入观测耗时。
                value,ms=timed(lambda:ob.observe(heading=i<3)); record['hot'].append(dict(observe_ms=ms,reading=ob.diagnostics['last']))
            record['origin_margin_units']=round(6*units-math.dist(value.xy,plan.expected(0.)[0])-value.sigma,3)
    # 两张不同截图/不同 run；只量化跨图重复性，不将它们当同一会话连续三帧。
    a,b=(r['hot'][0]['reading'] for r in result['runs'])
    result['distinct_frame_comparison']=dict(xy_drift=math.dist(a['fix']['position'],b['fix']['position']),
        heading_drift=abs((a['heading']-b['heading']+180)%360-180), distinct_frames=2,
        live_three_frame_stability_proven=False)
    return result


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('data',type=Path); args=ap.parse_args()
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        measurements=probe(args.data.resolve())
    print(json.dumps(measurements,ensure_ascii=False,indent=2))
