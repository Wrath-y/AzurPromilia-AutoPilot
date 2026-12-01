"""隔离前端验收：只复制数据到临时目录，始终使用 MockRuntime，不发送游戏输入。"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8875)
    parser.add_argument('--full-schema', action='store_true', help='加载真实任务的完整配置元数据，不运行真实引擎')
    parser.add_argument('--writable', action='store_true', help='仅允许写临时副本，仍不连接真实引擎')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='kibo-frontend-preview-') as directory:
        root = Path(directory)
        shutil.copytree(ROOT / 'assets/map', root / 'assets/map')
        if (ROOT / 'cache/map_tiles').is_dir():
            shutil.copytree(ROOT / 'cache/map_tiles', root / 'cache/map_tiles')
        for name in ('patrol_routes.json', 'patrol_routes_baseline.json'):
            source = ROOT / 'special_kibo_outputs' / name
            if source.is_file():
                target = root / 'special_kibo_outputs' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        os.chdir(root)
        from src.core.config import Config
        from skibo.server.mock_runtime import MockRuntime
        from skibo.server.app import create_app
        runtime = MockRuntime(root)
        app = create_app(runtime, root, token='dev', readonly=not args.writable, static_dir=ROOT / 'frontend/dist')
        api = app.state.api
        defaults = {'巡航航线': ['201', '202'], '米↔单位换算': 3.275, '地图': '弗利斯城邦',
                    '运行模式': '全地图巡航', '扫描方式': '航点巡航', '爬升时间(秒)': 3.0}
        api._meta_task = SimpleNamespace(name='隔离验收配置', description='只写临时副本',
            default_config=defaults, config=Config(str(root / 'configs/preview.json'), defaults),
            config_description={}, config_type={'巡航航线': {'type': 'multi_selection', 'options': [str(i) for i in range(201, 213)]}})
        if args.full_schema:
            from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
            task = SpecialKiboScanTask(metadata_only=True, data_root=root)
            task.after_init()
            api._meta_task = task
        api._meta_ready.set()
        api.warmup_async = lambda: None
        api.gates = lambda: {'ok': True, 'readonly': not args.writable, 'rows': [
            {'name': '隔离验收', 'ok': True, 'text': '仅 MockRuntime / 临时数据'}]}
        def write(name, data):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        routes = api._vd().route_store_state('felis')['routes']
        for index, route in enumerate(routes[:2]):
            points = route['waypoints'][:6]
            run = f'preview-{index}'
            write(f'checkpoints/short_full_patrol/{run}/summary.json', {
                'map_id': 'felis', 'status': '隔离验收记录', 'run_passed': index == 0, 'pulse_count': 12 + index,
                'planned_routes': [route], 'trajectory': [{**p, 'kind': 'verified', 'segment_id': i // 3}
                                                       for i, p in enumerate(points)]})
            if points:
                point = points[0]
                now = time.time()
                record = {'id': 'preview-special', 'first_seen': now - 10, 'last_seen': now,
                    'estimated_world': [point['x'], point['y']], 'world_estimate': [point['x'], point['y']],
                    'player_pose': [point['x'], point['y']], 'observations': 3, 'suspected': index == 1,
                    'icon': {'pixel_offset': [0, 0]}, 'uncertainty_units': 1,
                    'scale_assumption': {'radius_m': 60, 'effective_radius_px': 84.8, 'north_up': True}}
                write(f'checkpoints/short_full_patrol/{run}/special_icons/sightings.json', {'map_id': 'felis', 'sightings': [record]})
                write(f'checkpoints/short_full_patrol/{run}/eggs.json', {'eggs': [record]})
        log_path = root / 'logs/kibo.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text('【隔离验收】仅 MockRuntime 与临时数据，不发送游戏输入。\n', encoding='utf-8')
        print(json.dumps({'port': args.port, 'readonly': api.readonly,
            'sighting_keys': list(api.sightings('felis')['data']),
            'group_keys': list((api.sightings('felis')['data']['groups'] or [{}])[0]),
            'egg_keys': list(api.eggs('felis')['data']),
            'trajectory_example': api.viewer_state('felis')['state']['trajectory'][:1]}, ensure_ascii=False), flush=True)
        import uvicorn
        from skibo.server.event_loop import LOOP_FACTORY
        try:
            uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='warning', loop=LOOP_FACTORY)
        finally:
            runtime.shutdown()
            os.chdir(ROOT)


if __name__ == '__main__':
    main()
