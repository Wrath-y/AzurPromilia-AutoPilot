"""冻结包验收的合成夹具与断言；不读取项目素材，不创建游戏输入通道。"""
from __future__ import annotations

from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path

from PIL import Image


def seed_fixture(root: Path, label: str, marker: int) -> dict:
    """相同文件名/地图ID、不同内容；所有目标须尚不存在，防止误覆盖。"""
    point = marker % 100
    route = {'id': 'isolated-route', 'name': label + '航线', 'waypoints': [
        {'id': 'first', 'name': label + '起点', 'x': 0, 'y': 0, 'must_reach': True},
        {'id': 'second', 'name': label + '终点', 'x': point, 'y': -point}]}
    name = label + '地图'
    docs = {
        'assets/map/island.json': {
            'name': name, 'world_size': [400, 400], 'base_image': 'island.png',
            'boundary': [[-180, -180], [180, -180], [180, 180], [-180, 180]],
            'teleports': [{'name': label + 'TP', 'x': 0, 'y': 0}]},
        'assets/map/patrol_points_island.json': {'units_per_meter': 1, 'points': [
            {'id': 'isolated-point', 'markType': 101, 'x': point, 'y': -point}]},
        'assets/map/patrol_species.json': {'types': {'101': {'markTypeName': label + '刷新点'}}},
        'configs/SpecialKiboScanTask.json': {'地图': name, '飞行速度(单位)': marker,
            '米↔单位换算': 1, '运行模式': '录制模式', '巡航航线': ['isolated-route']},
        'special_kibo_outputs/patrol_routes.json': {'schema_version': 1, 'maps': {
            'island': {'active_route_id': 'isolated-route', 'routes': {'isolated-route': route}}}},
        'checkpoints/short_full_patrol/isolated-run/summary.json': {'map_id': 'island',
            'status': label + '报告', 'planned_routes': [route], 'units_per_meter': 1,
            'trajectory': [{'x': point, 'y': -point, 'kind': 'verified', 'segment_id': 0}]},
        'special_kibo_outputs/daily_patrol.json': {'days': {
            (date.today() + timedelta(days=shift)).isoformat(): {'island': {
                'daily-scan45-v3-units-1': {'confirmed': {'isolated-point': {'fixture': label}}}}}
            for shift in (-1, 0, 1)}},
        'special_kibo_outputs/tp_observations.json': {'schema_version': 1,
            'fixture': label, 'maps': {'island': {'marker': marker}}},
    }
    color = (marker % 200, (marker * 2) % 200, (marker * 3) % 200)
    planned = [root / relative for relative in [*docs, 'assets/map/island.png']]
    if any(path.exists() for path in planned):
        raise ValueError('拒绝覆盖已有夹具或用户数据')
    for relative, doc in docs.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, ensure_ascii=False), encoding='utf-8')
    Image.new('RGB', (64, 64), color).save(root / 'assets/map/island.png')
    return {'label': label, 'name': name, 'marker': marker, 'point': point, 'color': color}


def snapshot_tree(root: Path) -> dict:
    """同时比对文件内容/mtime与目录集合，发现readonly创建空目录等副作用。"""
    records = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise ValueError('验收目录不能含链接')
        if path.is_file():
            records[relative] = (path.stat().st_size, path.stat().st_mtime_ns,
                                 hashlib.sha256(path.read_bytes()).hexdigest())
        elif path.is_dir():
            records[relative + '/'] = None
    return records


def verify_fixture(get_json, get_bytes, post_json, fixture: dict) -> dict:
    """回调可接真实冻结HTTP，也可接离线TestClient；断言不依赖宿主路径。"""
    checks = []

    def require(condition, message):
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    health = get_json('/api/health')
    require(health.get('simulate') is True and health.get('readonly') is True, '默认替身且readonly')
    schema = get_json('/api/config/schema')
    require(schema.get('ready') is True, '真实任务元数据加载完成')
    config = {item['key']: item for category in schema.get('categories', []) for item in category['items']}
    require(config['地图']['value'] == fixture['name'], '任务配置地图来自指定目录')
    require(config['飞行速度(单位)']['value'] == fixture['marker'], '任务参数来自指定目录')
    require(config['巡航航线']['options'] == ['isolated-route'], '任务注册表航线选项来自指定目录')
    maps = get_json('/api/maps')
    require([(m['id'], m['name']) for m in maps.get('maps', [])] == [('island', fixture['name'])], '地图来自指定目录')
    geometry = get_json('/api/maps/island/geometry')['map']
    require(geometry['teleports'][0]['name'] == fixture['label'] + 'TP', 'TP目录来自指定目录')
    pixel = Image.open(io.BytesIO(get_bytes('/api/maps/island/image'))).convert('RGB').getpixel((0, 0))
    require(all(abs(value - expected) <= 4 for value, expected in zip(pixel, fixture['color'])), '底图像素来自指定目录')
    routes = get_json('/api/maps/island/routes')['route_store']['routes']
    require(len(routes) == 1 and routes[0]['name'] == fixture['label'] + '航线', '航线库来自指定目录')
    viewer = get_json('/api/maps/island/viewer')['state']
    require(viewer['run_id'] == 'isolated-run' and viewer['status'] == fixture['label'] + '报告', '报告来自指定目录')
    require(viewer['trajectory'][0]['x'] == fixture['point'], '历史坐标来自指定目录')
    require(viewer['visited']['isolated-point']['fixture'] == fixture['label'], '每日访问数据来自指定目录')
    require(viewer['tp_profiles']['fixture'] == fixture['label'], 'TP缓存来自指定目录')
    changed = post_json('/api/config', {'key': '飞行速度(单位)', 'value': fixture['marker'] + 1})
    require(changed.get('ok') is True and changed.get('readonly') is True, '配置修改仅会话有效')
    config = get_json('/api/config/schema')
    speed = next(item['value'] for category in config['categories'] for item in category['items'] if item['key'] == '飞行速度(单位)')
    require(speed == fixture['marker'] + 1, '会话配置反馈实际变化')
    ignored = post_json('/api/maps/island/routes/reset', {})
    require(ignored == {'ok': True, 'readonly': True}, 'readonly路线重置不写盘')
    return {'ok': True, 'label': fixture['label'], 'checks': len(checks), 'verified': checks}
