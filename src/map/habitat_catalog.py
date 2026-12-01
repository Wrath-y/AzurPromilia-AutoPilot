"""栖息地多物种目录；只作展示，不改导航点表或生成发现。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

VERSION = 'habitat-species-v1'
MAX_BYTES = 4 * 1024 * 1024
MAX_HABITATS = 4096
MAX_SPECIES = 512
_KEY = re.compile(r'tex_icon_pet_[0-9]+_[0-9]+\Z')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(_number(v) and abs(v) <= 32768 for v in value))


def _text(value, limit=160):
    return isinstance(value, str) and 0 < len(value) <= limit and all(ord(c) >= 32 for c in value)


def safe_path(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('目录资源不能经过链接')
        if part.exists() and getattr(part.stat(), 'st_file_attributes', 0) & 0x400:
            raise ValueError('目录资源不能经过重解析文件')
    return path


def build_document(markers, *, map_id, scene_id, source_sha256):
    if map_id not in ('felis', 'sprout_valley') or type(scene_id) is not int:
        raise ValueError('未知地图')
    if not isinstance(markers, list) or len(markers) > 20000:
        raise ValueError('源条目超过预算')
    groups, species = {}, {}
    for row in markers:
        if not isinstance(row, dict) or (row.get('t'), row.get('sub')) != (5, 3):
            continue
        extra = row.get('extra')
        if not isinstance(extra, dict):
            raise ValueError('栖息地缺物种字段')
        pet = extra.get('petId')
        name = extra.get('petName') or row.get('n')
        key = row.get('icon') or extra.get('petPixelIcon')
        if (type(pet) is not int or pet <= 0 or not _text(name)
                or not isinstance(key, str) or not _KEY.fullmatch(key)
                or not all(_number(row.get(k)) for k in ('x', 'y'))):
            raise ValueError('栖息地物种或坐标无效')
        probability = extra.get('probability')
        if probability is not None and (not _number(probability) or not 0 <= probability <= 100):
            raise ValueError('刷新概率必须为原始百分数或未知')
        position = [round(row['x'] - 4096, 1), round(4096 - row['y'], 1)]
        if not _point(position):
            raise ValueError('栖息地坐标超限')
        group = extra.get('expandId')
        if group is not None and type(group) is not int:
            raise ValueError('刷新组无效')
        group_key = (tuple(position), group)
        if group_key not in groups:
            identity = hashlib.sha256(json.dumps([map_id, position, group], separators=(',', ':')).encode()).hexdigest()[:20]
            groups[group_key] = dict(habitat_id=f'habitat:{map_id}:{identity}', position=position,
                site_ids=[], spawn_group=group, max_population=3, species=[])
        habitat = groups[group_key]
        source_id = row.get('id')
        if type(source_id) is not int:
            raise ValueError('来源身份无效')
        site_id = f'ap-map:{scene_id}:{source_id}'
        if site_id in habitat['site_ids']:
            raise ValueError('重复来源身份')
        habitat['site_ids'].append(site_id)
        sid = str(pet)
        number = extra.get('iconographyNum')
        if number is not None and (type(number) is not int or number < 0):
            raise ValueError('图鉴编号无效')
        info = dict(species_id=sid, name=name, portrait_key=key, iconography_num=number)
        if sid in species and species[sid] != info:
            raise ValueError('同物种元数据冲突')
        species[sid] = info
        time_type, time_label = extra.get('timeType'), extra.get('timeLabel')
        habitat['species'].append(dict(species_id=sid, name=name, portrait_key=key,
            probability_percent=probability,
            time_type=time_type if _text(time_type, 40) else None,
            time_label=time_label if _text(time_label, 80) else None, source_id=source_id))
    if len(groups) > MAX_HABITATS or len(species) > MAX_SPECIES:
        raise ValueError('栖息地或物种数量超过预算')
    return dict(schema=1, version=VERSION, map_id=map_id,
        source=dict(url=f'https://ap-map.csxylic.com/data/markers_{scene_id}.json', sha256=source_sha256),
        population_rule=dict(special_max_per_habitat=3, egg_max_per_nest=1, basis='user_supplied_rule'),
        probability_note='来源条目出现概率，按原时段保留；不归一化，不代表特殊变异概率。',
        habitats=sorted(groups.values(), key=lambda h: h['habitat_id']),
        species=sorted(species.values(), key=lambda s: (s['iconography_num'] or 0, s['species_id'])))


def load_habitat_catalog(root, map_id):
    empty = dict(status='missing', version=VERSION, habitats=[], species=[])
    if map_id not in ('felis', 'sprout_valley'):
        return empty
    try:
        path = safe_path(Path(root) / 'assets/map/habitats' / f'{map_id}.json')
        if not path.is_file():
            return empty
        if not 0 < path.stat().st_size <= MAX_BYTES:
            raise ValueError('清单大小超过预算')
        raw = path.read_bytes()
        if len(raw) > MAX_BYTES:
            raise ValueError('清单大小超过预算')
        doc = json.loads(raw)
        if doc.get('schema') != 1 or not _text(doc.get('version'), 80) or doc.get('map_id') != map_id:
            raise ValueError('清单身份不符')
        habitats, species = doc['habitats'], doc['species']
        if (not isinstance(habitats, list) or len(habitats) > MAX_HABITATS
                or not isinstance(species, list) or len(species) > MAX_SPECIES):
            raise ValueError('清单数量超限')
        ids, pets = set(), set()
        for row in species:
            pkey = str(row.get('portrait_key') or '')
            if (not isinstance(row, dict) or not _text(row.get('species_id'), 40)
                    or row['species_id'] in pets or not _text(row.get('name'))
                    or (pkey and not _KEY.fullmatch(pkey))):
                raise ValueError('物种清单无效')
            pets.add(row['species_id'])
        for row in habitats:
            pop = row.get('max_population')
            if (not isinstance(row, dict) or not _text(row.get('habitat_id'))
                    or row['habitat_id'] in ids or not _point(row.get('position'))
                    or not (type(pop) is int and 1 <= pop <= 32) or not isinstance(row.get('site_ids'), list)
                    or not 1 <= len(row['site_ids']) <= 128 or not all(_text(v) for v in row['site_ids'])
                    or not isinstance(row.get('species'), list) or not 1 <= len(row['species']) <= 128):
                raise ValueError('栖息地清单无效')
            ids.add(row['habitat_id'])
            for entry in row['species']:
                probability = entry.get('probability_percent')
                epkey = str(entry.get('portrait_key') or '')
                if (entry.get('species_id') not in pets or not _text(entry.get('name'))
                        or (epkey and not _KEY.fullmatch(epkey))
                        or (probability is not None and (not _number(probability) or not 0 <= probability <= 100))):
                    raise ValueError('物种出现条件无效')
        # 只投影展示所需字段，不传播清单中的任意对象/路径。
        return dict(status='ready', version=VERSION, fingerprint=hashlib.sha256(raw).hexdigest(),
            source={key: doc.get('source', {}).get(key) for key in ('url', 'sha256')}
                   if isinstance(doc.get('source'), dict) else None,
            probability_note='来源条目出现概率，按原时段保留；不归一化，不代表特殊变异概率。',
            population_rule=dict(special_max_per_habitat=3, egg_max_per_nest=1, basis='user_supplied_rule'),
            habitats=[{key: row.get(key) for key in ('habitat_id', 'position', 'site_ids', 'spawn_group', 'max_population')}
                | {'species': [{key: entry.get(key) for key in ('species_id', 'name', 'portrait_key',
                    'probability_percent', 'time_type', 'time_label', 'source_id')} for entry in row['species']]}
                for row in habitats],
            species=[{key: row.get(key) for key in ('species_id', 'name', 'portrait_key', 'iconography_num')}
                     for row in species])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return dict(empty, status='invalid')


def enrich_spawns(spawns, catalog):
    """唯一同址才附详情；旧点身份、位置、访问/导航语义完全保留。"""
    habitats = catalog.get('habitats', []) if catalog.get('status') == 'ready' else []
    result = []
    for spawn in spawns:
        row = dict(spawn)
        matches = [h for h in habitats if math.dist((spawn['x'], spawn['y']), h['position']) <= 1.]
        if len(matches) == 1:
            row['habitat'] = deepcopy(matches[0])
        elif len(matches) > 1:
            row['habitat_status'] = 'ambiguous'
        result.append(row)
    return result
