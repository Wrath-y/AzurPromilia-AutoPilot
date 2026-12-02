"""试验发现的有界只读投影与精确来源图片；不导入推理、定位或输入模块。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from viewer.cache import indexed_json_files

MAX_RUNS, MAX_TRACKS, MAX_OBSERVATIONS = 8, 64, 8
MAX_EVENTS, MAX_CANDIDATES = 256, 32
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT = 1920, 1080
MAX_IMAGE_HEADER = 64 * 1024
_IDENTIFIER = re.compile(r'[\w.-]{1,160}', re.UNICODE)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _identifier(value):
    if type(value) is int:
        value = str(value)
    return value if (isinstance(value, str) and _IDENTIFIER.fullmatch(value)
                     and not value.endswith('.')) else None


def _number(value):
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _integer(value):
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _safe(root, path):
    """拒绝任一层的符号链接/Windows重解析点，包括目录junction。"""
    if not path.is_relative_to(root):
        raise ValueError('证据路径不在当前数据目录')
    for part in (path, *path.parents):
        info = part.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
                or getattr(part, 'is_junction', lambda: False)()):
            raise ValueError('证据不允许链接或junction')
    return path


def _read(root, cache, path):
    _safe(root, path)
    result = cache.read(path, {}, copy=False)
    _safe(root, path)
    return _mapping(result)


def _base(root):
    return root / 'checkpoints' / 'short_full_patrol'


def _run_matches(report, run_id):
    return report.get('run_id') in (None, run_id)


def _map_matches(row, report, names, run_id):
    declared = row.get('map_id')
    return (row.get('run_id') in (None, run_id)
            and (declared if declared is not None else report.get('map_id')) in names)


def _image_path(root, run_id, kind, row):
    if kind == 'special':
        images = row.get('images') if isinstance(row.get('images'), dict) else {}
        reference = images.get('minimap') or images.get('world')
        if not isinstance(reference, str):
            raise ValueError('此来源未保存图片')
        if not re.fullmatch(r'[\w.-]+\.(?:png|jpg|jpeg)', reference, re.IGNORECASE):
            raise ValueError('特殊奇波证据图片引用无效')
        relative = Path('special_icons') / reference
    else:
        reference = row.get('evidence' if kind == 'trial' else 'image')
        if not isinstance(reference, str):
            raise ValueError('此来源未保存图片')
        if kind == 'trial':
            if not re.fullmatch(r'difference-[0-9]{3}\.png', reference):
                raise ValueError('试验图片引用无效')
            relative = Path('perception_trial') / reference
        else:
            if not re.fullmatch(r'egg_evidence/[\w.-]+\.(?:png|jpg|jpeg)', reference, re.IGNORECASE):
                raise ValueError('蛋证据图片引用无效')
            relative = Path(reference)
    path = _safe(root, _base(root) / run_id / relative)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_IMAGE_BYTES:
        raise ValueError('证据图片为空、过大或不是普通文件')
    return path


def _same_opened_file(before, opened):
    # 沿用local_models的跨来源策略；Windows stat/fstat的ctime语义可能不同。
    if (before.st_size, before.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
        return False
    return os.name == 'nt' or (before.st_dev, before.st_ino) == (opened.st_dev, opened.st_ino)


def _image_dimensions(data, png):
    """只解析有界PNG IHDR/JPEG SOF，不解压像素或调用图片解码器。"""
    header = memoryview(data)[:MAX_IMAGE_HEADER]
    if png:
        if (len(header) < 33 or header[:8] != b'\x89PNG\r\n\x1a\n'
                or header[8:16] != b'\x00\x00\x00\rIHDR'):
            raise ValueError('证据PNG图片头无效')
        width, height = int.from_bytes(header[16:20], 'big'), int.from_bytes(header[20:24], 'big')
    else:
        if header[:2] != b'\xff\xd8':
            raise ValueError('证据JPEG图片头无效')
        offset, dimensions = 2, None
        for _ in range(256):
            if offset >= len(header) or header[offset] != 0xff:
                break
            while offset < len(header) and header[offset] == 0xff:
                offset += 1
            if offset + 3 > len(header):
                break
            marker = header[offset]
            offset += 1
            if marker in (0x00, 0xd8, 0xd9, 0xda) or 0xd0 <= marker <= 0xd7:
                break
            if marker == 0x01:
                continue
            length = int.from_bytes(header[offset:offset + 2], 'big')
            if length < 2 or offset + length > len(header):
                break
            if marker in (0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
                if length < 8 or length != 8 + 3 * header[offset + 7]:
                    break
                dimensions = (int.from_bytes(header[offset + 5:offset + 7], 'big'),
                              int.from_bytes(header[offset + 3:offset + 5], 'big'))
                break
            offset += length
        if dimensions is None:
            raise ValueError('证据JPEG缺少有界尺寸信息')
        width, height = dimensions
    if not (0 < width <= MAX_IMAGE_WIDTH and 0 < height <= MAX_IMAGE_HEIGHT):
        raise ValueError('证据图片尺寸超过1920×1080或为空')
    return width, height


def _model_metadata(trial):
    model = _mapping(trial.get('model'))
    digest = model.get('manifest_sha256')
    policy = _mapping(trial.get('policy'))
    return {'model': {'model_id': _identifier(model.get('model_id')),
                      'version': _identifier(model.get('version')),
                      'manifest_sha256': digest.lower() if isinstance(digest, str)
                      and re.fullmatch(r'[0-9a-fA-F]{64}', digest) else None},
            'policy_version': _identifier(policy.get('version', model.get('policy_version')))}


def _image_id(mid, run_id, kind, index, row):
    # 不接受客户端路径；图片身份绑定精确run、成员/事件和原始图片帧。
    if kind == 'trial':
        keys = ('frame_id', 'captured_at', 'observation_time', 'route_id', 'epoch', 'evidence')
    elif kind == 'special':
        keys = ('id', 'first_seen', 'image_timestamp', 'images')
    else:
        keys = ('id', 'first_seen', 'image_timestamp', 'image')
    binding = [mid, run_id, kind, index, row.get('run_id'), row.get('map_id'), *[row.get(k) for k in keys]]
    digest = hashlib.sha256(json.dumps(binding, ensure_ascii=True, sort_keys=True).encode()).hexdigest()[:24]
    return f'{index}-{digest}'


def image_descriptor(root, mid, run_id, kind, index, row):
    if not _identifier(run_id):
        return {'status': 'unavailable', 'id': None}
    try:
        _image_path(root, run_id, kind, row)
        return {'status': 'available', 'id': _image_id(mid, run_id, kind, index, row)}
    except FileNotFoundError:
        return {'status': 'missing', 'id': None}
    except (OSError, ValueError, TypeError):
        has_ref = (bool((row.get('images') or {}).get('minimap') or (row.get('images') or {}).get('world'))
                   if kind == 'special' else bool(row.get('evidence' if kind == 'trial' else 'image')))
        return {'status': 'missing' if not has_ref else 'unavailable', 'id': None}


def _candidate_rows(events, report, names, run_id):
    for index in range(len(events) - 1, max(-1, len(events) - MAX_EVENTS - 1), -1):
        event = _mapping(events[index])
        if event.get('event') != 'comparison' or not _map_matches(event, report, names, run_id):
            continue
        route, epoch = _identifier(event.get('route_id')), _integer(event.get('epoch'))
        frame = event.get('frame_id')
        if route is None or epoch is None or not isinstance(frame, str) or not 0 < len(frame) <= 200:
            continue
        candidates = event.get('candidates')
        if not isinstance(candidates, list):
            continue
        for candidate in candidates[:MAX_CANDIDATES]:
            candidate = _mapping(candidate)
            track = _integer(candidate.get('track_id'))
            if track is not None:
                yield index, event, candidate, (route, epoch, track)


def _confirmed(event, candidate):
    return (event.get('status') == 'complete' and candidate.get('accepted') is True
            and candidate.get('temporal_status') == 'confirmed')


def _evidence_metadata(event):
    if not isinstance(event.get('evidence'), str):
        return {'evidence_kind': None, 'evidence_crop': None}
    crop = event.get('evidence_crop', [34, 13, 220, 220])
    valid = (isinstance(crop, (list, tuple)) and len(crop) == 4
             and all(type(v) is int and 0 <= v <= 16384 for v in crop) and crop[2] > 0 and crop[3] > 0)
    kind = event.get('evidence_kind', 'difference')
    return {'evidence_kind': kind if kind in ('confirmation', 'difference') else None,
            'evidence_crop': list(crop) if valid else None}


def trial_discoveries(root, cache, mid, names):
    """只读最近8份报告索引，最多64轨迹/每轨迹8帧；不扫描out或provider历史。"""
    result = {'map_id': mid, 'limits': {'runs': MAX_RUNS, 'tracks': MAX_TRACKS, 'observations': MAX_OBSERVATIONS},
              'runs': [], 'truncated': False, 'unavailable_runs': 0}
    base = _base(root)
    if not base.exists():
        return result
    try:
        _safe(root, base)
        reports = indexed_json_files(base, '*/summary.json', limit=MAX_RUNS + 1)
    except (OSError, ValueError):
        result['unavailable_runs'] = 1
        return result
    result['truncated'] = len(reports) > MAX_RUNS
    budget = MAX_TRACKS
    for path, _ in reports[:MAX_RUNS]:
        run_id = path.parent.name
        if not _identifier(run_id):
            continue
        trial_path = path.parent / 'perception_trial' / 'summary.json'
        if not trial_path.exists():
            continue
        try:
            report = _read(root, cache, path)
            if not _run_matches(report, run_id):
                continue
            trial = _read(root, cache, trial_path)
            events = trial.get('events')
            if not isinstance(events, list):
                raise ValueError('缺少试验事件列表')
            tracks = {}
            truncated = len(events) > MAX_EVENTS or any(
                isinstance(_mapping(row).get('candidates'), list)
                and len(row['candidates']) > MAX_CANDIDATES for row in events[-MAX_EVENTS:])
            # 只有complete+accepted+confirmed的轨迹可入摘要，pending帧仅作历史依据。
            for _, event, candidate, key in _candidate_rows(events, report, names, run_id):
                if _confirmed(event, candidate) and key not in tracks:
                    if len(tracks) >= budget:
                        truncated = True
                        continue
                    tracks[key] = {'run_id': run_id, 'map_id': mid, 'route_id': key[0], 'epoch': key[1],
                                   'track_id': key[2], 'position': None, 'human_verified': False,
                                   'score_calibrated': False, 'confirmed_count': 0, 'observation_count': 0,
                                   'observations': []}
            seen = {key: set() for key in tracks}
            confirmed_frames = {key: set() for key in tracks}
            for index, event, candidate, key in _candidate_rows(events, report, names, run_id):
                if key not in tracks:
                    continue
                track = tracks[key]
                frame = event['frame_id']
                confirmed = _confirmed(event, candidate)
                if confirmed:
                    confirmed_frames[key].add(frame)
                if frame in seen[key]:
                    continue
                seen[key].add(frame)
                track['observation_count'] += 1
                if len(track['observations']) >= MAX_OBSERVATIONS:
                    truncated = True
                    continue
                score = _number(candidate.get('score'))
                track['observations'].append({
                    'event_index': index, 'frame_id': frame, 'observed_at': _number(event.get('observation_time')),
                    'complete': event.get('status') == 'complete', 'accepted': candidate.get('accepted') is True,
                    'temporal_status': candidate.get('temporal_status') if candidate.get('temporal_status') in (
                        'pending', 'confirmed', 'conflict', 'discarded_job') else 'unknown',
                    'confirmed': confirmed, 'score': score if score is not None and 0 <= score <= 1 else None,
                    **_evidence_metadata(event),
                    'image': image_descriptor(root, mid, run_id, 'trial', index, event),
                })
            for key, track in tracks.items():
                track['confirmed_count'] = len(confirmed_frames[key])
            if tracks or report.get('map_id') in names:
                result['runs'].append({'run_id': run_id, 'map_id': mid,
                    'mode': trial.get('mode') if trial.get('mode') in ('shadow', 'eggtrial') else 'unknown',
                    'status': trial.get('status') if trial.get('status') in ('closed', 'active', 'unavailable', 'degraded') else 'unknown',
                    **_model_metadata(trial),
                    'tracks': list(tracks.values()), 'truncated': truncated})
            budget -= len(tracks)
            result['truncated'] = result['truncated'] or truncated
        except (OSError, ValueError, TypeError, RecursionError):
            result['unavailable_runs'] += 1
    return result


def evidence_image(root, cache, mid, names, run_id, kind, source_id):
    """每次重验服务器引用；返回有界字节，避免FileResponse稍后再打开另一个文件。"""
    if not _identifier(run_id) or kind not in ('trial', 'egg', 'special'):
        raise ValueError('证据来源无效')
    match = re.fullmatch(r'(0|[1-9][0-9]{0,6})-[0-9a-f]{24}', source_id)
    if match is None:
        raise ValueError('证据身份无效')
    index = int(match.group(1))
    run = _base(root) / run_id
    report = _read(root, cache, run / 'summary.json')
    if not _run_matches(report, run_id):
        raise ValueError('会话来源不匹配')
    doc_rel = ('perception_trial/summary.json' if kind == 'trial'
               else 'special_icons/sightings.json' if kind == 'special'
               else 'eggs.json')
    row_key = 'events' if kind == 'trial' else 'sightings' if kind == 'special' else 'eggs'
    document = _read(root, cache, run / doc_rel)
    rows = document.get(row_key)
    if not isinstance(rows, list) or index >= len(rows):
        raise ValueError('证据记录不存在')
    row = _mapping(rows[index])
    context = report if kind == 'trial' else {'map_id': document.get('map_id', report.get('map_id'))}
    if (not _map_matches(row, context, names, run_id)
            or (kind == 'trial' and row.get('event') != 'comparison')
            or source_id != _image_id(mid, run_id, kind, index, row)):
        raise ValueError('证据记录已变化或不属于当前地图')
    path = _image_path(root, run_id, kind, row)
    before = path.stat()
    with path.open('rb') as handle:
        opened = os.fstat(handle.fileno())
        _safe(root, path)
        if not _same_opened_file(before, opened):
            raise ValueError('证据图片读取期间发生变化')
        data = handle.read(MAX_IMAGE_BYTES + 1)
    _safe(root, path)
    if cache._version(before) != cache._version(path.stat()) or len(data) > MAX_IMAGE_BYTES:
        raise ValueError('证据图片读取期间发生变化或超过上限')
    png = path.suffix.lower() == '.png'
    _image_dimensions(data, png)
    return data, 'image/png' if png else 'image/jpeg'
