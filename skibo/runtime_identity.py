"""构建身份与文件级环境摘要：只读标准库，不连接游戏或导入OCR/捕获/输入。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import sys
import tomllib

BUILD_INFO_NAME = 'build-info.json'
_HEX = re.compile(r'^[a-f0-9]{64}$')
# 保留旧构建身份的读取，并接受 Python PEP 440 及 v0.2.0-75.4 格式。
_VERSION = re.compile(r'v?[0-9]+(?:\.[0-9]+){1,3}(?:(?:a|b|rc|\.post)[0-9]+)?(?:[-+][A-Za-z0-9.-]+|\.[A-Za-z][A-Za-z0-9.-]*)?')


def display_version(version):
    """包版本保留 PEP 440；对外统一使用清晰版本号。"""
    if isinstance(version, str):
        if version == '0.2.0.post75':
            return 'v0.2.0-75.4'
        match = re.fullmatch(r'([0-9]+(?:\.[0-9]+){1,3})(a|b|rc)([0-9]+)', version)
        if match:
            return match[1] + ' ' + {'a': 'alpha', 'b': 'beta', 'rc': 'rc'}[match[2]]
    return version


def input_digest(entries):
    """只哈希白名单路径/内容摘要，不包含本机路径、用户名或mtime。"""
    values = sorted([{'path': item['path'], 'sha256': item['sha256']} for item in entries], key=lambda item: item['path'])
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def frontend_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return []
    files = []
    for path in sorted(directory.rglob('*')):
        if path.is_symlink():
            raise ValueError('前端构建不能包含链接')
        if path.is_file():
            files.append({'path': 'frontend/dist/' + path.relative_to(directory).as_posix(),
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return files


def make_build_info(version, entries, built_at=None):
    """构建器调用；必须由实际staging文件计算，不从用户配置取得版本。"""
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError('构建版本格式无效')
    if not entries or any(not _HEX.fullmatch(item.get('sha256', '')) for item in entries):
        raise ValueError('构建输入摘要无效')
    stamp = built_at or datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
    moment = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
    if moment.utcoffset() is None:
        raise ValueError('构建时间必须含时区')
    stamp = moment.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
    digest = input_digest(entries)
    return {'schema': 1, 'app_version': version,
            'build_id': moment.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + digest[:12],
            'built_at': stamp, 'inputs_digest': digest, 'input_count': len(entries),
            'frontend_digest': input_digest([item for item in entries if item['path'].startswith('frontend/dist/')]),
            'commercial_status': 'unapproved'}


def valid_build_info(data):
    if not isinstance(data, dict) or data.get('schema') != 1 or data.get('commercial_status') != 'unapproved':
        return False
    if not isinstance(data.get('app_version'), str) or not _VERSION.fullmatch(data['app_version']):
        return False
    if not isinstance(data.get('build_id'), str) or not re.fullmatch(r'[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}', data['build_id']):
        return False
    if not all(isinstance(data.get(key), str) and _HEX.fullmatch(data[key]) for key in ('inputs_digest', 'frontend_digest')):
        return False
    if not data['build_id'].endswith(data['inputs_digest'][:12]) or type(data.get('input_count')) is not int or data['input_count'] <= 0:
        return False
    try:
        moment = datetime.fromisoformat(data['built_at'].replace('Z', '+00:00'))
        return moment.utcoffset() is not None and data['build_id'].startswith(moment.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def probe_file(key, label, path, *, directory=False):
    path = Path(path) if path is not None else None
    result = {'key': key, 'label': label, 'path': str(path) if path is not None else None,
              'status': 'missing', 'size': None, 'kind': 'directory' if directory else 'file'}
    if path is None:
        return result
    try:
        if directory:
            result['status'] = 'present' if path.is_dir() else 'missing'
        elif path.is_file():
            result['size'] = path.stat().st_size
            result['status'] = 'present' if result['size'] > 0 else 'empty'
    except (OSError, ValueError):
        result['status'] = 'unreadable'
    return result


class RuntimeIdentity:
    def __init__(self, resources, *, frozen=None, executable=None):
        self.resources = Path(resources).resolve()
        self.frozen = bool(getattr(sys, 'frozen', False)) if frozen is None else frozen
        self.executable = str(Path(executable or sys.executable).resolve())
        self.build = {'kind': 'frozen' if self.frozen else 'source', 'metadata_status': 'missing' if self.frozen else 'source',
                      'app_version': None, 'build_id': None, 'built_at': None, 'inputs_digest': None, 'frontend_digest': None}
        if self.frozen:
            path = self.resources / BUILD_INFO_NAME
            try:
                if path.stat().st_size > 16384:
                    raise ValueError('构建元数据过大')
                data = json.loads(path.read_text(encoding='utf-8'))
                if not valid_build_info(data):
                    raise ValueError('构建元数据无效')
                self.build.update({key: data[key] for key in ('app_version', 'build_id', 'built_at', 'inputs_digest', 'frontend_digest')})
                self.build['metadata_status'] = 'available'
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError):
                self.build['metadata_status'] = 'invalid'
        else:
            try:
                data = tomllib.loads((self.resources / 'pyproject.toml').read_text(encoding='utf-8'))
                version = data['project']['version']
                if isinstance(version, str) and _VERSION.fullmatch(version):
                    self.build['app_version'] = version
            except (OSError, ValueError, KeyError, TypeError):
                pass

    def summary(self):
        result = dict(self.build)
        result['app_version'] = display_version(result['app_version'])
        return result

    def inspect(self, root, *, simulate, readonly, frontend_dir, native_window=False):
        from skibo.live_setup import default_model_dir, MODEL_FILES
        root = Path(root).resolve()
        try:
            models = default_model_dir()
        except (OSError, ValueError):
            models = None
        model_source = 'environment' if os.environ.get('SKIBO_OCR_MODEL_DIR') else 'package_default'
        rows = [probe_file('data_root', '当前数据目录', root, directory=True),
                probe_file('map_directory', '地图资源目录', root / 'assets/map', directory=True),
                probe_file('task_config', '磁盘任务配置', root / 'configs/SpecialKiboScanTask.json'),
                probe_file('templates', '界面识别模板标注', root / 'assets/coco_annotations.json'),
                probe_file('special_icon', '特殊图标模板', root / 'assets/map/special_kibo_core8_source.png'),
                probe_file('arrow_mask', '大地图箭头mask', root / 'assets/map/bigmap_arrow_south_mask.png')]
        for relative in MODEL_FILES:
            rows.append(probe_file('model:' + relative, 'OCR · ' + relative, models / relative if models else None))
        if frontend_dir is not None:
            rows.append(probe_file('frontend', '前端首页', Path(frontend_dir) / 'index.html'))
        match = None
        if self.build['frontend_digest'] and frontend_dir is not None:
            try:
                match = input_digest(frontend_files(frontend_dir)) == self.build['frontend_digest']
            except (OSError, ValueError):
                match = False
        mode = 'demo' if simulate is True else 'real' if simulate is False else 'unknown'
        system = {'python': platform.python_version(), 'system': platform.system(), 'release': platform.release(),
                  'machine': platform.machine(), 'bits': struct.calcsize('P') * 8}
        checked_at = datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
        result = {'ok': True, 'no_game_io': True, 'checked_at': checked_at, 'build': self.summary(),
                  'runtime': {'mode': mode, 'readonly': bool(readonly), 'native_window': bool(native_window)},
                  'system': system, 'frontend_matches_build': match,
                  'model_source': model_source, 'resources': rows,
                  'paths': {'executable': self.executable, 'resources': str(self.resources), 'data_root': str(root),
                            'frontend': str(frontend_dir) if frontend_dir is not None else None,
                            'models': str(models) if models is not None else None}}
        # 脱敏摘要用固定白名单构造，不拼路径/命令行/任意环境变量或日志。
        result['redacted_summary'] = json.dumps({'application': 'AzurPromilia-AutoPilot', 'checked_at': checked_at, 'build': result['build'],
            'runtime': result['runtime'], 'system': system, 'frontend_matches_build': match,
            'model_source': model_source, 'resource_status': [{'key': row['key'], 'status': row['status']} for row in rows],
            'scope': '仅文件存在性/大小与构建摘要，不验证游戏采集、OCR内容或通行'}, ensure_ascii=False, indent=2)
        return result
