"""用户显式执行的离线首次准备；不创建引擎、窗口或游戏通道。"""
from __future__ import annotations

import json
from pathlib import Path
import time

from skibo.resource_setup import ResourceSetup, safe_path


CONFIG_PATH = 'configs/SpecialKiboScanTask.json'


def _configuration(root):
    target = safe_path(root, CONFIG_PATH)
    if not target.exists():
        return target, None
    try:
        value = json.loads(target.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise ValueError('任务配置无法读取；原文件未修改，请另选新的数据目录。') from exc
    if not isinstance(value, dict) or not isinstance(value.get('地图'), str) or not value['地图'].strip():
        raise ValueError('已有任务配置缺少有效地图；原文件未修改，请在原软件中选择地图或使用新目录。')
    return target, value


def prepare_local_resources(root, resources, *, timeout=180):
    root, resources = Path(root).resolve(), Path(resources).resolve()
    result = dict(ok=False, no_game_io=True, mode='local_resource_setup', config_created=False)
    setup = None
    try:
        if not root.is_dir():
            raise ValueError('数据目录不存在。')
        target, config = _configuration(root)
        setup = ResourceSetup(root, resources, readonly=False)
        status = setup.status()
        if status['catalog_status'] != 'ready':
            raise ValueError('此包没有可用的离线资源，请解压完整资源包；基础包不能一键准备。')
        packages = setup.local_package_ids()
        setup.start(packages)
        deadline = time.monotonic() + timeout
        while True:
            status = setup.status()
            if status['status'] not in ('running', 'cancelling'):
                break
            if time.monotonic() >= deadline:
                raise ValueError('资源准备超时，可重新执行；不会覆盖已有不同内容。')
            time.sleep(.05)
        if status['status'] != 'completed' or not all(p['installed'] for p in status['packages']):
            raise ValueError(status['error'] or '离线资源校验未完成。')
        from skibo.live_setup import MODEL_FILES, inspect_setup, navigation_map
        # 创建配置前使用与真实启动同一解码门；不把坏底图写成显式选择。
        map_selection = navigation_map(root)
        models = root / 'local-ocr'
        if not all(safe_path(models, name).is_file() and safe_path(models, name).stat().st_size > 0
                   for name in MODEL_FILES):
            raise ValueError('本地OCR模型不完整，未生成任务配置。')
        if config is None:
            config = {'地图': map_selection[0].name}
            target.parent.mkdir(parents=True, exist_ok=True)
            # 独占创建；重复运行或另一进程已创建时绝不覆盖。
            with target.open('x', encoding='utf-8') as handle:
                json.dump(config, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
            result['config_created'] = True
        report = inspect_setup(root, resources, model_dir=models, map_selection=map_selection)
        result.update(ok=report['offline_prerequisites_ok'], preflight=report,
                      packages=len(packages), selected_map=config['地图'])
        if not result['ok']:
            result['error'] = '；'.join(row['key'] + '：' + row['detail']
                                      for row in report['checks'] if not row['ok'])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result['error'] = str(exc)
    finally:
        if setup is not None and not setup.close(timeout=20):
            result.update(ok=False, error='资源工作器仍在退出，请等待后重试。')
    return result
