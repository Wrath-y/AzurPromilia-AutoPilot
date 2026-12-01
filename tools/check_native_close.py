"""WebView2原生关窗验收：合成地图+临时目录+默认Mock，不发送游戏输入。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'out/native-close-result.json')
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='kibo-native-close-') as directory:
        data = Path(directory)
        maps = data / 'assets/map'
        maps.mkdir(parents=True)
        Image.new('RGB', (128, 128), (15, 45, 70)).save(maps / 'native.png')
        (maps / 'native.json').write_text(json.dumps({
            'name': '原生关闭验收', 'world_size': [128, 128], 'base_image': 'native.png',
            'boundary': [[-60, -60], [60, -60], [60, 60], [-60, 60]],
            'teleports': [{'name': '合成TP', 'x': 0, 'y': 0}],
        }, ensure_ascii=False), encoding='utf-8')
        before = {p.relative_to(data).as_posix(): p.read_bytes() for p in data.rglob('*') if p.is_file()}
        before_dirs = {p.relative_to(data).as_posix() for p in data.rglob('*') if p.is_dir()}
        result = data / 'result.json'
        command = [sys.executable, '-B', str(ROOT / 'app_desktop.py'), '--data-root', str(data),
                   '--smoke-test', '--smoke-case', 'close-guard', '--smoke-result', str(result)]
        environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            log, _ = process.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            # 仅清理本脚本启动的进程树，不查杀其他窗口或未知服务。
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
            else:
                process.kill()
            log, _ = process.communicate()
            log += '\n原生验收进程超时'
        try:
            report = json.loads(result.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            report = {'ok': False, 'reason': '未生成合法原生结果'}
        after = {p.relative_to(data).as_posix(): p.read_bytes() for p in data.rglob('*') if p.is_file() and p != result}
        after_dirs = {p.relative_to(data).as_posix() for p in data.rglob('*') if p.is_dir()}
        report.update(returncode=process.returncode,
                      read_only_temp_data=before == after and before_dirs == after_dirs,
                      mode='MockRuntime', input_policy='命令不含--real，仅默认契约替身')
        report['ok'] = bool(report.get('ok') and process.returncode == 0 and before == after and before_dirs == after_dirs)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        output.with_suffix('.log').write_text(log, encoding='utf-8')
        print(json.dumps(report, ensure_ascii=True))
        return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
