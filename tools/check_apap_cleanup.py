"""串行、低优先级单核运行本次产品整理定向检查，不连接游戏。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frontend', action='store_true')
    parser.add_argument('--patterns', nargs='*', default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'out'):
        raise SystemExit('输出须为out内尚不存在的新目录')
    output.mkdir(parents=True)
    import psutil
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    process.cpu_affinity([process.cpu_affinity()[0]])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1', OPENCV_FOR_THREADS_NUM='1', UV_THREADPOOL_SIZE='1')
    results = []
    for pattern in args.patterns:
        result = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(ROOT / 'tools/check_offline.py'),
            '--pattern', pattern, '--memory-mb', '768', '--timeout', '90'],
            cwd=ROOT, env=env, capture_output=True, timeout=120)
        (output / (pattern+'.json')).write_bytes(result.stdout)
        (output / (pattern+'.stderr.log')).write_bytes(result.stderr)
        results.append(dict(check=pattern, exit_code=result.returncode))
        print(pattern, result.returncode, flush=True)
        if result.returncode:
            try:
                report = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                print(result.stdout.decode('utf-8', errors='replace'), flush=True)
            else:
                print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            print(result.stderr.decode('utf-8', errors='replace'), flush=True)
    if args.frontend:
        executable = os.environ.get('APAP_NODE') or shutil.which('node')
        if not executable:
            raise SystemExit('未找到Node.js；请安装受支持版本或通过APAP_NODE指定解释器')
        node = Path(executable)
        env['PATH'] = str(node.parent)+os.pathsep+env['PATH']
        commands = [('typecheck', [str(node), 'node_modules/typescript/bin/tsc', '-b']),
            ('lint', [str(node), 'node_modules/eslint/bin/eslint.js', '.', '--max-warnings', '0']),
            ('build', [str(node), 'node_modules/vite/bin/vite.js', 'build'])]
        for name, command in commands:
            result = subprocess.run(command, cwd=ROOT / 'frontend', env=env, capture_output=True, timeout=120)
            (output / (name+'.log')).write_bytes(result.stdout+result.stderr)
            results.append(dict(check=name, exit_code=result.returncode))
            print(name, result.returncode, flush=True)
    (output / 'results.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    raise SystemExit(int(any(row['exit_code'] for row in results)))


if __name__ == '__main__':
    main()
