"""读取锁定的已安装前端生产依赖与许可文本哈希；不联网、不安装、不作法律放行。"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect(root=ROOT):
    frontend = Path(root) / 'frontend'
    lock_path = frontend / 'package-lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    packages, errors = {}, []
    for relative, entry in lock.get('packages', {}).items():
        if not relative or entry.get('dev') or entry.get('optional'):
            continue
        # 不按未知路径读取宿主文件；仅接受锁文件的 node_modules 路径。
        parts = Path(relative).parts
        if not relative.startswith('node_modules/') or '..' in parts or Path(relative).is_absolute():
            errors.append('锁文件中存在非法包路径：' + relative)
            continue
        directory = (frontend / relative).resolve()
        if not directory.is_relative_to((frontend / 'node_modules').resolve()):
            errors.append('包路径越界：' + relative)
            continue
        try:
            package = json.loads((directory / 'package.json').read_text(encoding='utf-8'))
            name, version = package['name'], package['version']
            if version != entry['version']:
                raise ValueError('实际版本与锁文件不匹配')
            license_value = package.get('license') or 'NOASSERTION'
            if isinstance(license_value, dict):
                license_value = license_value.get('type') or 'NOASSERTION'
            notices = []
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.name.lower().startswith(('license', 'licence', 'copying', 'notice')):
                    notices.append({'path': path.relative_to(frontend).as_posix(),
                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            if license_value == 'NOASSERTION':
                errors.append('缺少包级许可声明：' + name)
            packages[(name, version)] = {'name': name, 'version': version, 'license': license_value,
                                         'license_files': notices}
        except (OSError, ValueError, KeyError) as exc:
            errors.append(relative + '：' + str(exc))
    rows = sorted(packages.values(), key=lambda row: (row['name'], row['version']))
    counts = {}
    for row in rows:
        counts[row['license']] = counts.get(row['license'], 0) + 1
    return {'schema': 1, 'ok': not errors, 'checked_on': '2026-10-24',
            'scope': '只读 package-lock 非 dev/optional 包及实际 metadata / 许可文本哈希；不冒称所有打包组件已清权',
            'package_lock_sha256': hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            'packages': rows, 'license_counts': counts, 'missing_license_text': [r['name'] for r in rows if not r['license_files']], 'errors': errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    result = inspect(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
