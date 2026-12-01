"""仅迁移/移除R1退役路径，不改变任何权利批准或许可证。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT/'release-policy.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    before = data['commercial_status']
    removed = set(('app.py','app_web.py','src/icons.py','skibo/task_proxy.py',
        'skibo/webui/__init__.py','skibo/webui/server.py','tests/test_canvas_contracts.py',
        'tests/test_ui_contracts.py','tests/test_ui_polish.py'))
    replacements = {f'skibo/webui/{name}.py': f'skibo/server/{name}.py'
        for name in ('api','contract','mock_runtime')}
    rows = []
    for item in data['files']:
        relative = item['path']
        if relative in removed or relative.startswith(('skibo/ui/','skibo/webui/static/')):
            continue
        rows.append(dict(item, path=replacements.get(relative, relative)))
    data['files'] = rows
    if data['commercial_status'] != before:
        raise RuntimeError('批准状态不可变更')
    backup = ROOT/'out/legacy-ui-retirement-20261113/release-policy-before.json'
    if backup.exists():
        raise SystemExit('拒绝覆盖政策副本')
    backup.write_bytes(path.read_bytes())
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print('退役路径清理完成；commercial_status='+before)


if __name__ == '__main__':
    main()
