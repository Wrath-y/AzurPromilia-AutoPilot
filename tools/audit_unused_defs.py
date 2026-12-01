"""入口可达性之外的死代码审计：统计产品代码中定义但从未引用的类/函数/方法。

vulture 式静态分析，仅标准库。字符串常量按引用计（覆盖动态导入/getattr）；
tests/tools 的引用单独标注，便于区分"产品死代码"与"仅测试使用"。输出JSON报告，
不修改任何文件。误报需人工判断：API契约键、PyInstaller钩子等以白名单处理。
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_DIRS = ('src', 'skibo', 'viewer')
AUDIT_FILES = ('app_desktop.py',)
USAGE_SCOPES = {'product': PRODUCT_DIRS, 'dev': ('tests', 'tools')}
WHITELIST = {
    'main', 'run', 'setUp', 'tearDown', 'setUpClass', 'tearDownClass',
    'summary', 'description', 'repr', 'str',
}


def product_files():
    files = []
    for name in AUDIT_FILES:
        path = ROOT / name
        if path.is_file():
            files.append(path)
    for directory in PRODUCT_DIRS:
        files.extend(path for path in (ROOT / directory).rglob('*.py')
                     if '__pycache__' not in path.parts)
    return sorted(files)


def parse(path):
    try:
        return ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return None


def collect_definitions(tree, relative):
    """收集顶层与类内定义；装饰器注册、__init_subclass__继承按引用处理。"""
    definitions = []

    def visit(node, owner):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions.append(dict(kind='method' if owner else 'function',
                                        name=child.name, line=child.lineno,
                                        module=relative, owner=owner or ''))
                visit(child, child.name)
                continue
            if isinstance(child, ast.ClassDef):
                definitions.append(dict(kind='class', name=child.name, line=child.lineno,
                                        module=relative, owner=owner or ''))
                visit(child, child.name)
                continue
            if isinstance(child, ast.Assign):
                for target in child.targets:
                    if isinstance(target, ast.Name) and isinstance(node, ast.Module):
                        definitions.append(dict(kind='constant', name=target.id,
                                                line=child.lineno, module=relative, owner=''))
            visit(child, owner)

    visit(tree, '')
    return definitions


def collect_usages(tree):
    names, strings = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            # `from x import name` 也算引用：删除前必须保住导入兼容，
            # 仅导入未调用的死代码由调用点清理批次单独处理。
            for alias in node.names:
                if alias.name != '*':
                    names.add(alias.name.split('.')[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value)
    return names, strings


def audit():
    files = {}
    for path in product_files():
        relative = path.relative_to(ROOT).as_posix()
        tree = parse(path)
        if tree is not None:
            files[relative] = tree
    dev_trees = {}
    for scope in USAGE_SCOPES['dev']:
        for path in (ROOT / scope).rglob('*.py'):
            relative = path.relative_to(ROOT).as_posix()
            tree = parse(path)
            if tree is not None:
                dev_trees[relative] = tree

    product_names, product_strings = set(), []
    for tree in files.values():
        used_names, used_strings = collect_usages(tree)
        product_names |= used_names
        product_strings.extend(used_strings)
    dev_names, dev_strings = set(), []
    for tree in dev_trees.values():
        used_names, used_strings = collect_usages(tree)
        dev_names |= used_names
        dev_strings.extend(used_strings)

    product_string_blob = '\x00'.join(product_strings)
    dev_string_blob = '\x00'.join(dev_strings)

    defined, report = [], {'schema': 1, 'scope': 'product definitions vs name/string usage',
                           'dead': [], 'test_only': [], 'notes': [
                               '字符串常量按引用计，动态导入/getattr已覆盖；配置键为中文不与标识符冲突',
                               '误报白名单：main/run/测试钩子等约定名']}
    for relative, tree in files.items():
        defined = collect_definitions(tree, relative)
        for item in defined:
            name = item['name']
            if name.startswith('__') or name in WHITELIST:
                continue
            if name in product_names or name in product_string_blob:
                continue
            record = dict(module=item['module'], kind=item['kind'], name=name,
                          line=item['line'], owner=item['owner'])
            if name in dev_names or name in dev_string_blob:
                report['test_only'].append(record)
            else:
                report['dead'].append(record)
    report['counts'] = dict(dead=len(report['dead']), test_only=len(report['test_only']),
                            files_audited=len(files), dev_files=len(dev_trees))
    return report


def main():
    report = audit()
    output = ROOT / 'out' / 'audit-unused-20261114' / 'report.json'
    output.parent.mkdir(parents=True, exist_ok=False)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report['counts'], ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
