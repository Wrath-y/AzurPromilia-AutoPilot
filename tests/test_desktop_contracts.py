"""P1 桌面辅助契约：不启动窗口、不请求管理员或真实输入；仅用临时目录。"""
from __future__ import annotations
import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import tempfile
import unittest
from unittest.mock import patch

from skibo import desktop
ROOT = Path(__file__).resolve().parents[1]


class DesktopContracts(unittest.TestCase):
    def test_source_roots_do_not_depend_on_cwd(self):
        with patch.object(desktop.sys, 'frozen', False, create=True):
            self.assertEqual(desktop.data_root(), ROOT)
            self.assertEqual(desktop.resource_root(), ROOT)

    def test_frozen_resources_and_user_data_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(desktop.sys, 'frozen', True, create=True), \
                 patch.object(desktop.sys, '_MEIPASS', str(root / '_internal'), create=True), \
                 patch.object(desktop.sys, 'executable', str(root / 'SPECIAL-Kibo-Scan.exe')):
                self.assertEqual(desktop.data_root(), root)
                self.assertEqual(desktop.resource_root(), root / '_internal')
                self.assertEqual(desktop.data_root(root / 'custom'), root / 'custom')

    def registry(self, version=None):
        def open_key(hive, path):
            if hive == 2 and 'WOW6432Node' in path and path.endswith(desktop.WEBVIEW2_GUID):
                return nullcontext('fake-key')
            raise FileNotFoundError()
        return SimpleNamespace(HKEY_CURRENT_USER=1, HKEY_LOCAL_MACHINE=2, OpenKey=open_key,
                               QueryValueEx=lambda *_: (version, None))

    def test_webview2_detects_evergreen_registry_version(self):
        with patch.object(desktop.sys, 'platform', 'win32'):
            self.assertEqual(desktop.webview2_version(self.registry('155.0.4283.62')), '155.0.4283.62')

    def test_webview2_missing_or_invalid_versions_fail_closed(self):
        with patch.object(desktop.sys, 'platform', 'win32'):
            for version in (None, '0.0.0.0', '', 'invalid'):
                with self.subTest(version=version):
                    self.assertIsNone(desktop.webview2_version(self.registry(version)))

    def test_launcher_never_changes_cwd_during_import(self):
        tree = ast.parse((ROOT / 'app_desktop.py').read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.If)):
                continue
            for call in ast.walk(node):
                self.assertFalse(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                                 and call.func.attr == 'chdir')

    def test_launcher_admin_guard_rejects_real_mode_without_relaunch(self):
        tree = ast.parse((ROOT / 'app_desktop.py').read_text(encoding='utf-8'))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        guard = next(node for node in main.body if isinstance(node, ast.If) and any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'is_admin'
            for call in ast.walk(node.test)))
        runtime = next(node for node in main.body if isinstance(node, ast.Assign) and any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == '_make_runtime'
            for call in ast.walk(node)))
        self.assertLess(guard.lineno, runtime.lineno)
        function = ast.FunctionDef(name='check_guard', args=ast.arguments(
            posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[guard, ast.Return(value=ast.Constant(value=0))], decorator_list=[])
        code = compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                       '<isolated admin guard>', 'exec')
        for real, admin, expected in ((True, False, 1), (True, True, 0), (False, False, 0)):
            with self.subTest(real=real, admin=admin):
                notices = []
                namespace = {'args': SimpleNamespace(real=real), 'is_admin': lambda: admin,
                             'notify_error': notices.append}
                exec(code, namespace)
                self.assertEqual(namespace['check_guard'](), expected)
                self.assertEqual(len(notices), int(expected == 1))

    def test_staging_copies_real_input_contract_and_excludes_retired_ui(self):
        from PIL import Image
        from tools import build_desktop as module
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'project'
            target = Path(directory) / 'staging'
            expected = set(module.REQUIRED_INPUTS) | {'src/core/ui/needed.py', 'viewer/data.py',
                'frontend/dist/assets/app.js', 'frontend/dist/apap.ico', 'frontend/dist/apap-icon.png',
                'assets/brand/apap.ico', 'assets/brand/apap-source.json'}
            for relative in expected | {'configs/user.json', 'assets/map/private.png',
                    'src/__pycache__/data.py', 'skibo/ui/demo.py', 'skibo/webui/demo.py'}:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'fixture')
            brand_paths = ('assets/brand/apap.ico', 'frontend/dist/apap.ico', 'frontend/dist/apap-icon.png')
            image = Image.new('RGBA', (256, 256), (32, 128, 96, 255))
            image.save(root / brand_paths[0], format='ICO',
                       sizes=[(size, size) for size in (16, 24, 32, 48, 64, 128, 256)])
            icon = (root / brand_paths[0]).read_bytes()
            self.assertEqual(icon[:4], b'\x00\x00\x01\x00')
            self.assertGreaterEqual(int.from_bytes(icon[4:6], 'little'), 6)
            (root / brand_paths[1]).write_bytes(icon)
            image.save(root / brand_paths[2], format='PNG')
            (root / 'release-policy.json').write_text(json.dumps({'files': []}), encoding='utf-8')
            provenance = {'redistribution': 'not_approved', 'files': [
                {'path': value.replace('frontend/dist/', 'frontend/public/'),
                 'sha256': hashlib.sha256((root / value).read_bytes()).hexdigest()}
                for value in brand_paths]}
            (root / 'assets/brand/apap-source.json').write_text(json.dumps(provenance), encoding='utf-8')
            self.assertTrue(module.resource_failures(root, brand_paths))
            self.assertEqual(module.resource_failures(root, brand_paths, local_brand=True), [])
            with patch.object(module, 'ROOT', root):
                with self.assertRaisesRegex(RuntimeError, '再分发未批准'):
                    module.stage_sources(target)
                self.assertFalse(target.exists())
                self.assertEqual(module.stage_sources(target, local_brand=True), len(expected))
                copied = {p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()}
                self.assertEqual(copied, expected)
                (root / 'frontend/dist/apap.ico').write_bytes(b'tampered')
                with self.assertRaisesRegex(RuntimeError, '来源/哈希不符'):
                    module.stage_sources(Path(directory) / 'bad', local_brand=True)

    def test_required_inputs_cover_current_startup_and_dependency_identity(self):
        from tools.build_desktop import REQUIRED_INPUTS, forbidden_payload
        for value in REQUIRED_INPUTS:
            self.assertTrue((ROOT / value).is_file(), value)
        self.assertTrue({'pyproject.toml', 'uv.lock', 'frontend/package-lock.json',
                         'skibo/desktop_network.py', 'skibo/desktop_clr.py',
                         'skibo/server/mock_runtime.py'} <= set(REQUIRED_INPUTS))
        for value in ('_internal/PySide6/QtCore.pyd', '_internal/shiboken6.abi3.dll',
                      '_internal/qtpy/__init__.py', '_internal/Qt6Core.dll',
                      'frontend/dist/assets/map/private.png', 'configs/user.json'):
            self.assertTrue(forbidden_payload(value), value)
        self.assertFalse(forbidden_payload('skibo/hud_render.py'))
        self.assertFalse(forbidden_payload('THIRD-PARTY/PySide6-LICENSE.txt'))

    def test_payload_rules_share_exact_staging_and_frozen_scope(self):
        from tools.build_desktop import PROGRAM_MAP_ASSETS, forbidden_payload
        permitted = (*sorted(PROGRAM_MAP_ASSETS), 'special_kibo_outputs/patrol_routes_baseline.json',
                     'LICENSES/python/certifi-2026.2.25/LICENSE',
                     'LICENSES/python/httpcore-1.0.9/licenses/LICENSE.md',
                     'LICENSES/python/httpx-0.28.1/licenses/LICENSE.md',
                     'THIRD-PARTY/PySide6-LICENSE.txt')
        banned = ('special_kibo_outputs/patrol_routes.json',
                  'special_kibo_outputs/other/patrol_routes_baseline.json',
                  'nested/special_kibo_outputs/patrol_routes_baseline.json',
                  'nested/LICENSES/httpx/__init__.py', 'LICENSES/Qt6Core.dll',
                  'configs/user.json', 'assets/map/private.json', 'models/model.onnx',
                  'PySide6/QtCore.pyd', 'httpx/__init__.py')
        for prefix in ('', '_internal/'):
            for relative in permitted:
                with self.subTest(relative=prefix + relative):
                    self.assertFalse(forbidden_payload(prefix + relative))
            for relative in banned:
                with self.subTest(relative=prefix + relative):
                    self.assertTrue(forbidden_payload(prefix + relative))
        for relative in ('_internal/_internal/LICENSES/httpx/LICENSE',
                         '_internal/nested/_internal/special_kibo_outputs/patrol_routes_baseline.json',
                         '../LICENSES/httpx/LICENSE', '/LICENSES/LICENSE', 'C:/LICENSES/LICENSE',
                         'LICENSES/../special_kibo_outputs/patrol_routes.json',
                         '_internal/_internal/assets/map/egg_icon_rgba.png',
                         '_internal/assets/map/../map/egg_icon_rgba.png',
                         '_internal/other/assets/map/egg_icon_rgba.png',
                         '_internal/assets/map/felis.png'):
            with self.subTest(relative=relative):
                self.assertTrue(forbidden_payload(relative))
        self.assertFalse(forbidden_payload('_internal\\special_kibo_outputs\\patrol_routes_baseline.json'))

    def test_spec_embeds_apap_icon_and_checks_input_contract(self):
        spec = (ROOT / 'packaging/desktop.spec').read_text(encoding='utf-8')
        self.assertIn("icon=str(root / 'assets/brand/apap.ico') if (root / 'assets/brand/apap.ico').is_file() else 'NONE'", spec)
        self.assertIn("contract['validate_stage']", spec)
        self.assertIn("name='Autopilot-AzurPromilia'", spec)
        self.assertEqual(spec.count('**common)'), 3)
        self.assertIn("name='APAP-实机', uac_admin=True", spec)


if __name__ == '__main__':
    unittest.main()
