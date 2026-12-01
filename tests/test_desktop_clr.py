"""桌面CLR缓存与显式浏览器合同；假运行时、不创建窗口/引擎/网络。"""
import ast
import base64
import hashlib
from importlib.metadata import PackagePath
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock,patch

from skibo import desktop_clr

ROOT=Path(__file__).resolve().parents[1]


def installed_components(root):
    """临时安装文件及对应RECORD，内容不执行。"""
    source=root/'installed'
    distributions={}
    for package,relative in desktop_clr._RUNTIME_FILES:
        path=source/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        data=('fixture '+relative).encode('utf-8')
        path.write_bytes(data)
        entry=PackagePath(relative)
        entry.hash=SimpleNamespace(mode='sha256',
            value=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('='))
        entry.size=len(data)
        distribution=distributions.setdefault(package,SimpleNamespace(
            files=[],version='fixture-1',locate_file=lambda item:source/str(item)))
        distribution.files.append(entry)
    return source,distributions


def desktop_args(root,*,browser=False):
    return SimpleNamespace(smoke_test=False,real=False,browser=browser,serve_only=False,
        smoke_case='basic',smoke_result=None,probe_logging=False,probe_task=False,
        probe_ocr=False,preflight_output=None,preflight=False,data_root=root,
        ocr_model_dir=None,dev=False,port=12345,token='test-only',debug=False)


class DesktopClrTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(desktop_clr,'_prepared',None))

    def test_original_runtime_success_loads_only_winforms(self):
        runtime=SimpleNamespace(load=Mock(),get_runtime_info=lambda:SimpleNamespace(kind='.NET Framework'))
        clr=SimpleNamespace(AddReference=Mock())
        with patch.object(desktop_clr.sys,'platform','win32'),patch.dict(sys.modules,{'pythonnet':runtime,'clr':clr}):
            self.assertEqual(desktop_clr.prepare_desktop_clr(),{'backend':'.NET Framework'})
        runtime.load.assert_called_once_with()
        clr.AddReference.assert_called_once_with('System.Windows.Forms')

    def test_failed_runtime_remains_explicit_without_trust_override(self):
        runtime=SimpleNamespace(load=Mock(side_effect=RuntimeError('0x80131515 blocked')),set_runtime=Mock())
        clr=SimpleNamespace(AddReference=Mock())
        with patch.object(desktop_clr.sys,'platform','win32'),patch.dict(sys.modules,{'pythonnet':runtime,'clr':clr}):
            with self.assertRaisesRegex(desktop_clr.DesktopRuntimeError,'显式使用浏览器备用入口'):
                desktop_clr.prepare_desktop_clr()
        runtime.set_runtime.assert_not_called()
        clr.AddReference.assert_not_called()
        self.assertIsNone(desktop_clr._prepared)

    def test_bad_record_rejected_before_cache_creation(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            source,distributions=installed_components(root)
            entry=distributions['pythonnet'].files[0]
            original=(source/str(entry)).read_bytes()
            entry.hash.value=base64.urlsafe_b64encode(bytes(32)).decode().rstrip('=')
            with patch.object(desktop_clr.importlib.metadata,'distribution',side_effect=distributions.__getitem__), \
                    patch.dict(os.environ,{'LOCALAPPDATA':str(root/'local')}):
                with self.assertRaisesRegex(desktop_clr.DesktopRuntimeError,'与安装清单不符'):
                    desktop_clr._prepare_local_cache()
            self.assertFalse((root/'local').exists())
            self.assertEqual((source/str(entry)).read_bytes(),original)

    def test_changed_cache_is_rejected_without_overwriting(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            source,distributions=installed_components(root)
            with patch.object(desktop_clr.importlib.metadata,'distribution',side_effect=distributions.__getitem__), \
                    patch.dict(os.environ,{'LOCALAPPDATA':str(root/'local')}):
                cache=desktop_clr._prepare_local_cache()
                self.assertEqual(desktop_clr._prepare_local_cache(),cache)
                self.assertEqual(len(cache.name), 24)
                target=cache/'webview/lib/Microsoft.Web.WebView2.Core.dll'
                original=target.read_bytes()
                changed=b'X'*len(original)
                target.write_bytes(changed)
                with self.assertRaisesRegex(desktop_clr.DesktopRuntimeError,'缓存校验失败'):
                    desktop_clr._prepare_local_cache()
                self.assertEqual(target.read_bytes(),changed)
                self.assertEqual((source/target.relative_to(cache)).read_bytes(),original)
                self.assertEqual(list(cache.parent.iterdir()),[cache])

    def test_launcher_cache_is_separate_from_redirected_desktop_profile(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            _,distributions=installed_components(root)
            profile=root/'data/desktop-profile/local'
            local=root/'user-local'
            with patch.object(desktop_clr.importlib.metadata,'distribution',side_effect=distributions.__getitem__), \
                    patch.dict(os.environ,{'LOCALAPPDATA':str(profile),'SKIBO_NATIVE_LOCALAPPDATA':str(local)}):
                cache=desktop_clr._prepare_local_cache()
                self.assertEqual(cache.parent,local/'APAP/native-runtime')
                self.assertFalse(profile.exists())
                for invalid in ('', 'relative', '//server/share'):
                    with self.subTest(invalid=invalid), patch.dict(os.environ,{'SKIBO_NATIVE_LOCALAPPDATA':invalid}):
                        with self.assertRaisesRegex(desktop_clr.DesktopRuntimeError,'本机用户组件缓存目录'):
                            desktop_clr._prepare_local_cache()
                self.assertFalse(profile.exists())

    def test_cached_runtime_initializes_only_once(self):
        runtime=SimpleNamespace(load=Mock(),get_runtime_info=lambda:SimpleNamespace(kind='.NET Framework'))
        clr=SimpleNamespace(AddReference=Mock())
        def load_package(_cache):
            sys.modules.update(pythonnet=runtime,clr=clr)
            return runtime
        with TemporaryDirectory() as directory:
            cache=Path(directory)
            with patch.object(desktop_clr.sys,'platform','win32'), \
                    patch.object(desktop_clr.sys,'frozen',False,create=True),patch.dict(sys.modules), \
                    patch.object(desktop_clr,'_prepare_local_cache',return_value=cache) as prepare, \
                    patch.object(desktop_clr,'_load_cached_pythonnet',side_effect=load_package) as load:
                sys.modules.pop('pythonnet',None)
                sys.modules.pop('clr',None)
                first=desktop_clr.prepare_desktop_clr()
                references=list(clr.AddReference.call_args_list)
                second=desktop_clr.prepare_desktop_clr()
                self.assertEqual(first,{'backend':'.NET Framework','component_cache':str(cache)})
                self.assertEqual(second,first)
                self.assertIsNot(second,first)
                self.assertEqual(clr.AddReference.call_args_list,references)
            prepare.assert_called_once_with()
            load.assert_called_once_with(cache)
            runtime.load.assert_called_once_with('netfx')
            self.assertEqual([call.args[0] for call in references],[
                'System.Windows.Forms',
                str(cache/'webview/lib/Microsoft.Web.WebView2.Core.dll'),
                str(cache/'webview/lib/Microsoft.Web.WebView2.WinForms.dll')])

    def test_frozen_runtime_uses_pinned_manifest_not_install_record(self):
        runtime=SimpleNamespace(load=Mock(),get_runtime_info=lambda:SimpleNamespace(kind='.NET Framework'))
        clr=SimpleNamespace(AddReference=Mock())
        components=[('fixture',b'bytes','a'*64,'frozen')]
        def load_package(_cache):
            sys.modules.update(pythonnet=runtime,clr=clr)
            return runtime
        with TemporaryDirectory() as directory:
            cache=Path(directory)
            with patch.object(desktop_clr.sys,'platform','win32'), \
                    patch.object(desktop_clr.sys,'frozen',True,create=True),patch.dict(sys.modules), \
                    patch.object(desktop_clr.importlib.metadata,'distribution',side_effect=AssertionError('冻结包不读RECORD')) as metadata, \
                    patch.object(desktop_clr,'_frozen_components',return_value=components), \
                    patch.object(desktop_clr,'_prepare_local_cache',return_value=cache) as prepare, \
                    patch.object(desktop_clr,'_load_cached_pythonnet',side_effect=load_package):
                sys.modules.pop('pythonnet',None)
                sys.modules.pop('clr',None)
                self.assertEqual(desktop_clr.prepare_desktop_clr()['backend'],'.NET Framework')
            prepare.assert_called_once_with(components)
        metadata.assert_not_called()
        runtime.load.assert_called_once_with('netfx')
        self.assertEqual(clr.AddReference.call_count,3)

    def test_explicit_browser_runs_mock_and_shuts_down_without_native_window(self):
        import app_desktop as entry
        with TemporaryDirectory() as directory:
            root=Path(directory)
            dist=root/'dist';dist.mkdir();(dist/'index.html').write_text('fixture')
            args=desktop_args(root,browser=True)
            runtime=Mock()
            server=SimpleNamespace(should_exit=False,_kibo_thread=Mock())
            hud=Mock();host=Mock(return_value=Mock(start=Mock(return_value=hud)))
            before=Path.cwd()
            try:
                with patch.object(entry,'_parse_args',return_value=args), \
                        patch.object(entry,'DIST',dist),patch.object(entry,'webview2_version',return_value=None) as webview2, \
                        patch('skibo.desktop_clr.prepare_desktop_clr',side_effect=desktop_clr.DesktopRuntimeError('blocked')) as prepare, \
                        patch.object(entry,'notify_error') as notify, \
                        patch.object(entry,'_make_runtime',return_value=(runtime,True)) as make, \
                        patch.object(entry,'_start_server',return_value=server), \
                        patch('skibo.server.app.create_app',return_value=SimpleNamespace(state=SimpleNamespace(api=Mock()))), \
                        patch('skibo.hud_host.HudHost',host), \
                        patch('webbrowser.open',return_value=False) as browser, \
                        patch.object(entry.time,'sleep',side_effect=KeyboardInterrupt), \
                        patch.dict(sys.modules,{'webview':None}):
                    self.assertEqual(entry.main(),0)
                webview2.assert_not_called()
                prepare.assert_not_called()
                notify.assert_not_called()
                make.assert_called_once_with(False,root)
                browser.assert_called_once_with('http://127.0.0.1:12345/?t=test-only',new=2)
                runtime.boot_async.assert_called_once()
                runtime.start.assert_not_called()
                runtime.shutdown.assert_called_once()
                hud.close.assert_called_once()
                self.assertTrue(server.should_exit)
                server._kibo_thread.join.assert_called_once_with(3)
            finally:
                os.chdir(before)

    def assert_native_failure(self,*,webview2_version,message):
        import app_desktop as entry
        with TemporaryDirectory() as directory:
            root=Path(directory)
            dist=root/'dist';dist.mkdir();(dist/'index.html').write_text('fixture')
            before=Path.cwd()
            try:
                with patch.object(entry,'_parse_args',return_value=desktop_args(root)), \
                        patch.object(entry,'DIST',dist),patch.object(entry,'webview2_version',return_value=webview2_version), \
                        patch('skibo.desktop_clr.prepare_desktop_clr',side_effect=desktop_clr.DesktopRuntimeError('blocked')) as prepare, \
                        patch.object(entry,'notify_error') as notify, \
                        patch.object(entry,'_make_runtime',side_effect=AssertionError('原生失败不得启动引擎')) as make, \
                        patch.object(entry,'_start_server') as server, \
                        patch('webbrowser.open') as browser,patch.dict(sys.modules,{'webview':None}):
                    self.assertEqual(entry.main(),1)
                notify.assert_called_once()
                self.assertIn(message,notify.call_args.args[0])
                make.assert_not_called()
                server.assert_not_called()
                browser.assert_not_called()
                if webview2_version:
                    prepare.assert_called_once_with()
                else:
                    prepare.assert_not_called()
            finally:
                os.chdir(before)

    def test_missing_webview2_reports_error_without_browser_fallback(self):
        self.assert_native_failure(webview2_version=None,message='WebView2')

    def test_failed_clr_reports_error_without_browser_fallback(self):
        self.assert_native_failure(webview2_version='1',message='blocked')

    def test_launcher_checks_clr_before_runtime_and_server(self):
        source=(ROOT/'app_desktop.py').read_text(encoding='utf-8')
        main=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        calls={}
        for node in ast.walk(main):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                calls.setdefault(node.func.id,[]).append(node.lineno)
        self.assertLess(min(calls['prepare_desktop_clr']),min(calls['_make_runtime']))
        self.assertLess(min(calls['prepare_desktop_clr']),min(calls['_start_server']))
        self.assertIn('if args.serve_only or use_browser:',source)
        self.assertIn('args.smoke_test and (args.real or args.browser)',source)


if __name__=='__main__':unittest.main()
