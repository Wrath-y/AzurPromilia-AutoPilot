"""无边框控制与瓦片准备：假窗口/合成图，绝不连接真实游戏。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock,patch
from PIL import Image
from skibo.desktop_chrome import DesktopChrome
from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from skibo.signals import Signal
from tools.desktop_fixture import seed_fixture,snapshot_tree
from tools.prepare_live_test import prepare


class HostEvent(Signal):
    def __iadd__(self,callback):
        self.connect(callback)
        return self


class WindowChromeContracts(unittest.TestCase):
    def setUp(self):
        self.window=SimpleNamespace(events=SimpleNamespace(maximized=HostEvent('maximized'),restored=HostEvent('restored')),
                                    minimize=Mock(),maximize=Mock(),restore=Mock(),destroy=Mock())
        self.chrome=DesktopChrome(self.window)

    def test_minimize_and_close_call_host_not_engine(self):
        self.chrome.command('minimize');self.window.minimize.assert_called_once()
        self.chrome.command('close');self.window.destroy.assert_called_once()

    def test_maximize_toggle_tracks_native_restore(self):
        self.chrome.command('maximize');self.window.maximize.assert_called_once()
        self.window.events.maximized.emit()
        self.chrome.command('maximize');self.window.restore.assert_called_once()
        self.window.events.restored.emit();self.assertFalse(self.chrome.maximized)

    def test_maximize_toggles_without_host_events(self):
        # 无边框窗口可能不派发 maximized/restored：按钮再次点击仍须还原。
        self.assertEqual(self.chrome.command('maximize'),{'ok':True,'maximized':True})
        self.assertEqual(self.chrome.command('maximize'),{'ok':True,'maximized':False})
        self.window.maximize.assert_called_once();self.window.restore.assert_called_once()
        self.assertEqual(self.chrome.state(),{'ok':True,'maximized':False})

    def test_unknown_action_is_rejected(self):
        with self.assertRaises(ValueError):self.chrome.command('execute')
        self.window.destroy.assert_not_called()

    def test_browser_api_cannot_claim_native_control_success(self):
        with TemporaryDirectory() as directory:
            api=Api(MockRuntime(),Path(directory),readonly=True)
            self.assertFalse(api.window_command('close')['ok'])
            self.assertFalse(api.window_state()['ok'])
            api.desktop_chrome=self.chrome
            self.assertTrue(api.window_command('minimize')['ok'])
            self.assertEqual(api.window_state(),{'ok':True,'maximized':False})

    def test_host_uses_frameless_without_dragging_map(self):
        text=(Path(__file__).resolve().parents[1]/'app_desktop.py').read_text(encoding='utf-8')
        self.assertIn('frameless=True, easy_drag=False',text)
        self.assertIn('app.state.api.desktop_chrome = DesktopChrome(window)',text)

    def test_prepare_builds_native_resolution_lossless_tiles_in_new_root_only(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.mkdir()
            seed_fixture(source,'清晰瓦片',21)
            image=Image.new('RGB',(1024,1024),(12,77,131));image.putpixel((600,700),(231,42,19))
            image.save(source/'assets/map/island.png')
            Image.new('RGB',(512,512),(55,66,77)).save(source/'assets/map/island_display.png')
            before=snapshot_tree(source)
            with patch('tools.prepare_live_test.inspect_setup',return_value={'offline_prerequisites_ok':False}),patch('tools.prepare_live_test.default_model_dir',return_value=None):
                result=prepare(source,root/'target',resources=source)
            self.assertEqual(snapshot_tree(source),before)
            self.assertEqual(result['tiles'][0]['source_px'],[1024,1024])
            self.assertEqual(result['tiles'][0]['max_z'],1)
            self.assertEqual(result['tiles'][0]['format'],'png')
            tile=Image.open(root/'target/cache/map_tiles/island/1/1_1.png')
            self.assertEqual(tile.getpixel((600-512,700-512)),(231,42,19))
            self.assertFalse((source/'cache/map_tiles').exists())
            api=Api(MockRuntime(),root/'target',readonly=True)
            index=api._tile_index('island')
            self.assertIsNotNone(index)
            self.assertTrue(index.available())
