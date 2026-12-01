"""离线首次准备只写临时资源与首次配置，不创建游戏通道。"""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from skibo.desktop_setup import prepare_local_resources


class DesktopSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / 'data'
        self.root.mkdir()
        self.resources = self.base / 'resources'
        self.entries = []
        self.catalog = dict(schema=1, download_hosts=[], packages=[dict(
            id='local', version='v1', label='本机资源', kind='map', required=True, files=self.entries)])
        self.catalog_path = self.resources / 'resources/setup-catalog.json'
        self.add_map('felis', '弗利斯城邦')
        self.add_resource('local-ocr/det/det.onnx', b'det')
        self.add_resource('local-ocr/rec/rec.onnx', b'rec')
        self.add_resource('local-ocr/ppocrv5_dict.txt', b'dictionary')
        self.catalog_path.write_text(json.dumps(self.catalog), encoding='utf-8')
        self.enterContext(patch('skibo.live_setup.inspect_setup', return_value={
            'offline_prerequisites_ok': True, 'checks': [], 'no_game_io': True}))
        self.config = self.root / 'configs/SpecialKiboScanTask.json'

    def add_resource(self, name, raw):
        source = 'resources/bundles/' + name
        target = self.resources / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        self.entries.append(dict(path=name, size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), bundled_path=source))

    def add_map(self, mid, name, *, corrupt=False):
        from PIL import Image

        self.add_resource(f'assets/map/{mid}.json', json.dumps({
            'name': name, 'world_size': [100, 100], 'base_image': f'{mid}.png',
            'boundary': [[-50, -50], [50, -50], [50, 50], [-50, 50]],
        }).encode('utf-8'))
        image = io.BytesIO()
        Image.new('RGB', (8, 8)).save(image, format='PNG')
        self.add_resource(f'assets/map/{mid}.png', b'not an image' if corrupt else image.getvalue())

    def test_first_prepare_installs_and_creates_minimal_config(self):
        result = prepare_local_resources(self.root, self.resources)
        self.assertTrue(result['ok'], result)
        self.assertTrue(result['config_created'])
        self.assertEqual(json.loads(self.config.read_text(encoding='utf-8')), {'地图': '弗利斯城邦'})
        self.assertFalse((self.root / 'special_kibo_outputs/patrol_routes.json').exists())
        original = self.config.read_bytes()
        again = prepare_local_resources(self.root, self.resources)
        self.assertTrue(again['ok'], again)
        self.assertFalse(again['config_created'])
        self.assertEqual(self.config.read_bytes(), original)

    def test_both_maps_create_sprout_minimal_config(self):
        self.add_map('sprout_valley', '新芽山谷')
        self.catalog_path.write_text(json.dumps(self.catalog), encoding='utf-8')
        result = prepare_local_resources(self.root, self.resources)
        self.assertTrue(result['ok'], result)
        self.assertTrue(result['config_created'])
        self.assertEqual(result['selected_map'], '新芽山谷')
        self.assertEqual(json.loads(self.config.read_text(encoding='utf-8')), {'地图': '新芽山谷'})

    def test_corrupt_sprout_is_not_persisted(self):
        self.add_map('sprout_valley', '新芽山谷', corrupt=True)
        self.catalog_path.write_text(json.dumps(self.catalog), encoding='utf-8')
        result = prepare_local_resources(self.root, self.resources)
        self.assertTrue(result['ok'], result)
        self.assertTrue(result['config_created'])
        self.assertEqual(json.loads(self.config.read_text(encoding='utf-8')), {'地图': '弗利斯城邦'})

    def test_existing_config_is_unchanged(self):
        self.add_map('sprout_valley', '新芽山谷')
        self.catalog_path.write_text(json.dumps(self.catalog), encoding='utf-8')
        self.config.parent.mkdir()
        raw = '{"地图":"弗利斯城邦", "用户自定义":42}'.encode('utf-8')
        self.config.write_bytes(raw)
        result = prepare_local_resources(self.root, self.resources)
        self.assertTrue(result['ok'], result)
        self.assertFalse(result['config_created'])
        self.assertEqual(result['selected_map'], '弗利斯城邦')
        self.assertEqual(self.config.read_bytes(), raw)

    def test_invalid_config_refused_before_resource_writes(self):
        self.config.parent.mkdir()
        for raw in (b'{broken', b'[]', b'{}'):
            self.config.write_bytes(raw)
            result = prepare_local_resources(self.root, self.resources)
            self.assertFalse(result['ok'])
            self.assertEqual(self.config.read_bytes(), raw)
            self.assertFalse((self.root / 'assets').exists())

    def test_hash_failure_does_not_create_config(self):
        source = self.resources / self.catalog['packages'][0]['files'][0]['bundled_path']
        source.write_bytes(b'tampered')
        result = prepare_local_resources(self.root, self.resources)
        self.assertFalse(result['ok'])
        self.assertFalse(self.config.exists())
        self.assertFalse((self.root / 'assets/map/felis.json').exists())

    def test_remote_catalog_refused_without_network(self):
        self.catalog['download_hosts'] = ['example.com']
        entry = self.catalog['packages'][0]['files'][0]
        entry.pop('bundled_path')
        entry['url'] = 'https://example.com/map'
        self.catalog_path.write_text(json.dumps(self.catalog), encoding='utf-8')
        result = prepare_local_resources(self.root, self.resources)
        self.assertFalse(result['ok'])
        self.assertIn('本地资源', result['error'])
        self.assertFalse(self.config.exists())

    def test_path_escape_refused_without_writes(self):
        self.catalog['packages'][0]['files'][0]['path'] = '../outside.json'
        self.catalog_path.write_text(json.dumps(self.catalog), encoding='utf-8')
        self.assertFalse(prepare_local_resources(self.root, self.resources)['ok'])
        self.assertFalse((self.base / 'outside.json').exists())

    def test_launcher_dispatches_setup_before_runtime(self):
        import app_desktop as entry
        from types import SimpleNamespace
        args = SimpleNamespace(smoke_test=False, real=False, browser=False, serve_only=False,
            smoke_case='basic', smoke_result=None, probe_logging=False, probe_task=False,
            probe_ocr=False, preflight_output=None, preflight=False, data_root=self.root,
            prepare_local_resources=True, setup_result=self.root/'result.json', dev=False)
        with patch.object(entry, '_parse_args', return_value=args), \
                patch.object(entry, '_make_runtime', side_effect=AssertionError('禁止引擎')), \
                patch.object(entry, '_start_server', side_effect=AssertionError('禁止服务')), \
                patch('skibo.desktop_setup.prepare_local_resources', return_value={'ok': True}) as prepare:
            self.assertEqual(entry.main(), 0)
        prepare.assert_called_once_with(self.root, entry.ROOT)
        self.assertTrue(json.loads((self.root/'result.json').read_text(encoding='utf-8'))['ok'])


if __name__ == '__main__':
    unittest.main()
