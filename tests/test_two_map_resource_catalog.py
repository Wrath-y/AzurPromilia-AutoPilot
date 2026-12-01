"""校验发布配方，并用小瓦片与内存HTTPS响应验证两图安装；不下载或读取真实地图。"""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from skibo.resource_setup import ResourceSetup
from tests.test_map_archive import Response, zip_bytes
from tests.test_map_download import fixture, sha


REPO = Path(__file__).resolve().parents[1]
CATALOG = Path('resources/setup-catalog.json')
TILE_HOST = 'ap-tiles.csxylic.com'
ARCHIVE_BASE = ('https://github.com/xeKapw/Autopilot-AzurPromilia/releases/download/'
                'map-resources-v1/apap-map-')
# 大小和SHA256是独立固定的发布身份，不从被测清单计算。
PINS = {
    'map-felis': ('felis', '101000', 77444690,
                  '1ad56a5794130c507f1fb130bef639c9714d69e42e0fa96999a24a4da12d540b',
                  9381212, '7231cdceadc3484d1c26d24b396ec4897fa9a1bcb7c6b29ace8ea538d8678162'),
    'map-sprout-valley': ('sprout_valley', '100000', 77864083,
                         '6ca421be2bda517be05fef9638bc88d1a4782028409fb14334f16f5c4f062074',
                         9573876, '402388ab542b8e3b8bc3a649777c59cea37f4670a45433635095ed3d5eecbbae'),
}


def production_catalog():
    return json.loads((REPO / CATALOG).read_text(encoding='utf-8'))


def archive_url(map_name):
    return f'{ARCHIVE_BASE}{map_name}-tiles-20261114-v1.zip'


class TwoMapCatalogTests(unittest.TestCase):
    def test_fixed_production_recipes_load_without_network_or_maps(self):
        catalog = production_catalog()
        self.assertEqual(catalog['schema'], 1)
        self.assertCountEqual([package['id'] for package in catalog['packages']], PINS.keys())
        hosts = set(catalog['download_hosts'])
        self.assertIn(TILE_HOST, hosts)
        self.assertLessEqual(hosts, {TILE_HOST, 'github.com'})
        grid = {(x, y) for y in range(16) for x in range(16)}
        for package in catalog['packages']:
            with self.subTest(package=package['id']):
                name, source, size, digest, archive_size, archive_digest = PINS[package['id']]
                self.assertEqual(package['kind'], 'map')
                entry, = package['files']
                self.assertEqual((entry['kind'], entry['path'], entry['size'], entry['sha256']),
                                 ('tile_recipe', f'assets/map/{name}.png', size, digest))
                recipe = entry['tiles']
                self.assertEqual((recipe['width'], recipe['height'], recipe['tile_size']), (8192, 8192, 512))
                self.assertCountEqual([(tile['x'], tile['y']) for tile in recipe['files']], grid)
                for tile in recipe['files']:
                    x, y = tile['x'], tile['y']
                    # 完整地址匹配也排除了查询、片段、凭据、端口及未批准的主机。
                    self.assertEqual(tile['url'], f'https://{TILE_HOST}/{source}/4/{x}_{y}.webp')
                if 'archive' in recipe:
                    archive = recipe['archive']
                    self.assertEqual((archive['size'], archive['sha256']), (archive_size, archive_digest))
                    self.assertTrue(archive.keys() <= {'size', 'sha256', 'urls'})
                    urls = archive.get('urls', [])
                    self.assertIn(urls, ([], [archive_url(name)]))
                    if urls:
                        self.assertIn('github.com', hosts)

        with TemporaryDirectory() as temp, \
                patch('socket.getaddrinfo', side_effect=AssertionError('清单检查不得解析DNS')), \
                patch('urllib.request.OpenerDirector.open', side_effect=AssertionError('清单检查不得联网')):
            root = Path(temp)
            service = ResourceSetup(root, REPO)
            self.addCleanup(service.close)
            status = service.status()
            self.assertEqual(status['catalog_status'], 'ready')
            self.assertCountEqual([package['id'] for package in status['packages']], PINS.keys())
            self.assertTrue(all(p['available'] and not p['installed'] for p in status['packages']))
            self.assertEqual(list(root.iterdir()), [])


class TwoMapFallbackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root = base / 'data'
        self.root.mkdir()
        catalog_path = base / 'program' / CATALOG
        catalog_path.parent.mkdir(parents=True)
        catalog = production_catalog()
        # 独立构造归档候选；正式清单即使停用归档也能覆盖拒绝回退。
        catalog['download_hosts'] = [TILE_HOST, 'github.com']
        self.pngs, self.payloads, self.archives, self.denials = {}, {}, {}, {}
        self.requests = []
        for package in catalog['packages']:
            name = PINS[package['id']][0]
            real_entry, = package['files']
            real_urls = {(tile['x'], tile['y']): tile['url'] for tile in real_entry['tiles']['files']}
            # 保留正式包ID、目标路径和对应坐标的URL；用不同大小的小图替换真实字节。
            tile_size = 4 if name == 'felis' else 6
            entry, payloads, png = fixture(tile_size=tile_size)
            entry['path'] = real_entry['path']
            for tile in entry['tiles']['files']:
                raw = payloads[tile['url']]
                tile['url'] = real_urls[tile['x'], tile['y']]
                self.payloads[tile['url']] = raw
            url = archive_url(name)
            raw = zip_bytes(entry, self.payloads)
            entry['tiles']['archive'] = dict(size=len(raw), sha256=sha(raw), urls=[url])
            self.archives[url] = raw
            self.denials[url] = 404 if name == 'felis' else 403
            self.pngs[entry['path']] = png
            package['files'] = [entry]
        catalog_path.write_text(json.dumps(catalog), encoding='utf-8')
        for fake in (patch('socket.getaddrinfo', return_value=[(2, 1, 6, '', ('8.8.8.8', 443))]),
                     patch('urllib.request.OpenerDirector.open', side_effect=self.open)):
            fake.start()
            self.addCleanup(fake.stop)
        self.service = ResourceSetup(self.root, catalog_path.parents[1], readonly=False)
        self.addCleanup(self.service.close)

    def open(self, request, timeout):
        url = request.full_url
        self.requests.append(request)
        if url in self.denials:
            raise HTTPError(url, self.denials[url], '匿名附件不可用', {}, io.BytesIO(b'denied'))
        return Response(self.payloads[url], url=url)

    def finish(self):
        self.service._thread.join(5)
        self.assertFalse(self.service._thread.is_alive())
        self.assertEqual(list((self.root / 'resource_setup/staging').iterdir()), [])
        return self.service.status()

    def run_setup(self):
        self.service.start(list(PINS))
        return self.finish()

    def assert_installed(self, status):
        self.assertEqual(status['status'], 'completed', status['error'])
        self.assertTrue(all(package['installed'] for package in status['packages']))
        self.assertEqual({p.relative_to(self.root).as_posix() for p in (self.root / 'assets').rglob('*')
                          if p.is_file()}, self.pngs.keys())
        for path, png in self.pngs.items():
            self.assertEqual((self.root / path).read_bytes(), png)

    def test_anonymous_archive_denials_fall_back_to_both_exact_pngs(self):
        status = self.run_setup()
        self.assert_installed(status)
        urls = [request.full_url for request in self.requests]
        self.assertCountEqual(urls, [*self.archives, *self.payloads])
        for name, source, *_ in PINS.values():
            first_tile = min(urls.index(url) for url in self.payloads if f'/{source}/4/' in url)
            self.assertLess(urls.index(archive_url(name)), first_tile)
        for request in self.requests:
            self.assertEqual(request.get_method(), 'GET')
            self.assertFalse({'authorization', 'proxy-authorization', 'cookie'} &
                             {key.lower() for key, _ in request.header_items()})
        progress = status['progress']
        expected_bytes = sum(map(len, self.payloads.values()))
        self.assertEqual((progress['bytes'], progress['total'], progress['network_bytes']), (expected_bytes,) * 3)
        self.assertEqual(progress['tiles_completed'], len(self.payloads))
        self.assertEqual(list((self.root / 'resource_setup/archives').iterdir()), [])

    def test_fallback_rechecks_corrupt_cache_and_rejects_bad_replacement(self):
        self.assert_installed(self.run_setup())
        for path in self.pngs:
            (self.root / path).unlink()
        url, raw = next(iter(self.payloads.items()))
        cached_tile = self.root / 'resource_setup/objects' / f'{sha(raw)}.webp'
        corrupt = bytes([raw[0] ^ 1]) + raw[1:]
        cached_tile.write_bytes(corrupt)
        self.requests.clear()
        self.payloads[url] = corrupt
        failed = self.run_setup()
        self.assertEqual(failed['status'], 'failed')
        self.assertIn('SHA256', failed['error'])
        self.assertCountEqual([request.full_url for request in self.requests], [*self.archives, url])
        self.assertFalse(cached_tile.exists())
        self.assertFalse(any((self.root / path).exists() for path in self.pngs))

        self.requests.clear()
        self.payloads[url] = raw
        status = self.run_setup()
        self.assert_installed(status)
        self.assertCountEqual([request.full_url for request in self.requests], [*self.archives, url])
        self.assertEqual(status['progress']['tiles_cached'], len(self.payloads) - 1)
        self.assertEqual(cached_tile.read_bytes(), raw)

    def test_cancel_during_archive_attempt_does_not_trigger_tile_fallback(self):
        def cancel_at_open(request, timeout):
            self.requests.append(request)
            self.service.cancel()
            url = request.full_url
            return Response(self.archives[url], url=url)

        with patch('urllib.request.OpenerDirector.open', side_effect=cancel_at_open):
            status = self.run_setup()
        self.assertEqual(status['status'], 'idle', status['error'])
        self.assertEqual(status['progress']['tiles_completed'], 0)
        self.assertEqual(len(self.requests), 1)
        self.assertIn(self.requests[0].full_url, self.archives)
        self.assertFalse(any((self.root / path).exists() for path in self.pngs))
