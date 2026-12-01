"""合成瓦片/内存HTTP响应；禁止联网、大图读取和真实输入。"""
from copy import deepcopy
import hashlib
import io
import json
import shutil
import ssl
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, build_opener

from PIL import Image

from skibo.map_download import assemble, validate_recipe
from skibo.resource_setup import MAX_BYTES, ResourceSetup


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture(columns=2, rows=2, tile_size=8):
    files, payloads = [], {}
    with Image.new('RGB', (columns * tile_size, rows * tile_size)) as expected:
        for y in range(rows):
            for x in range(columns):
                with Image.new('RGB', (tile_size, tile_size)) as tile:
                    tile.putdata([((x * 61 + p * 3) % 256, (y * 73 + p * 7) % 256, (x + y + p * 11) % 256)
                                  for p in range(tile_size * tile_size)])
                    buffer = io.BytesIO()
                    tile.save(buffer, format='WEBP', lossless=True)
                    raw = buffer.getvalue()
                url = f'https://tiles.example/4/{x}_{y}.webp'
                payloads[url] = raw
                files.append(dict(x=x, y=y, url=url, size=len(raw), sha256=sha(raw)))
                with Image.open(io.BytesIO(raw)) as decoded:
                    with decoded.convert('RGB') as rgb:
                        expected.paste(rgb, (x * tile_size, y * tile_size))
        buffer = io.BytesIO()
        expected.save(buffer, format='PNG', compress_level=3)
        png, pixels = buffer.getvalue(), expected.tobytes()
    entry = dict(kind='tile_recipe', path='assets/map/felis.png', size=len(png), sha256=sha(png),
                 tiles=dict(width=columns * tile_size, height=rows * tile_size, tile_size=tile_size,
                            files=files, pixel_sha256=sha(pixels)))
    return entry, payloads, png


class MapDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'output.png'
        self.entry, self.payloads, self.png = fixture()

    def validate(self, entry=None):
        return validate_recipe(entry or self.entry, validate_url=lambda url: url, max_bytes=MAX_BYTES)

    def assemble(self, entry=None, fetch=None, check=None, phase=None):
        assemble(entry or self.entry, self.output,
                 fetch_tile=fetch or (lambda tile: self.payloads[tile['url']]),
                 check_cancel=check or (lambda: None), phase=phase or (lambda value: None))

    def test_rgb_exact_png_and_pixel_hash_with_shuffled_tiles(self):
        self.entry['tiles']['files'].reverse()
        phases = []
        self.validate()
        self.assemble(phase=phases.append)
        self.assertEqual(self.output.read_bytes(), self.png)
        self.assertEqual(phases, ['downloading', 'assembling', 'verifying'])
        with Image.open(self.output) as image:
            self.assertEqual((image.mode, image.size), ('RGB', (16, 16)))

    def test_full_256_tile_grid_uses_same_small_synthetic_contract(self):
        entry, payloads, png = fixture(16, 16, 2)
        self.validate(entry)
        self.assemble(entry, fetch=lambda tile: payloads[tile['url']])
        self.assertEqual(self.output.read_bytes(), png)

    def test_8192_recipe_can_be_validated_without_allocating_or_reading_large_image(self):
        entry, _, _ = fixture(16, 16, 2)
        entry['tiles'].update(width=8192, height=8192, tile_size=512)
        with patch('PIL.Image.new', side_effect=AssertionError('不得创建真实大图')):
            self.assertGreater(self.validate(entry), 0)

    def test_grid_source_digest_and_limits_rejected(self):
        mutations = [
            lambda t: t.update(width=0), lambda t: t.update(width=8193),
            lambda t: t.update(width=True), lambda t: t.update(width=17),
            lambda t: t.update(tile_size=0), lambda t: t.update(tile_size=513),
            lambda t: t.update(tile_size=True), lambda t: t.update(files=[]),
            lambda t: t['files'].pop(), lambda t: t['files'].append(deepcopy(t['files'][0])),
            lambda t: t['files'][0].update(x=-1), lambda t: t['files'][0].update(y=2),
            lambda t: t['files'][0].update(x=True),
            lambda t: t['files'][1].update(x=0, y=0),
            lambda t: t['files'][0].update(size=0), lambda t: t['files'][0].update(size=True),
            lambda t: t['files'][0].update(size=2 * 1024 * 1024 + 1),
            lambda t: t['files'][0].update(sha256='z' * 64),
            lambda t: t['files'][0].update(url=None),
            lambda t: t['files'][0].update(bundled_path='resources/bundles/a.webp'),
            lambda t: t.update(pixel_sha256='bad'),
        ]
        for mutate in mutations:
            entry = deepcopy(self.entry)
            mutate(entry['tiles'])
            with self.subTest(recipe=entry['tiles']), self.assertRaises(ValueError):
                self.validate(entry)
        entry = deepcopy(self.entry)
        entry['tiles'].update(width=17, height=1, tile_size=1, files=[{}] * 17)
        with self.assertRaises(ValueError): self.validate(entry)
        with self.assertRaises(ValueError):
            validate_recipe(self.entry, validate_url=lambda url: url, max_bytes=1)

    def test_size_and_hash_must_pass_before_webp_decode(self):
        for raw in (b'x', b'x' * self.entry['tiles']['files'][0]['size']):
            with self.subTest(size=len(raw)), patch('skibo.map_download._decode_tile',
                    side_effect=AssertionError('不可信瓦片不可解码')), self.assertRaisesRegex(ValueError, 'SHA256'):
                self.assemble(fetch=lambda tile: raw)
        self.assertFalse(self.output.exists())

    def test_valid_hash_does_not_bypass_riff_decode_or_dimensions(self):
        valid = self.payloads[self.entry['tiles']['files'][0]['url']]
        bad_decode = b'RIFF' + (32).to_bytes(4, 'little') + b'WEBP' + b'\0' * 28
        wrong_format = io.BytesIO()
        with Image.new('RGB', (8, 8)) as image: image.save(wrong_format, format='PNG')
        wrong_size = io.BytesIO()
        with Image.new('RGB', (7, 8)) as image: image.save(wrong_size, format='WEBP')
        for raw in (valid[:-1], valid + b'trailing', bad_decode, wrong_format.getvalue(), wrong_size.getvalue()):
            entry = deepcopy(self.entry)
            entry['tiles']['files'][0].update(size=len(raw), sha256=sha(raw))
            with self.subTest(size=len(raw)), self.assertRaises(ValueError):
                self.assemble(entry, fetch=lambda tile: raw)
            self.assertFalse(self.output.exists())

    def test_animation_rejected_even_if_hash_and_dimensions_match(self):
        buffer = io.BytesIO()
        with Image.new('RGB', (8, 8), 'red') as first, Image.new('RGB', (8, 8), 'blue') as second:
            first.save(buffer, format='WEBP', save_all=True, append_images=[second], duration=100, loop=0)
        raw = buffer.getvalue()
        entry = deepcopy(self.entry)
        entry['tiles']['files'][0].update(size=len(raw), sha256=sha(raw))
        with self.assertRaisesRegex(ValueError, '帧数'):
            self.assemble(entry, fetch=lambda tile: raw)

    def test_optional_pixels_do_not_replace_exact_png_identity(self):
        for changes in (dict(sha256='0' * 64), dict(size=len(self.png) - 1), dict(size=len(self.png) + 1)):
            entry = deepcopy(self.entry)
            entry.update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'Pillow/PNG'):
                self.assemble(entry)
            self.output.unlink(missing_ok=True)
        entry = deepcopy(self.entry)
        entry['tiles']['pixel_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, '像素SHA256'): self.assemble(entry)
        self.assertFalse(self.output.exists())
        del entry['tiles']['pixel_sha256']
        self.assemble(entry)
        self.assertEqual(self.output.read_bytes(), self.png)

    def test_cancel_before_download_and_during_png_encoding(self):
        with self.assertRaises(InterruptedError):
            self.assemble(check=lambda: (_ for _ in ()).throw(InterruptedError()))
        self.assertFalse(self.output.exists())
        encoding = False
        def phase(value):
            nonlocal encoding
            encoding = value == 'assembling'
        calls = 0
        def check():
            nonlocal calls
            if encoding:
                calls += 1
                if calls >= 2: raise InterruptedError()
        with self.assertRaises(InterruptedError): self.assemble(check=check, phase=phase)


class Response(io.BytesIO):
    def __init__(self, raw, url):
        super().__init__(raw)
        self.url = url

    def geturl(self):
        return self.url


class ResourceMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root, self.resources = self.base / 'data', self.base / 'program'
        self.root.mkdir()
        (self.resources / 'resources').mkdir(parents=True)
        self.entry, self.payloads, self.png = fixture()
        self.catalog = dict(schema=1, download_hosts=['tiles.example'], packages=[dict(
            id='felis', kind='map', version='v1', files=[self.entry])])
        self.requests = []
        self.open_patch = patch('urllib.request.OpenerDirector.open', side_effect=self.open)
        self.open_patch.start()
        self.addCleanup(self.open_patch.stop)
        self.dns_patch = patch('socket.getaddrinfo', return_value=[(2, 1, 6, '', ('8.8.8.8', 443))])
        self.dns = self.dns_patch.start()
        self.addCleanup(self.dns_patch.stop)

    def open(self, request, timeout):
        self.requests.append(request.full_url)
        return Response(self.payloads[request.full_url], request.full_url)

    def service(self):
        (self.resources / 'resources/setup-catalog.json').write_text(json.dumps(self.catalog), encoding='utf-8')
        service = ResourceSetup(self.root, self.resources, readonly=False)
        self.addCleanup(service.close)
        return service

    def run_service(self, service, ids=None):
        service.start(ids or ['felis'])
        service._thread.join(5.)
        self.assertFalse(service._thread.is_alive())
        self.assertEqual(list((self.root / 'resource_setup/staging').iterdir()), [])
        return service.status()

    def clear_cache(self):
        """持久瓦片缓存是预期行为；需要再次走网络的场景先清空受控缓存。"""
        shutil.rmtree(self.root / 'resource_setup/objects', ignore_errors=True)
        shutil.rmtree(self.root / 'resource_setup/archives', ignore_errors=True)

    def installed_without_cache(self):
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file()
                and not p.relative_to(self.root).as_posix().startswith('resource_setup/')]

    def test_recipe_available_status_no_network_or_write_then_exact_install(self):
        service = self.service()
        result = service.status()
        self.assertEqual(result['catalog_status'], 'ready')
        self.assertEqual([p['id'] for p in result['packages']], ['felis'])
        self.assertTrue(result['packages'][0]['available'])
        self.assertFalse(result['packages'][0]['installed'])
        self.assertEqual(self.requests, [])
        self.assertEqual(list(self.root.iterdir()), [])
        with self.assertRaises(ValueError): service.local_package_ids()
        result = self.run_service(service)
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual((self.root / self.entry['path']).read_bytes(), self.png)
        self.assertTrue(result['packages'][0]['installed'])
        self.assertEqual(result['packages'][0]['size'], len(self.png))
        total = sum(len(raw) for raw in self.payloads.values())
        self.assertEqual((result['progress']['bytes'], result['progress']['total']), (total, total))
        self.assertEqual(result['progress']['packages']['felis']['total'], total)
        self.assertEqual(result['progress']['packages']['felis']['phase'], 'completed')
        self.assertEqual(len(self.requests), 4)
        self.assertEqual(self.dns.call_count, 1)  # 公网结果缓存，实际连接由handler固定到已验证IP。
        self.assertEqual(self.installed_without_cache(), [self.entry['path']])
        self.assertTrue(all(p.startswith('resource_setup/objects/') for p in
                            (p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file())
                            if p not in [self.entry['path']]))

    def test_restart_checks_output_only_and_never_downloads_if_exact(self):
        first = self.service()
        self.assertEqual(self.run_service(first)['status'], 'completed')
        first.close()
        self.requests.clear()
        second = self.service()
        self.assertFalse(second.status()['packages'][0]['installed'])
        self.assertEqual(self.run_service(second)['status'], 'completed')
        self.assertEqual(self.requests, [])
        with patch.object(second, '_matches', side_effect=AssertionError('轮询不可hash')):
            self.assertTrue(second.status()['packages'][0]['installed'])
        (self.root / self.entry['path']).write_bytes(b'changed')
        self.assertFalse(second.status()['packages'][0]['installed'])

    def test_wrong_existing_output_never_downloaded_or_overwritten(self):
        destination = self.root / self.entry['path']
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b'keep')
        result = self.run_service(self.service())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(destination.read_bytes(), b'keep')
        self.assertEqual(self.requests, [])

    def test_recipe_only_allowed_for_map_png_and_cannot_mix_sources(self):
        for changes in (dict(kind='unknown'), dict(url='https://tiles.example/a'),
                        dict(bundled_path='resources/bundles/a'), dict(kind='file'),
                        dict(path='assets/images/a.png'), dict(path='assets/map/a.json')):
            original = deepcopy(self.entry)
            self.entry.update(changes)
            with self.subTest(changes=changes):
                self.assertEqual(self.service().status()['catalog_status'], 'invalid')
            self.entry.clear(); self.entry.update(original)
        self.catalog['packages'][0]['kind'] = 'icons'
        self.assertEqual(self.service().status()['catalog_status'], 'invalid')

    def test_tile_url_policy_used_in_catalog_initial_request_and_final_response(self):
        tile = self.entry['tiles']['files'][0]
        original = tile['url']
        for url in ('http://tiles.example/a', 'https://other.example/a', 'https://u:p@tiles.example/a',
                    'https://tiles.example:444/a', 'https://tiles.example/a#fragment', 'https://tiles.example/\na'):
            tile['url'] = url
            with self.subTest(url=url): self.assertEqual(self.service().status()['catalog_status'], 'invalid')
        tile['url'] = original
        service = self.service()
        self.dns.return_value = [(2, 1, 6, '', ('127.0.0.1', 443))]
        self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertEqual(self.requests, [])
        self.dns.return_value = [(2, 1, 6, '', ('8.8.8.8', 443))]
        with patch('urllib.request.OpenerDirector.open', side_effect=lambda request, timeout:
                   Response(self.payloads[request.full_url], 'https://other.example/a')):
            self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertFalse((self.root / self.entry['path']).exists())

    def test_redirect_handler_checks_each_target_and_preserves_proxy_handler(self):
        service = self.service()
        handlers = []
        def capture(*args):
            handlers.extend(args)
            return build_opener(*args)
        with patch('skibo.resource_setup.build_opener', side_effect=capture):
            self.assertEqual(self.run_service(service)['status'], 'completed')
        redirect = next(handler for handler in handlers if isinstance(handler, HTTPRedirectHandler))
        from urllib.request import ProxyHandler, Request
        self.assertEqual(next(handler for handler in handlers if isinstance(handler, ProxyHandler)).proxies, {})
        request = Request('https://tiles.example/a')
        for url in ('https://other.example/a', 'http://tiles.example/a'):
            with self.assertRaises(ValueError): redirect.redirect_request(request, None, 302, '', {}, url)
        self.dns.return_value = [(2, 1, 6, '', ('10.0.0.1', 443))]
        from skibo.resource_https import PublicDNS
        service._dns = PublicDNS(service._hosts)  # 模拟缓存到期后的下一次解析。
        with self.assertRaises(ValueError):
            redirect.redirect_request(request, None, 302, '', {}, 'https://tiles.example/b')

    def test_bad_tile_or_output_identity_leaves_no_installed_files(self):
        original = deepcopy(self.entry)
        for changes in (dict(size=self.entry['size'] + 1), dict(sha256='0' * 64)):
            self.entry.update(changes)
            result = self.run_service(self.service())
            self.assertEqual(result['status'], 'failed')
            self.assertIn('Pillow/PNG', result['error'])
            self.assertFalse((self.root / self.entry['path']).exists())
            self.entry.clear(); self.entry.update(deepcopy(original))
        url = self.entry['tiles']['files'][0]['url']
        for raw in (b'x', self.payloads[url] + b'x'):
            self.clear_cache()
            with patch('urllib.request.OpenerDirector.open', side_effect=lambda request, timeout: Response(raw, request.full_url)):
                self.assertEqual(self.run_service(self.service())['status'], 'failed')
            self.assertFalse((self.root / self.entry['path']).exists())

    def test_two_map_packages_and_legacy_bundled_entry_share_progress(self):
        second = deepcopy(self.entry)
        second['path'] = 'assets/map/sprout_valley.png'
        bundled = self.resources / 'resources/bundles/map.json'
        bundled.parent.mkdir()
        bundled.write_bytes(b'{}')
        self.catalog['packages'][0]['files'].append(dict(path='assets/map/felis.json', size=2,
            sha256=sha(b'{}'), bundled_path='resources/bundles/map.json'))
        self.catalog['packages'].append(dict(id='sprout_valley', version='v1', kind='map', files=[second]))
        service = self.service()
        self.assertEqual(len(service.status()['packages']), 2)
        result = self.run_service(service, ['felis', 'sprout_valley'])
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['progress']['bytes'], result['progress']['total'])
        self.assertTrue(all(p['installed'] for p in result['packages']))

    def test_cancel_and_mutex_during_assembly_then_retry(self):
        service = self.service()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        original = service._phase
        def delayed(package_id, phase):
            original(package_id, phase)
            if phase == 'assembling':
                entered.set()
                if not release.wait(3.): raise RuntimeError('测试等待超时')
        with patch.object(service, '_phase', side_effect=delayed):
            service.start(['felis'])
            self.assertTrue(entered.wait(2.))
            with self.assertRaises(ValueError): service.start(['felis'])
            self.assertEqual(service.cancel()['status'], 'cancelling')
            release.set(); service._thread.join(5.)
        self.assertEqual(service.status()['status'], 'idle')
        self.assertFalse((self.root / self.entry['path']).exists())
        self.assertEqual(list((self.root / 'resource_setup/staging').iterdir()), [])
        self.assertEqual(self.run_service(service)['status'], 'completed')

    def test_late_cancel_and_display_failure_keep_committed_map(self):
        service = self.service()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def register_display(*_):
            entered.set()
            if not release.wait(3.):
                return
            raise RuntimeError('显示回调失败不应撤回资源安装')

        service.on_map_installed = register_display
        service.start(['felis'])
        try:
            self.assertTrue(entered.wait(2.))
            self.assertEqual(service.status()['status'], 'completed')
            self.assertEqual(service.cancel()['status'], 'completed')
        finally:
            release.set()
            service._thread.join(5.)
        self.assertFalse(service._thread.is_alive())
        self.assertEqual(service.status()['status'], 'completed')
        self.assertTrue(service.status()['packages'][0]['installed'])
        self.assertEqual((self.root / self.entry['path']).read_bytes(), self.png)

    def test_busy_during_download_cancels_without_install(self):
        service = self.service()
        busy = False
        service.is_busy = lambda: busy
        original = service._fetch_tile
        def fetch(*args):
            nonlocal busy
            raw = original(*args)
            busy = True
            return raw
        with patch.object(service, '_fetch_tile', side_effect=fetch):
            self.assertEqual(self.run_service(service)['status'], 'idle')
        self.assertFalse((self.root / self.entry['path']).exists())

    def two_outputs(self):
        second = deepcopy(self.entry)
        second['path'] = 'assets/map/sprout_valley.png'
        self.catalog['packages'][0]['files'].append(second)
        return second

    def test_install_failure_rolls_back_new_files_not_preexisting_files(self):
        second = self.two_outputs()
        service = self.service()
        import os
        original = os.link
        calls = 0
        def link(source, destination):
            nonlocal calls
            calls += 1
            if calls == 2: raise OSError('合成硬链接失败')
            original(source, destination)
        with patch('skibo.resource_setup.os.link', side_effect=link):
            self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertFalse((self.root / self.entry['path']).exists())
        self.assertFalse((self.root / second['path']).exists())
        self.assertFalse(service.status()['packages'][0]['installed'])
        existing = self.root / self.entry['path']
        existing.write_bytes(self.png)
        with patch('skibo.resource_setup.os.link', side_effect=OSError('合成硬链接失败')):
            self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertEqual(existing.read_bytes(), self.png)

    def test_install_race_and_cancel_after_link_preserve_nooverwrite_and_rollback(self):
        service = self.service()
        destination = self.root / self.entry['path']
        def raced(source, target):
            Path(target).write_bytes(b'keep')
            raise FileExistsError('合成并发创建')
        with patch('skibo.resource_setup.os.link', side_effect=raced):
            self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertEqual(destination.read_bytes(), b'keep')
        destination.unlink()
        import os
        original = os.link
        def cancelled(source, target):
            original(source, target)
            service._cancel.set()
        with patch('skibo.resource_setup.os.link', side_effect=cancelled):
            self.assertEqual(self.run_service(service)['status'], 'idle')
        self.assertFalse(destination.exists())

    def test_rollback_never_unlinks_replacement_created_after_install(self):
        self.two_outputs()
        service = self.service()
        import os
        original = os.link
        first = self.root / self.entry['path']
        calls = 0
        def replaced(source, target):
            nonlocal calls
            calls += 1
            if calls == 2:
                first.unlink()
                first.write_bytes(b'new user content')
                raise OSError('合成第二次安装失败')
            original(source, target)
        with patch('skibo.resource_setup.os.link', side_effect=replaced):
            self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertEqual(first.read_bytes(), b'new user content')
        self.assertFalse(service.status()['packages'][0]['installed'])

    def test_cancel_during_download_cleans_and_can_retry(self):
        service = self.service()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        payloads = self.payloads
        class Blocked(Response):
            def read(inner, size=-1):
                entered.set()
                if not release.wait(3.): raise RuntimeError('测试等待超时')
                return super().read(size)
        with patch('urllib.request.OpenerDirector.open', side_effect=lambda request, timeout:
                   Blocked(payloads[request.full_url], request.full_url)):
            service.start(['felis'])
            self.assertTrue(entered.wait(2.))
            self.assertEqual(service.cancel()['status'], 'cancelling')
            release.set(); service._thread.join(5.)
        self.assertEqual(service.status()['status'], 'idle')
        self.assertFalse((self.root / self.entry['path']).exists())
        self.assertEqual(list((self.root / 'resource_setup/staging').iterdir()), [])
        self.assertEqual(self.run_service(service)['status'], 'completed')

    def test_source_metadata_path_is_not_an_install_target(self):
        self.entry['tiles']['files'][0]['path'] = '../not-an-installed-file.webp'
        service = self.service()
        self.assertEqual(self.run_service(service)['status'], 'completed')
        self.assertEqual(self.installed_without_cache(), [self.entry['path']])
        self.assertFalse((self.base / 'not-an-installed-file.webp').exists())

    def test_transient_network_retry_success_counts_only_successful_tile(self):
        service = self.service()
        tile = self.entry['tiles']['files'][0]
        raw = self.payloads[tile['url']]
        cases = [OSError('private/path?token=secret'), URLError(TimeoutError('secret')), TimeoutError('secret')]
        for failure in cases:
            self.clear_cache()
            calls = 0
            class Partial(Response):
                def read(inner, size=-1):
                    nonlocal calls
                    calls += 1
                    if calls == 1: return super().read(7)
                    raise failure
            def opened(request, timeout):
                self.assertEqual(timeout, 15)
                if not calls: return Partial(raw, request.full_url)
                return Response(self.payloads[request.full_url], request.full_url)
            with self.subTest(kind=type(failure).__name__), \
                    patch('urllib.request.OpenerDirector.open', side_effect=opened) as network, \
                    patch.object(service._cancel, 'wait', return_value=False) as wait:
                result = self.run_service(service)
            self.assertEqual(result['status'], 'completed', result['error'])
            self.assertEqual(network.call_count, 5)
            wait.assert_called_once_with(1)
            self.assertEqual(result['progress']['bytes'], result['progress']['total'])
            self.assertEqual(result['progress']['packages']['felis']['bytes'], result['progress']['total'])
            self.assertEqual(result['progress']['tiles_completed'], 4)
            self.assertIsNone(result['progress'].get('tile'))  # 完成后不再保留瞬时瓦片位置。
            (self.root / self.entry['path']).unlink()
            self.requests.clear()

    def test_retryable_http_statuses_then_success_and_response_closed(self):
        service = self.service()
        for code in (429, 500, 502, 503, 504):
            self.clear_cache()
            error = HTTPError('https://tiles.example/a?token=secret', code, 'secret', {}, io.BytesIO(b'error'))
            count = 0
            def opened(request, timeout):
                nonlocal count
                count += 1
                if count == 1: raise error
                return self.open(request, timeout)
            with self.subTest(code=code), patch('urllib.request.OpenerDirector.open', side_effect=opened), \
                    patch.object(service._cancel, 'wait', return_value=False) as wait:
                result = self.run_service(service)
            self.assertEqual(result['status'], 'completed', result['error'])
            self.assertTrue(error.fp.closed)
            wait.assert_called_once_with(1)
            self.assertEqual(result['progress']['bytes'], result['progress']['total'])
            (self.root / self.entry['path']).unlink()

    def test_retry_exhausted_timeout_and_http_have_safe_detail_and_exact_attempt_limit(self):
        service = self.service()
        for failure, expected in ((TimeoutError('C:/private?token=secret'), 'TimeoutError'),
                                  (URLError(TimeoutError('secret')), 'TimeoutError'),
                                  (HTTPError('https://tiles.example/?token=secret', 503, 'secret', {}, None), 'HTTP 503')):
            self.clear_cache()
            with self.subTest(kind=expected), \
                    patch('urllib.request.OpenerDirector.open', side_effect=failure) as network, \
                    patch.object(service._cancel, 'wait', return_value=False) as wait:
                result = self.run_service(service)
            self.assertEqual(result['status'], 'failed')
            self.assertIn(expected, result['error'])
            self.assertNotIn('secret', result['error'])
            self.assertNotIn('private', result['error'])
            self.assertNotIn('https', result['error'])
            self.assertEqual(network.call_count, 3)
            self.assertEqual([call.args[0] for call in wait.call_args_list], [1, 2])
            self.assertTrue(all(call.kwargs['timeout'] == 15 for call in network.call_args_list))
            self.assertEqual(result['progress']['bytes'], 0)
            self.assertFalse((self.root / self.entry['path']).exists())

    def test_explicit_tls_disconnects_retry_with_safe_cause_then_succeed(self):
        service = self.service()
        for failure in (ssl.SSLEOFError('secret/path'), ssl.SSLZeroReturnError('secret/path'),
                        URLError(ssl.SSLEOFError('secret/path')), URLError(ssl.SSLZeroReturnError('secret/path'))):
            self.clear_cache()
            count = 0
            def opened(request, timeout):
                nonlocal count
                count += 1
                if count == 1: raise failure
                return self.open(request, timeout)
            causes = []
            def waiting(timeout):
                tile = service.status()['progress']['tile']
                if tile.get('cause'):
                    causes.append(tile['cause'])
                return False
            with self.subTest(kind=type(failure).__name__), \
                    patch('urllib.request.OpenerDirector.open', side_effect=opened) as network, \
                    patch.object(service._cancel, 'wait', side_effect=waiting) as wait:
                result = self.run_service(service)
            self.assertEqual(result['status'], 'completed', result['error'])
            self.assertEqual(network.call_count, 5)
            wait.assert_called_once_with(1)
            self.assertTrue(causes)
            self.assertTrue(all('TLS连接中断' in cause and '证书' not in cause and 'secret' not in cause
                                for cause in causes), causes)
            self.assertEqual(result['progress']['bytes'], result['progress']['total'])
            (self.root / self.entry['path']).unlink()

    def test_tls_disconnect_exhausted_three_attempts_reports_actual_type(self):
        service = self.service()
        for failure in (ssl.SSLEOFError('secret'), ssl.SSLZeroReturnError('secret')):
            with self.subTest(kind=type(failure).__name__), \
                    patch('urllib.request.OpenerDirector.open', side_effect=failure) as network, \
                    patch.object(service._cancel, 'wait', return_value=False) as wait:
                result = self.run_service(service)
            self.assertEqual(result['status'], 'failed')
            self.assertIn('TLS连接中断(' + type(failure).__name__ + ')', result['error'])
            self.assertNotIn('证书', result['error'])
            self.assertNotIn('secret', result['error'])
            self.assertEqual(network.call_count, 3)
            self.assertEqual([call.args[0] for call in wait.call_args_list], [1, 2])
            self.assertEqual(result['progress']['tile'], dict(x=0, y=0, index=1, attempt=3, cause=result['error']))
            self.assertEqual(result['progress']['packages']['felis']['tile'], result['progress']['tile'])
            self.assertEqual(result['progress']['bytes'], 0)

    def test_generic_tls_safe_reason_and_certificate_failures_never_retry(self):
        service = self.service()
        protocol = ssl.SSLError('secret/path')
        protocol.reason = 'WRONG_VERSION_NUMBER'
        unknown = ssl.SSLError('secret/path')
        unknown.reason = 'secret/path?token=secret'
        for failure, expected in ((protocol, 'reason=WRONG_VERSION_NUMBER'), (URLError(protocol), 'reason=WRONG_VERSION_NUMBER'),
                                  (unknown, 'reason=OTHER'), (ssl.SSLError('secret'), 'reason=OTHER'),
                                  (ssl.SSLCertVerificationError('secret'), 'TLS证书验证失败'),
                                  (ssl.CertificateError('secret'), 'TLS证书验证失败')):
            with self.subTest(expected=expected), \
                    patch('urllib.request.OpenerDirector.open', side_effect=failure) as network, \
                    patch.object(service._cancel, 'wait', side_effect=AssertionError('不得重试证书或协议错误')):
                result = self.run_service(service)
            self.assertEqual(result['status'], 'failed')
            self.assertIn(expected, result['error'])
            self.assertNotIn('secret', result['error'])
            self.assertEqual(network.call_count, 1)
            self.assertEqual(result['progress']['tile']['cause'], result['error'])
            self.assertEqual(result['progress']['bytes'], 0)

    def test_cert_policy_and_permanent_http_errors_never_retry(self):
        service = self.service()
        failures = [ssl.SSLCertVerificationError('secret'), URLError(ssl.SSLCertVerificationError('secret')),
                    ssl.SSLError('secret'), ValueError('资源地址不能指向本机或内网'),
                    URLError(ValueError('策略失败')),
                    HTTPError('https://tiles.example/?token=secret', 403, 'secret', {}, None),
                    HTTPError('https://tiles.example/?token=secret', 404, 'secret', {}, None),
                    HTTPError('https://tiles.example/?token=secret', 501, 'secret', {}, None)]
        for failure in failures:
            with self.subTest(kind=type(failure).__name__), \
                    patch('urllib.request.OpenerDirector.open', side_effect=failure) as network, \
                    patch.object(service._cancel, 'wait', side_effect=AssertionError('不得重试')):
                result = self.run_service(service)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(network.call_count, 1)
            self.assertNotIn('secret', result['error'])
            self.assertEqual(result['progress']['bytes'], 0)

    def test_hash_size_webp_and_private_dns_failures_never_retry(self):
        service = self.service()
        tile = self.entry['tiles']['files'][0]
        raw = self.payloads[tile['url']]
        for bad in (raw + b'x', raw[:-1], b'x' * len(raw)):
            with self.subTest(size=len(bad)), patch('urllib.request.OpenerDirector.open',
                    side_effect=lambda request, timeout: Response(bad, request.full_url)) as network, \
                    patch.object(service._cancel, 'wait', side_effect=AssertionError('校验不得重试')):
                result = self.run_service(service)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(network.call_count, 1)
            self.assertEqual(result['progress']['bytes'], 0)
        bad = b'RIFF' + (32).to_bytes(4, 'little') + b'WEBP' + b'\0' * 28
        tile.update(size=len(bad), sha256=sha(bad))
        service = self.service()
        with patch('urllib.request.OpenerDirector.open', side_effect=lambda request, timeout:
                   Response(bad, request.full_url)) as network, \
                patch.object(service._cancel, 'wait', side_effect=AssertionError('解码不得重试')):
            self.assertEqual(self.run_service(service)['status'], 'failed')
        self.assertEqual(network.call_count, 1)
        service = self.service()
        self.dns.return_value = [(2, 1, 6, '', ('127.0.0.1', 443))]
        with patch.object(service._cancel, 'wait', side_effect=AssertionError('内网不得重试')):
            self.assertEqual(self.run_service(service)['status'], 'failed')

    def test_cancel_backoff_is_immediate_no_second_attempt_and_can_retry(self):
        service = self.service()
        entered = threading.Event()
        original = service._cancel.wait
        def waiting(timeout):
            entered.set()
            return original(timeout)
        with patch('urllib.request.OpenerDirector.open', side_effect=TimeoutError('secret')) as network, \
                patch.object(service._cancel, 'wait', side_effect=waiting):
            service.start(['felis'])
            self.assertTrue(entered.wait(2.))
            service.cancel()
            service._thread.join(.5)
        self.assertFalse(service._thread.is_alive())
        self.assertEqual(service.status()['status'], 'idle')
        self.assertEqual(network.call_count, 1)
        self.assertEqual(service.status()['progress']['bytes'], 0)
        self.assertFalse((self.root / self.entry['path']).exists())
        self.assertEqual(self.run_service(service)['status'], 'completed')

    def test_total_output_and_source_limits_keep_original_max_bytes(self):
        self.entry['size'] = MAX_BYTES
        second = deepcopy(self.entry)
        second['path'] = 'assets/map/sprout_valley.png'
        self.catalog['packages'][0]['files'].append(second)
        self.assertEqual(self.service().status()['catalog_status'], 'invalid')
        self.entry['size'], second['size'] = 1, 1
        self.entry['tiles'].update(width=8192, height=8192, tile_size=512,
            files=[dict(x=x, y=y, url=f'https://tiles.example/{x}_{y}', size=2 * 1024 * 1024, sha256='0' * 64)
                   for y in range(16) for x in range(16)])
        second['tiles'] = deepcopy(self.entry['tiles'])
        third = deepcopy(second)
        third['path'] = 'assets/map/third.png'
        self.catalog['packages'][0]['files'].append(third)
        self.assertEqual(self.service().status()['catalog_status'], 'invalid')


if __name__ == '__main__':
    unittest.main()
