"""合成小瓦片/内存HTTP归档；不联网、不读真实地图、不发游戏输入。"""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import ssl
import stat
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import warnings
import zipfile

from skibo.map_archive import (ArchiveUnavailable, ATTEMPTS_PER_URL, archive_source,
                               download_archive, validate_archive)
from skibo.map_download import assemble
from tests.test_map_download import fixture, sha


URL = 'https://release.example/map.zip'
MIRROR = 'https://mirror.example/map.zip'


def zip_bytes(entry, payloads, *, names=None, method=zipfile.ZIP_STORED, mode=None):
    buffer = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buffer, 'w') as archive:
        warnings.simplefilter('ignore', UserWarning)
        for index, tile in enumerate(entry['tiles']['files']):
            info = zipfile.ZipInfo((names or {}).get(index, f"tiles/{tile['x']}_{tile['y']}.webp"),
                                   (1980, 1, 1, 0, 0, 0))
            info.compress_type = method
            if mode is not None:
                info.create_system = 3
                info.external_attr = mode << 16
            archive.writestr(info, payloads[tile['url']])
    return buffer.getvalue()


class Response(io.BytesIO):
    def __init__(self, raw, *, url=URL, status=200, headers=None, fail_after=None):
        super().__init__(raw)
        self.url, self.status = url, status
        self.headers = {} if headers is None else headers
        self.fail_after = fail_after

    def geturl(self):
        return self.url

    def read(self, size=-1):
        if self.fail_after is not None:
            if self.tell() >= self.fail_after:
                raise TimeoutError('https://secret.example/private?token=secret')
            size = min(size, self.fail_after - self.tell())
        return super().read(size)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'test.zip'
        self.entry, self.payloads, self.png = fixture()
        self.raw = zip_bytes(self.entry, self.payloads)
        self.identity = dict(size=len(self.raw), sha256=sha(self.raw), urls=[URL])

    def source(self, raw=None, entry=None):
        self.path.write_bytes(self.raw if raw is None else raw)
        return archive_source(entry or self.entry, self.path)

    def test_optional_archive_shape_local_urls_and_caller_validation(self):
        self.assertEqual(validate_archive({}, validate_url=lambda url: None, max_bytes=1), 0)
        seen = []
        self.assertEqual(validate_archive({'archive': self.identity}, validate_url=seen.append,
                                         max_bytes=len(self.raw)), len(self.raw))
        self.assertEqual(seen, [URL])
        for urls in ([], [URL, MIRROR]):
            identity = dict(self.identity, urls=urls)
            self.assertEqual(validate_archive({'archive': identity}, validate_url=lambda url: None,
                                             max_bytes=len(self.raw)), len(self.raw))
        for changes in (dict(size=True), dict(size=0), dict(size=len(self.raw) + 1), dict(sha256='z' * 64),
                        dict(urls=None), dict(urls=URL), dict(urls=[URL] * 2), dict(urls=['']),
                        dict(url=URL), dict(bundled_path='x'), dict(urls=list(map(str, range(9))))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_archive({'archive': dict(self.identity, **changes)}, validate_url=lambda url: None,
                                 max_bytes=len(self.raw))
        with self.assertRaisesRegex(ValueError, 'caller'):
            validate_archive({'archive': self.identity}, validate_url=lambda url: (_ for _ in ()).throw(
                ValueError('caller policy')), max_bytes=len(self.raw))

    def test_safe_archive_reuses_exact_assemble_and_never_extracts(self):
        self.entry['tiles']['archive'] = self.identity
        with patch.object(zipfile.ZipFile, 'extractall', side_effect=AssertionError('禁止解包')), self.source() as fetch:
            output = self.root / 'image.png'
            assemble(self.entry, output, fetch_tile=fetch, check_cancel=lambda: None, phase=lambda phase: None)
        self.assertEqual(output.read_bytes(), self.png)
        self.assertFalse((self.root / 'tiles').exists())

    def test_full_256_grid_small_tiles(self):
        entry, payloads, _ = fixture(16, 16, 2)
        with self.source(zip_bytes(entry, payloads), entry) as fetch:
            for tile in entry['tiles']['files']:
                self.assertEqual(fetch(tile), payloads[tile['url']])

    def test_exact_member_names_only_no_paths_duplicates_dirs_or_extras(self):
        # 反斜杠与NUL成员在zipfile读取路径即被规范化/截断，且按对象读取、从不解包，
        # 无法构造出可到达校验的该类条目；其余路径变体在此处全部拒绝。
        for name in ('../escape.webp', '/tiles/0_0.webp', 'tiles/../0_0.webp',
                     'tiles/0_0.webp:stream', 'tiles/0_0.webp/', 'Tiles/0_0.webp', 'manifest.json',
                     'tiles/1_0.webp'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                with self.source(zip_bytes(self.entry, self.payloads, names={0: name})):
                    pass
        buffer = io.BytesIO(self.raw)
        with zipfile.ZipFile(buffer, 'a') as archive:
            archive.writestr('source.json', b'{}')
        with self.assertRaises(ValueError):
            with self.source(buffer.getvalue()):
                pass

    def test_links_special_modes_compression_encryption_and_bomb_rejected(self):
        for mode in (stat.S_IFLNK | 0o777, stat.S_IFDIR | 0o755, stat.S_IFIFO | 0o600):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                with self.source(zip_bytes(self.entry, self.payloads, mode=mode)):
                    pass
        with self.assertRaises(ValueError):
            with self.source(zip_bytes(self.entry, self.payloads, method=zipfile.ZIP_DEFLATED)):
                pass
        for bits in (1, 8, 64):
            raw = bytearray(self.raw)
            struct.pack_into('<H', raw, 6, bits)
            central = raw.index(b'PK\x01\x02')
            struct.pack_into('<H', raw, central + 8, bits)
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                with self.source(raw):
                    pass
        raw = bytearray(self.raw)
        central = raw.index(b'PK\x01\x02')
        struct.pack_into('<L', raw, central + 24, 2 ** 31)
        with self.assertRaises(ValueError):
            with self.source(raw):
                pass

    def test_local_headers_overlap_extra_data_and_truncated_central_rejected(self):
        cases = [self.raw[:-1], self.raw + b'x', b'prefix' + self.raw]
        raw = bytearray(self.raw)
        raw[30] ^= 1
        cases.append(raw)
        raw = bytearray(self.raw)
        central = raw.index(b'PK\x01\x02')
        struct.pack_into('<L', raw, central + 42, 1)
        cases.append(raw)
        raw = bytearray(self.raw)
        struct.pack_into('<L', raw, len(raw) - 10, 2 ** 31)
        cases.append(raw)
        for raw in cases:
            with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                with self.source(raw):
                    pass

    def test_identity_crc_tile_hash_and_foreign_tile_checked(self):
        entry = deepcopy(self.entry)
        entry['tiles']['archive'] = dict(self.identity, sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            with self.source(entry=entry):
                pass
        raw = bytearray(self.raw)
        raw[30 + len('tiles/0_0.webp')] ^= 1
        with self.source(raw) as fetch, self.assertRaises(ValueError):
            fetch(self.entry['tiles']['files'][0])
        with self.source() as fetch:
            tile = dict(self.entry['tiles']['files'][0], sha256='0' * 64)
            with self.assertRaises(ValueError):
                fetch(tile)
        entry = deepcopy(self.entry)
        entry['tiles']['files'][0]['sha256'] = '0' * 64
        with self.source(entry=entry) as fetch, self.assertRaisesRegex(ValueError, 'SHA256'):
            fetch(entry['tiles']['files'][0])

    def test_cancel_while_hashing_indexing_and_fetching(self):
        self.path.write_bytes(self.raw)
        def cancelled():
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            with archive_source(self.entry, self.path, check_cancel=cancelled):
                pass
        calls = 0
        def check():
            nonlocal calls
            calls += 1
            if calls > 5:
                raise InterruptedError()
        with archive_source(self.entry, self.path, check_cancel=check) as fetch, self.assertRaises(InterruptedError):
            fetch(self.entry['tiles']['files'][0])


class ArchiveDownloadTests(ArchiveTests):
    # 不继承并重复执行结构测试；下面只保留本类专用测试。
    def download(self, opened, *, identity=None, check=None, progress=None, validate=None):
        return download_archive(identity or self.identity, self.root / 'cache', open_url=opened,
                                validate_url=validate or (lambda url: None),
                                check_cancel=check or (lambda: None), progress=progress or (lambda done, total: None))

    def cache_paths(self):
        cache = self.root / 'cache'
        cache.mkdir(exist_ok=True)
        return cache / (self.identity['sha256'] + '.part'), cache / (self.identity['sha256'] + '.resume.json')

    def seed(self, raw, etag='"v1"', url=URL):
        part, metadata = self.cache_paths()
        part.write_bytes(raw)
        metadata.write_text(json.dumps(dict(source=sha(url.encode()), final=sha(url.encode()), etag=etag)), encoding='utf-8')
        return part

    def test_download_cache_verified_and_absolute_progress(self):
        events, calls, validated = [], [], []
        def opened(url, headers):
            calls.append((url, headers))
            return Response(self.raw, headers={'Content-Length': str(len(self.raw)), 'ETag': '"v1"'})
        path = self.download(opened, progress=lambda *args: events.append(args), validate=validated.append)
        self.assertEqual(path.read_bytes(), self.raw)
        self.assertEqual(events[-1], (len(self.raw), len(self.raw)))
        self.assertTrue(all(0 <= done <= total == len(self.raw) for done, total in events))
        self.assertEqual(calls, [(URL, {'Accept-Encoding': 'identity'})])
        self.assertGreaterEqual(validated.count(URL), 3)
        self.assertEqual(self.download(lambda *args: self.fail('缓存不联网')), path)
        path.write_bytes(b'x' * len(self.raw))
        self.assertEqual(self.download(opened).read_bytes(), self.raw)

    def test_empty_urls_unavailable_and_policy_errors_not_swallowed(self):
        with self.assertRaises(ArchiveUnavailable):
            self.download(lambda *args: self.fail('无URL不能联网'), identity=dict(self.identity, urls=[]))
        def invalid(url):
            raise ValueError('policy denied')
        with self.assertRaisesRegex(ValueError, 'policy denied'):
            self.download(lambda *args: self.fail('无效URL不能联网'), validate=invalid)
        def opened(url, headers):
            return Response(self.raw, url='https://evil.example/a')
        with self.assertRaisesRegex(ValueError, 'final policy'):
            self.download(opened, validate=lambda url: invalid(url) if False else
                          ((_ for _ in ()).throw(ValueError('final policy')) if 'evil' in url else None))

    def test_strong_etag_resume_after_partial_timeout_same_url_only(self):
        calls, events, responses = [], [], []
        prefix = 17
        def opened(url, headers):
            calls.append((url, headers))
            if len(calls) == 1:
                result = Response(self.raw, headers={'ETag': '"v1"'}, fail_after=prefix)
            else:
                self.assertEqual(headers['Range'], f'bytes={prefix}-')
                self.assertEqual(headers['If-Range'], '"v1"')
                result = Response(self.raw[prefix:], status=206, headers={
                    'ETag': '"v1"', 'Content-Range': f'bytes {prefix}-{len(self.raw)-1}/{len(self.raw)}',
                    'Content-Length': str(len(self.raw)-prefix)})
            responses.append(result)
            return result
        self.assertEqual(self.download(opened, progress=lambda *args: events.append(args)).read_bytes(), self.raw)
        self.assertEqual(len(calls), 2)
        self.assertIn((prefix, len(self.raw)), events)
        self.assertTrue(all(response.closed for response in responses))

    def test_200_on_range_truncates_and_does_not_append(self):
        prefix = 20
        self.seed(self.raw[:prefix])
        def opened(url, headers):
            self.assertEqual(headers['Range'], f'bytes={prefix}-')
            return Response(self.raw, headers={'ETag': '"v2"'})
        events = []
        self.assertEqual(self.download(opened, progress=lambda *args: events.append(args)).read_bytes(), self.raw)
        self.assertIn((0, len(self.raw)), events)

    def test_weak_or_missing_etag_never_resumes(self):
        for etag in ('W/"v1"', None, 'v1', '"bad\n"'):
            self.seed(self.raw[:19], etag=etag)
            def opened(url, headers):
                self.assertNotIn('Range', headers)
                self.assertNotIn('If-Range', headers)
                return Response(self.raw)
            path = self.download(opened)
            self.assertEqual(path.read_bytes(), self.raw)
            path.unlink()

    def test_wrong_content_range_etag_total_or_redirect_forces_clean_full_retry(self):
        for changes in (dict(ETag='"other"'), dict(ETag='W/"v1"'),
                        {'Content-Range': f'bytes 18-{len(self.raw)-1}/{len(self.raw)}'},
                        {'Content-Range': f'bytes 19-{len(self.raw)-1}/*'},
                        {'Content-Length': str(len(self.raw))}, {'url': MIRROR}):
            self.seed(self.raw[:19])
            calls = []
            def opened(url, headers):
                calls.append(headers)
                if len(calls) == 1:
                    h = {'ETag': '"v1"', 'Content-Range': f'bytes 19-{len(self.raw)-1}/{len(self.raw)}'}
                    h.update({k: v for k, v in changes.items() if k != 'url'})
                    return Response(self.raw[19:], status=206, headers=h, url=changes.get('url', URL))
                self.assertNotIn('Range', headers)
                return Response(self.raw)
            with self.subTest(changes=changes):
                path = self.download(opened)
                self.assertEqual(path.read_bytes(), self.raw)
                self.assertEqual(len(calls), 2)
                path.unlink()

    def test_switch_candidate_clears_previous_etag_and_prefix(self):
        self.seed(self.raw[:19])
        calls = []
        def opened(url, headers):
            calls.append((url, headers))
            if url == URL:
                raise HTTPError(url, 404, 'secret', {}, io.BytesIO(b'error'))
            self.assertNotIn('Range', headers)
            self.assertNotIn('If-Range', headers)
            return Response(self.raw, url=MIRROR, headers={'ETag': '"mirror"'})
        self.assertEqual(self.download(opened, identity=dict(self.identity, urls=[URL, MIRROR])).read_bytes(), self.raw)
        self.assertEqual([url for url, _ in calls], [URL, MIRROR])

    def test_416_only_complete_correct_hash_accepted_otherwise_clean_redownload(self):
        self.seed(self.raw)
        self.assertEqual(self.download(lambda *args: self.fail('完整hash直接复用')).read_bytes(), self.raw)
        (self.root / 'cache' / (self.identity['sha256'] + '.zip')).unlink()
        for as_error in (False, True):
            part = self.seed(b'x' * len(self.raw))
            calls = []
            def opened(url, headers):
                calls.append(headers)
                if len(calls) == 1:
                    if as_error:
                        raise HTTPError(url, 416, 'secret', {'Content-Range': f'bytes */{len(self.raw)}'}, io.BytesIO())
                    return Response(b'', status=416, headers={'Content-Range': f'bytes */{len(self.raw)}'})
                self.assertNotIn('Range', headers)
                return Response(self.raw)
            path = self.download(opened)
            self.assertEqual(path.read_bytes(), self.raw)
            self.assertEqual(len(calls), 2)
            self.assertFalse(part.exists())
            path.unlink()

    def test_finite_attempts_safe_errors_and_no_wrong_hash_promoted(self):
        for failure in (TimeoutError('secret'), HTTPError(URL, 503, 'secret', {}, None)):
            calls = []
            def opened(url, headers):
                calls.append(headers)
                raise failure
            with self.assertRaises(ArchiveUnavailable) as caught:
                self.download(opened)
            self.assertNotIn('secret', str(caught.exception))
            self.assertEqual(len(calls), ATTEMPTS_PER_URL)
        with self.assertRaises(ArchiveUnavailable):
            self.download(lambda *args: Response(b'x' * len(self.raw)))
        self.assertFalse((self.root / 'cache' / (self.identity['sha256'] + '.zip')).exists())
        for failure in (ssl.SSLCertVerificationError('secret'), ssl.SSLError('secret')):
            with patch('builtins.print'), self.assertRaises(ArchiveUnavailable):
                self.download(lambda *args: (_ for _ in ()).throw(failure))

    def test_oversize_bad_encoding_and_unexpected_partial_responses_rejected(self):
        for opened in (lambda *args: Response(self.raw + b'x'),
                       lambda *args: Response(self.raw, headers={'Content-Encoding': 'gzip'}),
                       lambda *args: Response(self.raw, headers={'Content-Length': str(len(self.raw) + 1)}),
                       lambda *args: Response(self.raw, status=206, headers={'Content-Range': f'bytes 0-{len(self.raw)-1}/{len(self.raw)}'})):
            with self.assertRaises(ArchiveUnavailable):
                self.download(opened)
        self.assertFalse((self.root / 'cache' / (self.identity['sha256'] + '.zip')).exists())

    def test_cancel_keeps_validated_prefix_for_next_invocation(self):
        calls = []
        def progress(done, total):
            if 0 < done < total:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.download(lambda *args: Response(self.raw, headers={'ETag': '"v1"'}, fail_after=23), progress=progress)
        part, _ = self.cache_paths()
        self.assertEqual(part.read_bytes(), self.raw[:23])
        def opened(url, headers):
            calls.append(headers)
            return Response(self.raw[23:], status=206, headers={
                'ETag': '"v1"', 'Content-Range': f'bytes 23-{len(self.raw)-1}/{len(self.raw)}'})
        self.assertEqual(self.download(opened).read_bytes(), self.raw)
        self.assertEqual(calls[0]['Range'], 'bytes=23-')


if __name__ == '__main__':
    unittest.main()
