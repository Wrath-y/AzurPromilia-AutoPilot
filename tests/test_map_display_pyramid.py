"""显示金字塔离线合同：真实8K合成源，所有输出均新建临时目录。"""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from skibo.map_display import MapDisplay, file_identity
from src.map.map_tiles import TileIndex, build_display_tiles


def wait(service, job, timeout=45):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = service.status(job)
        if status['state'] != 'preparing':
            return status
        time.sleep(.01)
    raise AssertionError('显示准备超时')


def source8k(path):
    with Image.new('RGB', (8192, 8192), '#142536') as image:
        draw = ImageDraw.Draw(image)
        for x in range(0, 8192, 64):
            draw.rectangle((x, 0, x+31, 8191), fill=(x % 256, 190, 70))
        draw.rectangle((4096, 4096, 8191, 8191), fill='#ec7832')
        image.save(path, compress_level=1)


class DisplayPyramid(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / '地图.png'
        source8k(self.source)
        self.service = MapDisplay(self.root, output=self.root / 'new-display')
        self.addCleanup(self.service.close)

    def job(self):
        return self.service.request('island', self.source, [8192, 8192])

    def test_8k_single_decode_low_first_atomic_and_bounded_reads(self):
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        published = []
        original = build_display_tiles
        def tracked(*args, **kwargs):
            publish = kwargs['publish']
            def record(meta):
                published.append(meta['max_z'])
                publish(meta)
            return original(*args, **{**kwargs, 'publish': record})
        with patch('skibo.map_display.build_display_tiles', tracked):
            started = time.perf_counter()
            job = self.job()
            self.assertLess(time.perf_counter()-started, .15)
            status = wait(self.service, job)
        self.assertEqual(status['state'], 'ready', status)
        self.assertEqual(published, [0, 1, 2, 3, 4])
        self.assertEqual(self.service.stats['source_decodes'], 1)
        self.assertEqual(self.service.stats['workers_peak'], 1)
        self.assertEqual(len(list(job['index'].dir.glob('[0-4]/*'))), 341)
        # 航行跨四区、缩放反复读取，GET期间禁止打开任何图像或hash完整源。
        with patch('PIL.Image.open', side_effect=AssertionError('GET decode')):
            for _ in range(8):
                for z in range(5):
                    for x, y in ((0, 0), (2**z-1, 0), (0, 2**z-1), (2**z-1, 2**z-1)):
                        path = self.service.path(job, z, x, y, status['display_revision'])
                        self.assertIsNotNone(path)
                        self.assertLess(path.stat().st_size, 512*512*4)
        for coords in ((-1,0,0), (5,0,0), (4,16,0), (4,0,-1)):
            self.assertIsNone(self.service.path(job, *coords))
        self.assertIsNone(self.service.path(job, 0, 0, 0, 'stale:4'))
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), before)
        self.assertFalse((self.root / 'cache').exists())
        print(json.dumps(dict(case='8k_local', stats=self.service.stats, layers=published)))

    def test_generation_reuse_and_source_change_rejected(self):
        job = self.job()
        old = wait(self.service, job)
        self.service.close()
        service = MapDisplay(self.root, output=self.root / 'new-display')
        self.addCleanup(service.close)
        job2 = service.request('island', self.source, [8192,8192])
        self.assertEqual(wait(service, job2)['state'], 'ready')
        self.assertEqual(service.stats['source_decodes'], 0)
        self.assertEqual(job2['generation'], job['generation'])
        self.source.touch()
        self.assertIsNone(service.path(job2, 0,0,0,old['display_revision']))
        changed = service.request('island', self.source, [8192,8192])
        self.assertNotEqual(changed['fingerprint'], job2['fingerprint'])
        service.cancel()

    def test_cancel_single_worker_queue_and_unsafe_paths(self):
        gate, entered = threading.Event(), threading.Event()
        def blocked(*args, **kwargs):
            entered.set()
            gate.wait(5)
            kwargs['check_cancel']()
        with patch('skibo.map_display.build_display_tiles', blocked):
            job = self.job()
            self.assertTrue(entered.wait(2))
            for n in range(12):
                self.service.request('map'+str(n), self.source, [8192,8192])
            self.assertLessEqual(len(self.service._queue), 4)
            self.service.cancel()
            gate.set()
            self.assertEqual(wait(self.service, job)['state'], 'cancelled')
        self.assertIsNone(self.service.request('../island', self.source, [8192,8192]))
        self.assertIsNone(self.service.request('bad', self.root.parent / 'outside.png', [8192,8192]))

    def test_navigation_busy_defers_decode_and_cancel_does_not_block(self):
        self.service.close()
        busy = threading.Event()
        busy.set()
        self.service = MapDisplay(self.root, output=self.root/'paused-output', is_busy=busy.is_set)
        self.addCleanup(self.service.close)
        job = self.job()
        time.sleep(.15)
        self.assertEqual(self.service.stats['source_decodes'], 0)
        self.assertEqual(self.service.status(job)['state'], 'preparing')
        started = time.perf_counter()
        self.service.cancel()
        self.assertLess(time.perf_counter()-started, .1)
        self.assertEqual(self.service.status(job)['state'], 'cancelled')

    def test_verified_download_objects_reused_as_exact_z4_without_png_decode(self):
        objects = self.root / 'resource_setup/objects'
        objects.mkdir(parents=True)
        files, proofs = [], {}
        for y in range(16):
            for x in range(16):
                # 少量独立颜色对象，格网仍完整256块/8192真实输出。
                with Image.new('RGB', (512,512), (x*16, y*16, 90)) as tile:
                    data = io.BytesIO()
                    tile.save(data, 'WEBP', lossless=True)
                raw = data.getvalue()
                digest = hashlib.sha256(raw).hexdigest()
                path = objects / (digest+'.webp')
                path.write_bytes(raw)
                proofs[digest] = file_identity(path)
                files.append(dict(x=x,y=y,size=len(raw),sha256=digest,url='https://example.org/tile'))
        entry = dict(path='地图.png', size=self.source.stat().st_size,
                     sha256=hashlib.sha256(self.source.read_bytes()).hexdigest(), kind='tile_recipe',
                     tiles=dict(width=8192,height=8192,tile_size=512,files=files))
        self.service.register_download(self.source, entry, proofs)
        job = self.job()
        status = wait(self.service, job)
        self.assertEqual(status['state'], 'ready', status)
        self.assertEqual(self.service.stats['source_decodes'], 0)
        self.assertEqual(self.service.stats['object_decodes'], 256)
        for tile in files:
            self.assertEqual(self.service.path(job,4,tile['x'],tile['y']).read_bytes(),
                             (objects/(tile['sha256']+'.webp')).read_bytes())
        print(json.dumps(dict(case='8k_objects', stats=self.service.stats)))


if __name__ == '__main__':
    unittest.main()
