"""地图显示裁剪：仅合成临时PNG、进程内HTTP，不初始化任务/输入或用户数据。"""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from skibo.server.api import Api
from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime


class MapDisplayContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.original = self.root / '地图.png'
        self.display = self.root / '地图_display.png'
        pixels = np.zeros((768, 1024, 3), dtype=np.uint8)
        pixels[:, :, 0] = (np.arange(1024) % 4 < 2) * 255
        pixels[:384, :, 1] = 200
        pixels[:, 512:, 2] = 200
        Image.fromarray(pixels).save(self.original)
        Image.new('RGB', (64, 48), 'black').save(self.display)
        self.vd = SimpleNamespace(
            maps={'island': SimpleNamespace(base_image_path=self.original, world_size=[1024,768])},
            map_payload=lambda: {'maps': [{'id': 'island', 'image_path': str(self.display)}]})
        self.api = Api(MockRuntime(), self.root, readonly=True)
        self.api._viewer = self.vd
        self.addCleanup(self.api.close_map_display)

    def ready(self, api=None):
        api = api or self.api
        for _ in range(400):
            status = api.map_tiles_meta('island')
            if status.get('state') != 'preparing':
                return status
            time.sleep(.01)
        self.fail('display preparation timeout')

    def image(self, width=256, region=(.5, 0, .75, 1 / 3)):
        self.ready()
        data, media = self.api.map_image('island', width, region=region)
        self.assertEqual(media, 'image/jpeg')
        with Image.open(io.BytesIO(data)) as image:
            return np.array(image)

    def test_crop_uses_original_and_preserves_detail_and_top_left_axes(self):
        image = self.image()
        self.assertEqual(image.shape, (256, 256, 3))
        self.assertGreater(float(image[:, :, 0].std()), 110)
        self.assertGreater(float(image[:, :, 1].mean()), 190)
        self.assertGreater(float(image[:, :, 2].mean()), 190)
        bottom_left = self.image(region=(0, .5, .25, 5 / 6))
        self.assertLess(float(bottom_left[:, :, 1:].mean()), 5)

    def test_output_capped_and_no_upsampling(self):
        self.assertEqual(self.image(8192, (0, 0, 1, 1)).shape, (768, 1024, 3))
        self.assertEqual(self.image(8192, (0, 0, .0625, 1 / 12)).shape, (64, 64, 3))
        Image.new('RGB', (2304, 3072)).save(self.original)
        self.assertEqual(self.image(8192, (0, 0, 1, 1)).shape, (2048, 1536, 3))

    def test_invalid_region_missing_map_or_broken_png_returns_empty(self):
        for region in ((0, 0, 0, 1), (-.1, 0, 1, 1), (0, 0, 1.1, 1),
                       (0, 0, float('nan'), 1), (0, 0, 1, float('inf'))):
            self.assertFalse(self.api.map_image('island', region=region)[0])
        self.assertFalse(self.api.map_image('absent', region=(0, 0, 1, 1))[0])
        self.original.write_bytes(b'broken PNG')
        self.assertFalse(self.api.map_image('island', region=(0, 0, 1, 1))[0])

    def test_cache_hits_bounded_invalidation_and_no_disk_writes(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.ready()
        first = self.api.map_image('island', 128, region=(0, 0, .5, .5))[0]
        count = self.api._map_display.stats['source_decodes']
        self.assertEqual(first, self.api.map_image('island', 128, region=(0, 0, .5, .5))[0])
        self.assertEqual(self.api._map_display.stats['source_decodes'], count)
        for width in range(129, 137):
            self.image(width)
        self.assertLessEqual(len(self.api._image_cache), 4)
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)
        Image.new('RGB', (1024, 768), 'white').save(self.original)
        self.assertGreater(float(self.image().mean()), 250)
        self.api.map_revision += 1
        with patch('PIL.Image.open', wraps=Image.open) as opened:
            self.image()
            self.assertTrue(opened.called)

    def test_parallel_requests_decode_only_one_source_at_a_time(self):
        resize = Image.Image.resize
        active = peak = 0
        lock = threading.Lock()

        def tracked(image, *args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(.02)
                return resize(image, *args, **kwargs)
            finally:
                with lock:
                    active -= 1

        with patch.object(Image.Image, 'resize', tracked), ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.image, range(120, 124)))
        self.assertEqual(peak, 1)

    def test_http_validation_readonly_and_existing_image_contract(self):
        app = create_app(MockRuntime(), self.root, token='display-test', readonly=True,
                         static_dir=self.root / 'no-build')
        app.state.api._viewer = self.vd
        # 不进入lifespan，不启动元数据任务/事件线程。
        with patch.object(Api, 'warmup_async', side_effect=AssertionError('no warmup')):
            client = TestClient(app, base_url='http://127.0.0.1')
            self.addCleanup(client.close)
            self.addCleanup(app.state.api.close_map_display)
            self.ready(app.state.api)
            response = client.get('/api/maps/island/image?w=256&x0=.5&y0=0&x1=.75&y1=.3333333333333333')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers['content-type'], 'image/jpeg')
            for query in ('x0=0', 'x0=0&y0=0&x1=0&y1=1', 'x0=nan&y0=0&x1=1&y1=1',
                          'x0=0&y0=0&x1=1&y1=inf', 'x0=-1&y0=0&x1=1&y1=1'):
                self.assertEqual(client.get('/api/maps/island/image?' + query).status_code, 422)
            self.assertEqual(client.get('/api/maps/missing/image').status_code, 404)
            self.assertEqual(client.get('/api/maps/island/image').status_code, 200)
            self.assertEqual(client.get('/api/maps/island/image', headers={'Host': 'evil.example'}).status_code, 403)


if __name__ == '__main__':
    unittest.main()
