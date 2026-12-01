"""C01/C04：临时 JSON、真实合成 PNG 与地标像素合约，不启动引擎。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from src.map.map_data import MapDataError, MinimapSpec, WorldMap, load_map, load_maps
from src.map.map_source import (AP_MAP_HOME, AP_MAP_PAGES, APMapGuideSource,
                                BWIKI_HOME, BWIKI_MAP_PAGES, DEFAULT_SOURCE,
                                MapSource, MapSourceEntry, source_for)
from src.image.minimap_local import (MINIMAP_CENTER_RATIO, MINIMAP_RADIUS_PX,
                                      MinimapLocalMatcher)


class MapContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = {'name': '合成地图', 'world_size': [1000, 800],
                     'boundary': [[-100, -100], [100, -100], [100, 100], [-100, 100]],
                     'start_point': [0, 0], 'base_image': 'base.png'}
        Image.new('RGB', (24, 18), (20, 60, 100)).save(self.root / 'base.png')

    def write(self, data=None, name='map.json'):
        path = self.root / name
        path.write_text(json.dumps(self.data if data is None else data, ensure_ascii=False),
                        encoding='utf-8')
        return path

    def test_valid_roundtrip_and_missing_image_compatible(self):
        result = MapSource().import_files([self.write(), self.root / 'base.png'], self.root / 'out')
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.copied, ['base.png', 'map.json'])
        loaded = load_maps(self.root / 'out')
        self.assertEqual(loaded[0].world_size, (1000, 800))
        self.assertEqual(loaded[0].base_image_path, self.root / 'out' / 'base.png')
        data = dict(self.data, base_image='missing.png')
        result = MapSource().import_files([self.write(data, 'missing.json')], self.root / 'out')
        self.assertFalse(result.ok)
        self.assertIn('missing.png', result.errors[0])
        self.assertIn('missing.json', result.copied)

    def test_three_import_contracts(self):
        # 正常JSON+图、缺图仍导入定义、独立底图后补：保留既有流程。
        source = MapSource()
        target = self.root / 'out'
        self.assertTrue(source.import_files([self.write()], target).ok)
        result = source.import_files([self.write(dict(self.data, base_image='later.png'), 'later.json')], target)
        self.assertEqual(result.copied, ['later.json'])
        self.assertTrue(result.errors)
        Image.new('RGB', (8, 8)).save(self.root / 'later.png')
        self.assertTrue(source.import_files([self.root / 'later.png'], target).ok)
        self.assertTrue(load_map(target / 'later.json').base_image_path.is_file())

    def test_invalid_numbers_are_map_data_error(self):
        cases = []
        for bad in [float('nan'), float('inf'), -float('inf'), 'oops', None, True, {}, []]:
            for key in ['boundary', 'start_point', 'world_size', 'teleports', 'bosses', 'minimap', 'scan_grid']:
                data = copy.deepcopy(self.data)
                if key == 'boundary':
                    data[key][1][0] = bad
                elif key in ('start_point', 'world_size'):
                    data[key][0] = bad
                elif key in ('teleports', 'bosses'):
                    data[key] = [{'x': bad, 'y': 0}]
                elif key == 'minimap':
                    data[key] = {'radius_m': bad}
                else:
                    data[key] = {'cell_size': bad}
                cases.append((key, bad, data))
        for key, bad, data in cases:
            with self.subTest(key=key, bad=bad), self.assertRaises(MapDataError):
                load_map(self.write(data))

    def test_positive_dimensions_shapes_and_polygons(self):
        for size in [[0, 1], [1, -1], [1], '1000', {}]:
            with self.subTest(size=size), self.assertRaises(MapDataError):
                load_map(self.write(dict(self.data, world_size=size)))
        for boundary in [[], [[0, 0], [1, 1], [2, 2]],
                         [[0, 0], [100, 100], [0, 100], [100, 0]],
                         [[0, 0], [2, 0], [1, 1], [2, 2], [0, 2], [1, 0]],
                         [[0, 0], [1, 0], [1, 0], [0, 1]]]:
            with self.subTest(boundary=boundary), self.assertRaises(MapDataError):
                load_map(self.write(dict(self.data, boundary=boundary)))
        closed = self.data['boundary'] + [self.data['boundary'][0]]
        self.assertEqual(len(load_map(self.write(dict(self.data, boundary=closed))).boundary), 5)
        for data in [dict(self.data, holes=[[[0, 0], [1, float('nan')], [2, 2]]]),
                     dict(self.data, minimap={'discover_m': -1}),
                     dict(self.data, minimap={'discover_m': 200, 'forget_m': 100}),
                     dict(self.data, scan_grid={'cells': [[0.5, 0]]}),
                     dict(self.data, scan_grid={'cruise_stations': [[float('nan'), 0]]}),
                     dict(self.data, start_point='bad')]:
            with self.subTest(data=data), self.assertRaises(MapDataError):
                load_map(self.write(data))

    def test_base_image_directory_boundary(self):
        for image in ['../outside.png', '../../outside.png', '..\\outside.png',
                      '/tmp/outside.png', 'C:\\outside.png', '\\\\server\\share\\x.png',
                      'C:outside.png', '\\outside.png', '.', 'x\x00.png', 123]:
            with self.subTest(image=image), self.assertRaises(MapDataError):
                load_map(self.write(dict(self.data, base_image=image)))
        outside = self.root / 'outside'
        outside.mkdir()
        inside = self.root / 'inside'
        inside.mkdir()
        try:
            (inside / 'link').symlink_to(outside, target_is_directory=True)
        except OSError:
            # Windows 非开发者模式可能不给创建 symlink；不伪造权限。
            return
        p = inside / 'map.json'
        p.write_text(json.dumps(dict(self.data, base_image='link/map.png')), encoding='utf-8')
        with self.assertRaises(MapDataError):
            load_map(p)

    def test_subdirectory_reference_survives_import(self):
        (self.root / 'images').mkdir()
        Image.new('RGB', (5, 7)).save(self.root / 'images' / 'base.png')
        result = MapSource().import_files([self.write(dict(self.data, base_image='images/base.png'))],
                                          self.root / 'out')
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(load_map(self.root / 'out' / 'map.json').base_image_path,
                         self.root / 'out' / 'images' / 'base.png')

    def test_damaged_png_signature_and_truncation_rejected(self):
        valid = (self.root / 'base.png').read_bytes()
        for content in [b'\x89PNG\r\n\x1a\n' + b'0' * 32, valid[:35], valid[:-16]]:
            with self.subTest(length=len(content)):
                (self.root / 'bad.png').write_bytes(content)
                data = dict(self.data, base_image='bad.png')
                result = MapSource().import_files([self.write(data)], self.root / 'out')
                self.assertFalse(result.copied)
                self.assertFalse(result.imported)
                self.assertTrue(result.errors)
                result = MapSource().import_files([self.root / 'bad.png'], self.root / 'out')
                self.assertFalse(result.ok)
        with Image.open(self.root / 'base.png') as image:
            self.assertEqual(image.size, (24, 18))

    def test_read_failures_uniform_and_bad_map_skipped(self):
        self.write()
        self.write(dict(self.data, world_size=[float('nan'), 1]), 'bad.json')
        (self.root / 'utf.json').write_bytes(b'\xff\xfe')
        self.assertEqual(len(load_maps(self.root)), 1)
        for path in [self.root / 'missing.json', self.root / 'utf.json', self.root]:
            with self.subTest(path=path), self.assertRaises(MapDataError):
                load_map(path)
        # 真实异常路径的替身；不通过 chmod 宣称 Windows 权限生效。
        with patch.object(Path, 'open', side_effect=PermissionError('offline denial')):
            with self.assertRaises(MapDataError):
                load_map(self.root / 'map.json')
        with patch.object(Path, 'mkdir', side_effect=PermissionError('offline denial')):
            self.assertTrue(MapSource().import_files([], self.root / 'denied').errors)

    def test_direct_world_map_and_minimap_validate(self):
        with self.assertRaises(MapDataError):
            WorldMap('bad', self.data['boundary'], world_size=(0, 1))
        with self.assertRaises(MapDataError):
            WorldMap('bad', self.data['boundary'], base_image='../x.png')
        with self.assertRaises(MapDataError):
            MinimapSpec.from_dict([])


class MapSourceContracts(unittest.TestCase):
    def test_current_provider_and_compatible_exports_only_reference_user_site(self):
        from src.map import BWIKI_HOME as package_home, BWIKI_MAP_PAGES as package_pages

        self.assertEqual(AP_MAP_HOME, 'https://ap-map.csxylic.com/')
        self.assertEqual(BWIKI_HOME, AP_MAP_HOME)
        self.assertEqual(BWIKI_MAP_PAGES, AP_MAP_PAGES)
        self.assertEqual(package_home, AP_MAP_HOME)
        self.assertEqual(package_pages, AP_MAP_PAGES)
        self.assertIsInstance(DEFAULT_SOURCE, APMapGuideSource)
        self.assertIsInstance(source_for(DEFAULT_SOURCE.label), APMapGuideSource)
        self.assertIs(source_for('unknown'), DEFAULT_SOURCE)
        with patch('src.map.map_source.webbrowser.open') as browser:
            entries = DEFAULT_SOURCE.list_available()
            browser.assert_not_called()
        self.assertEqual([entry.page_url for entry in entries], [AP_MAP_HOME])
        self.assertNotIn('bwiki', DEFAULT_SOURCE.label.lower())
        self.assertNotIn('官方', DEFAULT_SOURCE.label)
        for entry in entries:
            self.assertNotIn('bwiki', entry.name.lower())
            self.assertNotIn('bwiki', entry.note.lower())

    def test_source_page_requires_explicit_open_and_uses_user_site(self):
        with patch('src.map.map_source.webbrowser.open', return_value=True) as browser:
            self.assertTrue(DEFAULT_SOURCE.open_download_page())
            browser.assert_called_once_with(AP_MAP_HOME)
        with patch('src.map.map_source.webbrowser.open', side_effect=OSError('offline')):
            self.assertFalse(DEFAULT_SOURCE.open_download_page())

    def test_source_page_rejects_unsafe_urls_without_opening_browser(self):
        urls = ['', 'javascript:alert(1)', 'file:///C:/map.png',
                'http://ap-map.csxylic.com/', '//ap-map.csxylic.com/',
                'https://wiki.biligame.com/ap/', 'https://example.com/',
                'https://ap-map.csxylic.com.evil.example/',
                'https://ap-map.csxylic.com@evil.example/',
                'https://user:password@ap-map.csxylic.com/',
                'https://ap-map.csxylic.com:444/',
                'https://ap-map.csxylic.com:bad/',
                'https://ap-map.csxylic.com/\nunsafe',
                'https://ap-map.csxylic.com/\\unsafe']
        with patch('src.map.map_source.webbrowser.open') as browser:
            for url in urls:
                with self.subTest(url=url):
                    self.assertFalse(DEFAULT_SOURCE.open_download_page(MapSourceEntry('非法页', url)))
            browser.assert_not_called()


class LandmarkContracts(unittest.TestCase):
    def setUp(self):
        self.matcher = MinimapLocalMatcher(np.zeros((256, 256, 3), np.uint8), [(0, 0), (20, 20)],
                                           base_world_size=512, minimap_px_per_unit=1.0,
                                           landmarks=[((100, 200), 'blue_ring')])

    def frame(self, offset, height=1080, color=(255, 0, 0)):
        width = round(height * 16 / 9)
        frame = np.zeros((height, width, 3), np.uint8)
        cx = MINIMAP_CENTER_RATIO[0] * width
        cy = MINIMAP_CENTER_RATIO[1] * height
        center = round(cx + offset[0]), round(cy + offset[1])
        cv2.circle(frame, center, max(4, round(6 * height / 1080)), color, -1)
        return frame, center, (cx, cy)

    def test_center_and_interior_positions(self):
        for height in [1080, 720, 1440]:
            for offset in [(0, 0), (25 * height / 1080, -20 * height / 1080)]:
                with self.subTest(height=height, offset=offset):
                    frame, center, circle = self.frame(offset, height)
                    result = self.matcher.locate_landmark(frame)
                    self.assertIsNotNone(result)
                    self.assertAlmostEqual(result[0][0], 100 - (center[0] - circle[0]), places=5)
                    self.assertAlmostEqual(result[0][1], 200 + (center[1] - circle[1]), places=5)
                    self.assertEqual(result[2], 'landmark_blue_ring')

    def test_edge_clamps_and_corners_rejected_symmetrically(self):
        for offset in [(78, 0), (-78, 0), (0, 78), (0, -78), (80, 80), (-80, -80)]:
            with self.subTest(offset=offset):
                self.assertIsNone(self.matcher.locate_landmark(self.frame(offset)[0]))
        self.assertIsNone(self.matcher.locate_landmark(self.frame((0, 0))[0], world_visible=False))

    def test_red_kind_and_partial_roi(self):
        self.matcher._landmarks = (((100, 200), 'red_ring'),)
        result = self.matcher.locate_landmark(self.frame((0, 0), color=(0, 0, 255))[0])
        self.assertEqual(result[2], 'landmark_red_ring')
        self.assertIsNone(self.matcher.locate_landmark(np.zeros((1080, 100, 3), np.uint8)))


if __name__ == '__main__':
    unittest.main()
