"""离线单元测试：采集框架 OCR 解析、执行闭环、统计库与航点采集字段校验。"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.map.patrol_routes import validate_route
from src.tasks.gathering import (
    DEFAULT_GATHER_CONFIG,
    GatherStore,
    detect_interact_prompt,
    execute_gather_action,
    parse_loot_lines,
)


class GatheringTests(unittest.TestCase):
    def test_parse_loot_lines_handles_common_formats(self):
        lines = [
            '获得 晨露草 ×3',
            '星光石 x 2',
            '采集获得：松果 +1',
            '蓝晶矿 5个',
            '晨露草 *2',
            '无关提示文字',
        ]
        parsed = {row['item']: row['count'] for row in parse_loot_lines(lines)}
        self.assertEqual(parsed, {'晨露草': 5, '星光石': 2, '松果': 1, '蓝晶矿': 5})

    def test_execute_gather_action_end_to_end_and_store_summary(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        held = []
        calls = {'n': 0}

        def ocr_fn(patch):
            calls['n'] += 1
            if calls['n'] == 1:
                return ['按 F 采集']
            return ['获得 晨露草 ×3', '星光石 x2']

        with TemporaryDirectory() as td:
            store = GatherStore(Path(td))
            cfg = store.save_config({'interact_roi': [1100, 460, 1420, 600], 'loot_roi': [30, 300, 420, 720]})
            self.assertTrue(cfg['calibrated'])
            res = execute_gather_action(
                gather_seconds=2.5,
                capture_fn=lambda: frame,
                ocr_fn=ocr_fn,
                hold_key_fn=lambda k, sec: held.append((k, sec)),
                sleep_fn=lambda _: None,
                store=store,
                map_id='sprout_valley',
                route_id='g-001',
                route_name='晨露草采集圈',
                waypoint_name='河边草丛',
            )
            self.assertTrue(res.prompt_found)
            self.assertEqual(held, [('f', 2.5)])
            summary = store.summary('sprout_valley')
            self.assertEqual(summary['total_actions'], 1)
            self.assertEqual(summary['unique_items'], 2)
            self.assertEqual(summary['total_items'], 5)
            self.assertEqual(summary['by_item'][0]['item'], '晨露草')
            self.assertEqual(summary['by_item'][0]['total_count'], 3)
            store.clear_records()
            self.assertEqual(store.summary()['total_actions'], 0)

    def test_waypoint_gather_fields_validate_cleanly(self):
        route = validate_route({
            'id': 'custom-gather-1',
            'name': '陆行采集圈',
            'waypoints': [
                {'id': 'w1', 'x': 10.0, 'y': 20.0, 'name': '起点', 'must_reach': True, 'ground_arrival': True},
                {'id': 'w2', 'x': 30.0, 'y': 40.0, 'name': '草丛1', 'must_reach': True, 'ground_arrival': True,
                 'gather_seconds': 2.5, 'gather_item': '晨露草'},
            ],
        })
        d = route.to_dict()
        self.assertEqual(d['waypoints'][1]['gather_seconds'], 2.5)
        self.assertEqual(d['waypoints'][1]['gather_item'], '晨露草')
        self.assertNotIn('gather_seconds', d['waypoints'][0])

    def test_detect_interact_prompt(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        ok, texts = detect_interact_prompt(frame, lambda _: ['[F] 采集'], DEFAULT_GATHER_CONFIG)
        self.assertTrue(ok)
        self.assertEqual(texts, ['[F] 采集'])


if __name__ == '__main__':
    unittest.main()
