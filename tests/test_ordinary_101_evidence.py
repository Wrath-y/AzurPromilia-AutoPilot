"""101 两次普通巡航失败的只读原帧对照；不构造窗口、任务或真实输入。"""
import hashlib
import json
from pathlib import Path
import runpy
import unittest

import cv2
import numpy as np

from src.autopilot.arrow import ArrowReader


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'out/waypoint-11-local-20261119'
CURRENT = ROOT/'out/recorded-follow-evidence-64-local-20261126-verified'
RUNS = ('a40232bba9da4fa4aace9f0920fba3b6','b968d9542d1046a788039113d8bef0b8')


class Ordinary101EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (OLD/'ready-manifest.json').is_file() or not (CURRENT/'ready-manifest.json').is_file():
            raise unittest.SkipTest('需要本机 V11／V64 的只读清单和 101 实录')
        snapshots = []
        for base,digest in ((OLD,'7484e41f11d72d8894074c73b8b0f3650c1e2f50d4fb6e2bed3cdcf44f8e4c7b'),
                            (CURRENT,'b3629e29b7b44aa6f5f3d9e5e3ba3dcaf06ba3864c2938cfb41afdacff7a6532')):
            raw = (base/'ready-manifest.json').read_bytes()
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise AssertionError('历史清单与固定 SHA 不符')
            snapshots.append({row['path']:row for row in json.loads(raw)['files']})
        cls.manifests = snapshots

    def read_run(self, name):
        p = CURRENT/'ready/data/checkpoints/short_full_patrol'/name/'summary.json'
        if not p.is_file():
            self.skipTest('需要本机 101 失败记录')
        return p,json.loads(p.read_bytes())

    def test_default_recognition_assets_and_icon_mask_match_v11(self):
        old,new = self.manifests
        paths = ['code/src/image/minimap_local.py','code/src/autopilot/icon_mask.py',
                 'data/assets/map/arrow_sprite_alpha.png','data/assets/map/arrow_sprite_bgr.png']
        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(old[path]['sha256'],new[path]['sha256'])
                for root,rows in ((OLD,old),(CURRENT,new)):
                    self.assertEqual(hashlib.sha256((root/'ready'/path).read_bytes()).hexdigest(),rows[path]['sha256'])

    def test_retained_route_101_geometry_and_action_modes_match_current_library(self):
        rel = 'data/special_kibo_outputs/patrol_routes.json'
        plans = []
        for root,rows in zip((OLD,CURRENT),self.manifests):
            raw = (root/'ready'/rel).read_bytes()
            # V11 库是该副本留下的运行数据，不冒充出厂清单条目。
            expected = (rows[rel]['sha256'] if rel in rows else
                        '5a1b77fc26e1f2c32f61e497dd0038b6ad20232462fdcd3c7ee3e5348af1ee21')
            self.assertEqual(hashlib.sha256(raw).hexdigest(),expected)
            plans.append(json.loads(raw)['maps']['sprout_valley']['routes']['101'])
        self.assertEqual(plans[0]['waypoints'],plans[1]['waypoints'])
        point = plans[1]['waypoints'][6]
        self.assertEqual(point['altitude_seconds'],2.)
        self.assertIsNone(point.get('altitude_mode'))

    def test_v11_and_current_primary_arrow_agree_on_both_retained_native_frames(self):
        path = 'code/src/autopilot/arrow.py'
        code = OLD/'ready'/path
        self.assertEqual(hashlib.sha256(code.read_bytes()).hexdigest(),self.manifests[0][path]['sha256'])
        old_type = runpy.run_path(str(code),run_name='src.autopilot._v11_arrow')['ArrowReader']
        before = old_type(asset_dir=OLD/'ready/data/assets/map')
        now = ArrowReader(asset_dir=CURRENT/'ready/data/assets/map')
        for name in RUNS:
            with self.subTest(run=name):
                p,d = self.read_run(name)
                debug, = d['failure_debug']
                row = debug['frames']['latest_capture']
                raw = (p.parent/'failure_debug'/debug['failure_id']/row['image']).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),row['png_sha256'])
                image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),row['sha256'])
                a,b = before.read_frame(image),now.read_frame(image)
                self.assertEqual((a.accepted,a.reason),(b.accepted,b.reason))
                self.assertEqual(a.heading,b.heading)
                self.assertAlmostEqual(a.score,b.score,places=5)
                self.assertAlmostEqual(a.raw_heading,b.raw_heading,places=4)
                print('101_PRIMARY_PARITY',name,a.to_dict(),b.to_dict())

    def test_stops_follow_partial_vertical_actions_while_native_xy_remained_available(self):
        for name,why,held in zip(RUNS,('evidence_deadline','arrow_conflict'),(.36,.672)):
            with self.subTest(run=name):
                p,d = self.read_run(name)
                self.assertEqual(d['current_route']['route_id'],'101')
                self.assertEqual(d['route_cursor'],7)
                actions = d['altitude_actions']
                self.assertEqual(actions[0]['status'],'completed')
                self.assertEqual(actions[-1]['waypoint_index'],6)
                self.assertEqual(actions[-1]['altitude_seconds'],2.)
                self.assertEqual(actions[-1]['status'],'interrupted')
                self.assertEqual(actions[-1]['interruption_reason'],why)
                self.assertTrue(actions[-1]['release_confirmed'])
                self.assertAlmostEqual(actions[-1]['actual_hold_seconds'],held,places=3)
                stats = d['autopilot']['stats']
                self.assertGreater(stats['fixes_accepted']/stats['fixes'],.97)
                self.assertFalse(d['autopilot']['bridge_quality']['absolute_missing_or_stale'])
                self.assertGreater(stats['vo_fused'],0)
                trace = [json.loads(line) for line in (p.parent/'autopilot/route_101_1/trace.jsonl').read_text(encoding='utf-8').splitlines()]
                ticks = [row for row in trace if row['type']=='tick']
                self.assertTrue(ticks[-1]['arrow']['heading'] is not None)
                if why=='evidence_deadline':
                    prior_deadline = ticks[-1]['stamp']+.3
                    decision = d['autopilot']['guard']['sampled_at']
                    self.assertTrue(0. < decision-prior_deadline < .004)
                    capture = d['failure_debug'][0]['frames']['latest_capture']['captured_at']
                    self.assertTrue(0. < decision-capture < .3)
