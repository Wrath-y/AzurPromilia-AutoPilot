"""G51 特殊奇波小地图回归：boss/谜题误判、圈外/光标误检、多帧跟踪、候选快照。

样图：
- ``assets/map/special_kibo_world_source.png``：用户授权的唯一真实特殊奇波截图（两只，
  (144,180) 内部、(182,66) 贴边）；呼吸闪烁用合成光晕叠加（与离线压测同一公式）。
- ``tests/fixtures/minimap_icons/boss_real.png``：巡航记录里唯一的真实 boss 小地图图标
  （灰色兽头 + 金色火焰鬃毛框，(168,203)），左上 300x260 裁图。
- ``tests/fixtures/minimap_icons/boss_blue_dragon_{1,2}.png``：蓝色龙框 boss（白色头像 +
  蓝/青色龙，龙鳞含紫色），(134,172)/(168,157)。
- ``tests/fixtures/minimap_icons/puzzle_on_petals.png``：蓝紫花瓣上的白色谜题兔子
  (151,156.5)，记录里谜题轮廓内紫色最多的一只（15px）。
- ``boss_small_under_cursor.png``：玩家站在 -2092.9,413 小 boss 上的记录帧（曾被当特殊奇波）。
- ``background_plain.png``：历史记录小地图，供合成拼贴；不是经过全图标注的纯背景负例。
- ``user_boss_small_explored.png`` / ``user_boss_unknown.png``：用户的小地图截图（已探索
  小 boss、未探索“?”boss）。boss 点位本身由 ``src/map/boss_sites.py`` 按坐标屏蔽。
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.image import minimap_special_icon as msi
from src.image.actual_special_kibo import ActualSpecialKiboDetector
from src.map.candidate_snapshots import CandidateSnapshots, SAME_KEY_SECONDS
from src.map.discovery_journal import DiscoveryJournal
from src.map.minimap_icon_tracker import MinimapIconTracker, TRACK_TIMEOUT_SECONDS

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/minimap_icons'
ICONS = [(144, 180), (182, 66)]
WHITE, GOLD, LAVENDER = (255, 255, 255), (80, 210, 255), (255, 200, 230)


def special_frame():
    return cv2.imread(str(ROOT / 'assets/map/special_kibo_world_source.png'))


def fixture_frame(name):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    crop = cv2.imread(str(FIXTURES / f'{name}.png'))
    frame[:crop.shape[0], :crop.shape[1]] = crop
    return frame


def paste_user_crop(name, scale, offset):
    """把用户局部图按金色龙框中心贴到历史小地图上，箭头仍画在最上层。"""
    crop = cv2.imread(str(FIXTURES / f'{name}.png'))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gold = ((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 140))
    n, _, stats, _ = cv2.connectedComponentsWithStats(gold.astype(np.uint8), 8)
    x, y, w, h = stats[1 + int(stats[1:, cv2.CC_STAT_AREA].argmax()), :4]
    background = fixture_frame('background_plain')
    frame = background.copy()
    center = (msi.CENTER[0] + offset[0], msi.CENTER[1] + offset[1])
    x0, y0 = int(round(center[0] - x - w / 2)), int(round(center[1] - y - h / 2))
    frame[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    hb = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:frame.shape[0], 0:frame.shape[1]]
    near = np.hypot(xx - msi.CENTER[0], yy - msi.CENTER[1]) <= 12
    arrow = near & (((hb[:, :, 0] <= 35) & (hb[:, :, 1] >= 80) & (hb[:, :, 2] >= 150)) |
                    ((hb[:, :, 1] <= 40) & (hb[:, :, 2] >= 215)))
    frame[arrow] = background[arrow]
    return frame, (x0 + x + w / 2, y0 + y + h / 2)


def glow(image, center, alpha, color):
    """呼吸闪烁近似：以图标为中心、半径 22px 线性衰减的颜色叠加。"""
    out = image.astype(np.float32)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    weight = np.clip(1 - np.hypot(xx - center[0], yy - center[1] + 4) / 22, 0, 1)[..., None] * alpha
    out = out * (1 - weight) + np.array(color, np.float32) * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def glowed(alpha, color):
    image = special_frame()
    for center in ICONS:
        image = glow(image, center, alpha, color)
    return image


def near(found, expected, tolerance=6.):
    return all(any(math.dist(f, e) <= tolerance for f in found) for e in expected)


class BossAndPuzzleClassification(unittest.TestCase):
    """颜色版 boss 规则会把特殊奇波自己的蓝紫身体+彩虹底座当成 boss。"""

    def test_both_fixture_icons_are_special_not_boss(self):
        frame = special_frame()
        for center in ICONS:
            self.assertEqual(msi.classify_minimap_candidate(frame, center), 'special', center)

    def test_heuristic_detector_finds_both_fixture_icons(self):
        found = [o.center for o in msi.detect_special_minimap(special_frame())]
        self.assertTrue(near(found, ICONS), found)


    def test_glow_phases_stay_special(self):
        # 白光 .3~.5 会把身体洗成“白兔+两只眼”，原来被当成谜题；金光 .1~.2 原来被当成 boss。
        for alpha, color in ((.1, GOLD), (.2, GOLD), (.3, WHITE), (.4, WHITE), (.5, WHITE),
                             (.3, LAVENDER), (.4, LAVENDER), (.5, LAVENDER)):
            frame = glowed(alpha, color)
            for center in ICONS:
                with self.subTest(alpha=alpha, color=color, center=center):
                    self.assertEqual(msi.classify_minimap_candidate(frame, center), 'special')

    def test_glow_phases_are_detected(self):
        detector = ActualSpecialKiboDetector(ROOT / 'assets/map/special_kibo_core8_source.png')
        for alpha, color in ((.1, GOLD), (.3, WHITE), (.4, WHITE), (.5, LAVENDER)):
            frame = glowed(alpha, color)
            with self.subTest(alpha=alpha, color=color):
                heuristic = [o.center for o in msi.detect_special_minimap(frame)]
                template = [o.center for o in detector.detect(frame, world_visible=True)]
                self.assertTrue(near(heuristic + template, ICONS), (heuristic, template))

    def test_real_boss_is_still_excluded(self):
        frame = fixture_frame('boss_real')
        self.assertEqual(msi.classify_minimap_candidate(frame, (168, 203)), 'boss')
        self.assertTrue(msi.can_exclude_special_minimap(frame, (168, 203)))

    def test_blue_dragon_boss_with_purple_scales_is_still_excluded(self):
        # 蓝色龙框 boss 的龙鳞本身是紫色：紫色否决只在没有“圆形头像+外圈龙”结构时生效。
        for name, center in (('boss_blue_dragon_1', (134, 172)), ('boss_blue_dragon_2', (168, 157))):
            frame = fixture_frame(name)
            with self.subTest(name=name):
                self.assertEqual(msi.classify_minimap_candidate(frame, center), 'boss')
                self.assertEqual(msi.detect_special_minimap(frame), [])

    def test_user_boss_crops_are_never_detected(self):
        # 用户截图：-2092.9,413 已探索小 boss（黄龙框、蓝色头像）与未探索“?”boss（顶部是击杀奖励宝箱）。
        # 不靠图像判 boss：只要求两个检测器都不报（boss 点位另按坐标屏蔽）。
        detector = ActualSpecialKiboDetector(ROOT / 'assets/map/special_kibo_core8_source.png')
        for name, scale in (('user_boss_small_explored', .976), ('user_boss_unknown', 1.)):
            for offset in ((-30., 0.), (0., -40.), (35., 20.), (-20., 45.), (14., 0.)):
                frame, center = paste_user_crop(name, scale, offset)
                with self.subTest(name=name, offset=offset):
                    hits = [*msi.detect_special_minimap(frame), *detector.detect(frame, world_visible=True)]
                    kept = [h for h in hits if msi.minimap_icon_rejection(h.center, frame.shape) is None
                            and not msi.can_exclude_special_minimap(frame, h.center)]
                    self.assertEqual(kept, [])

    def test_small_boss_under_player_arrow_is_cursor(self):
        # 以前被当成特殊奇波的那一帧：玩家站在小 boss 上，箭头的黄色像底座、头像的蓝色像紫色。
        frame = fixture_frame('boss_small_under_cursor')
        rejected = []
        self.assertEqual(msi.detect_special_minimap(frame, rejected=rejected), [])
        self.assertEqual([reason for _, _, reason in rejected], ['player_cursor'])

    def test_puzzle_rabbit_on_purple_petals_is_still_puzzle(self):
        frame = fixture_frame('puzzle_on_petals')
        self.assertEqual(msi.classify_minimap_candidate(frame, (151, 156.5)), 'puzzle')
        self.assertEqual(msi.detect_special_minimap(frame), [])


class MinimapPositionFilter(unittest.TestCase):
    def test_rim_glow_cursor_and_fixture_radii(self):
        cx, cy = msi.CENTER
        shape = (1080, 1920, 3)
        self.assertEqual(msi.minimap_icon_rejection((cx + 86, cy), shape), 'outside_disc')
        self.assertEqual(msi.minimap_icon_rejection((cx, cy - 1), shape), 'player_cursor')
        self.assertEqual(msi.minimap_icon_rejection((cx, math.nan), shape), 'invalid_center')
        for center in ICONS + [(cx + 76, cy), (cx, cy + 10)]:
            self.assertIsNone(msi.minimap_icon_rejection(center, shape), center)
        # 按分辨率缩放：1440p 下 86*4/3 仍在圈外。
        self.assertEqual(msi.minimap_icon_rejection(
            (cx * 4 / 3 + 86 * 4 / 3, cy * 4 / 3), (1440, 2560, 3)), 'outside_disc')

    def test_detector_reports_rejected_candidates(self):
        frame = special_frame()
        rejected = []
        with patch.object(msi, 'minimap_icon_rejection', return_value='outside_disc'):
            self.assertEqual(msi.detect_special_minimap(frame, rejected=rejected), [])
        self.assertTrue(near([c for c, _, _ in rejected], ICONS), rejected)
        self.assertEqual({reason for _, _, reason in rejected}, {'outside_disc'})


def icon(center, mode='occluded'):
    ox, oy = center[0] - msi.CENTER[0], center[1] - msi.CENTER[1]
    return msi.MinimapIconObservation(center, (ox, oy), math.degrees(math.atan2(ox, -oy)) % 360,
                                      msi.minimap_icon_edge_clamped((ox, oy)), .5, mode)


class TrackerTests(unittest.TestCase):
    UNITS = 3.275

    def tracker(self):
        return MinimapIconTracker(map_center=msi.CENTER, pixel_radius=msi.MINIMAP_RADIUS_PX,
                                  radius_m=60., units_per_meter=self.UNITS)

    def test_occluded_needs_two_hits_and_clear_confirms_at_once(self):
        tracker = self.tracker()
        first = tracker.update([icon((120., 100.))], frame_height=1080, timestamp=0.)
        self.assertEqual((len(first.confirmed), len(first.pending)), (0, 1))
        second = tracker.update([icon((121., 100.))], frame_height=1080, timestamp=.35)
        self.assertEqual(len(second.confirmed), 1)
        self.assertIs(second.confirmed[0][1], first.pending[0][1])
        clear = self.tracker().update([icon((120., 100.), 'clear')], frame_height=1080, timestamp=0.)
        self.assertEqual(len(clear.confirmed), 1)

    def test_world_marker_confirms_single_occluded_hit(self):
        update = self.tracker().update([icon((120., 100.))], frame_height=1080, timestamp=0.,
                                       world_confirmed=True)
        self.assertEqual(len(update.confirmed), 1)

    def test_hits_outside_window_do_not_confirm(self):
        tracker = self.tracker()
        tracker.update([icon((120., 100.))], frame_height=1080, timestamp=0.)
        late = tracker.update([icon((120., 100.))], frame_height=1080, timestamp=TRACK_TIMEOUT_SECONDS + 1)
        self.assertEqual(len(late.confirmed), 0)
        self.assertEqual(len(late.expired), 1)
        self.assertEqual(len(late.started), 1)

    def test_pose_compensation_keeps_identity_while_player_moves(self):
        tracker = self.tracker()
        px = msi.MINIMAP_RADIUS_PX / (60. * self.UNITS)
        start = tracker.update([icon((120., 100.))], frame_height=1080, timestamp=0., pose=(0., 0.))
        # 玩家向东 20m、向北 10m：图标在北向朝上的小地图上左移、下移。
        moved = (120. - 20 * self.UNITS * px, 100. + 10 * self.UNITS * px)
        later = tracker.update([icon(moved)], frame_height=1080, timestamp=.7,
                               pose=(20 * self.UNITS, 10 * self.UNITS))
        self.assertEqual(later.started, [])
        self.assertIs(later.confirmed[0][1], start.pending[0][1])
        # 同样的像素位移但玩家没动：不是同一个图标。
        other = self.tracker()
        other.update([icon((120., 100.))], frame_height=1080, timestamp=0., pose=(0., 0.))
        self.assertEqual(len(other.update([icon(moved)], frame_height=1080, timestamp=.7,
                                          pose=(0., 0.)).started), 1)

    def test_edge_icons_associate_by_bearing_only(self):
        tracker = self.tracker()
        a = tracker.update([icon((144.5 + 68., 123.))], frame_height=1080, timestamp=0.)
        # 贴边图标距离未知：玩家移动后仍画在圈边，同方位 5° 内是同一个。
        b = tracker.update([icon((144.5 + 68 * math.cos(math.radians(5)),
                                  123. - 68 * math.sin(math.radians(5))))],
                           frame_height=1080, timestamp=.35, pose=(300., 0.))
        self.assertEqual(b.started, [])
        self.assertIs(b.confirmed[0][1], a.pending[0][1])
        track = b.confirmed[0][1]
        self.assertEqual([h['edge_clamped'] for h in track.history], [True, True])
        self.assertEqual(track.history[1]['player_pose'], [300., 0.])

    def test_two_simultaneous_icons_get_separate_tracks(self):
        tracker = self.tracker()
        first = tracker.update([icon((120., 100.)), icon((170., 150.))], frame_height=1080, timestamp=0.)
        second = tracker.update([icon((170., 150.)), icon((120., 100.))], frame_height=1080, timestamp=.35)
        self.assertEqual(len(first.started), 2)
        self.assertEqual(second.started, [])
        self.assertEqual({id(t) for _, t in second.confirmed}, {id(t) for _, t in first.pending})

    def test_nonfinite_pose_is_not_stored(self):
        tracker = self.tracker()
        update = tracker.update([icon((120., 100.))], frame_height=1080, timestamp=0.,
                                pose=(math.nan, 1.), pose_error=math.inf)
        history = update.pending[0][1].history[0]
        self.assertIsNone(history['player_pose'])
        self.assertIsNone(history['player_pose_uncertainty_units'])
        json.dumps(history, allow_nan=False)


class FakeSightings:
    """只验证 journal 交给 sightings 的内容；记录结构同 SpecialKiboSightings 的关键字段。"""

    def __init__(self, path):
        self.path = path
        self.records = []
        self.calls = []

    def observe(self, icons, frame, **kwargs):
        self.calls.append(list(icons))
        new = []
        for item in icons:
            record = {'id': f'icon_{len(self.records) + 1:04d}', 'last_seen': kwargs['timestamp'],
                      'icon': {'center': tuple(item.center)}, 'coordinate_anchor': None}
            self.records.append(record)
            new.append(record['id'])
        return new

    def flush(self):
        return True


def candidate_lines(root):
    path = root / 'special_icons/candidates/candidates.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class JournalIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now = [100.]
        clock = SimpleNamespace(perf_counter=lambda: self.now[0], time=lambda: 1000. + self.now[0])
        self.report = {}
        self.journal = DiscoveryJournal(
            detector=SimpleNamespace(detect=lambda *_a, **_kw: []),
            sightings=FakeSightings(self.root / 'special_icons/sightings.json'),
            egg_path=self.root / 'eggs.json', map_id='felis', units_per_meter=3.275, radius_m=60.,
            report=self.report, log=Mock(), ocr=Mock(return_value=[]), show_count=Mock(), clock=clock)
        self.frame = special_frame()

    def capture(self, specials, *, step=.35, pose=None):
        self.now[0] += step
        with patch('src.image.minimap_special_icon.detect_special_minimap', return_value=list(specials)), \
             patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[]), \
             patch('src.image.minimap_special_icon.detect_world_marker', return_value=[]), \
             patch('src.image.minimap_special_icon.detect_egg_world', return_value=[]):
            self.journal.capture(self.frame, force=True, pose=pose, pose_verified=pose is not None,
                                 frame_stamp=self.now[0])

    def test_single_occluded_frame_never_reaches_sightings_but_is_snapshotted(self):
        self.capture([icon((120., 100.))])
        self.assertEqual(self.journal.sightings.calls, [])
        self.journal.flush()
        meta = candidate_lines(self.root)[0]
        self.assertEqual((meta['status'], meta['reason'], meta['mode']), ('pending', 'new_track', 'occluded'))
        self.assertTrue((self.root / 'special_icons/candidates' / meta['image']).is_file())
        self.assertEqual(self.report['candidate_tracks']['started'], 1)

    def test_second_occluded_hit_confirms_and_attaches_bearing_track(self):
        self.capture([icon((120., 100.))], pose=(10., 20.))
        self.capture([icon((121., 100.))], pose=(10., 20.))
        self.assertEqual(len(self.journal.sightings.calls), 1)
        record = self.journal.sightings.records[0]
        self.assertEqual(len(record['bearing_track']), 2)
        self.assertEqual(record['bearing_track'][0]['player_pose'], [10., 20.])
        self.assertEqual(record['track_ids'], [1])
        json.dumps(record, allow_nan=False)
        self.assertEqual(self.report['candidate_tracks']['confirmed'], 1)

    def test_rim_and_cursor_candidates_are_rejected_with_reason(self):
        cx, cy = msi.CENTER
        self.capture([icon((cx + 86., cy), 'clear'), icon((cx + .5, cy), 'clear')])
        self.assertEqual(self.journal.sightings.calls, [])
        self.assertEqual(self.report['candidate_tracks']['rejected'],
                         {'outside_disc': 1, 'player_cursor': 1})
        self.journal.flush()
        self.assertEqual(sorted(m['reason'] for m in candidate_lines(self.root)),
                         ['outside_disc', 'player_cursor'])

    def test_unconfirmed_track_expiry_is_noted(self):
        self.capture([icon((120., 100.))])
        self.capture([], step=TRACK_TIMEOUT_SECONDS + 1)
        self.journal.flush()
        events = candidate_lines(self.root)
        expired = [e for e in events if e.get('event') == 'track_expired_unconfirmed']
        self.assertEqual(len(expired), 1)
        self.assertEqual(expired[0]['image'], events[0]['image'])
        self.assertEqual(self.report['candidate_tracks']['expired_unconfirmed'], 1)

    def test_real_fixture_through_real_detectors_reaches_sightings(self):
        self.journal.detector = ActualSpecialKiboDetector(ROOT / 'assets/map/special_kibo_core8_source.png')
        self.now[0] += 1.
        with patch('src.image.minimap_special_icon.detect_world_marker', return_value=[]), \
             patch('src.image.minimap_special_icon.detect_egg_world', return_value=[]):
            self.journal.capture(self.frame, force=True, frame_stamp=self.now[0])
        self.assertEqual(len(self.journal.sightings.calls), 1)
        self.assertTrue(near([i.center for i in self.journal.sightings.calls[0]], ICONS))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name) / 'candidates'
        self.frame = special_frame()

    def add(self, snaps, center, reason, timestamp, **kwargs):
        return snaps.add(self.frame, center, status='rejected', reason=reason, timestamp=timestamp, **kwargs)

    def test_same_reason_and_place_is_rate_limited(self):
        snaps = CandidateSnapshots(self.dir)
        self.assertIsNotNone(self.add(snaps, (120, 100), 'excluded', 0.))
        self.assertIsNone(self.add(snaps, (121, 101), 'excluded', 1.))
        self.assertIsNotNone(self.add(snaps, (121, 101), 'boss', 1.))
        self.assertIsNotNone(self.add(snaps, (120, 100), 'excluded', SAME_KEY_SECONDS + .1))
        self.assertTrue(snaps.flush())
        self.assertEqual(snaps.saved, 3)
        self.assertEqual(len(list(self.dir.glob('cand_*.png'))), 3)

    def test_crop_is_minimap_only_and_metadata_is_json_safe(self):
        snaps = CandidateSnapshots(self.dir)
        name = self.add(snaps, ICONS[0], 'new_track', 0., pose=(math.nan, 2.), pose_verified=True)
        self.assertTrue(snaps.flush())
        crop = cv2.imread(str(self.dir / name))
        self.assertLess(crop.shape[0] * crop.shape[1], 400 * 300)
        meta = json.loads((self.dir / 'candidates.jsonl').read_text(encoding='utf-8'))
        self.assertIsNone(meta['player_pose'])
        self.assertFalse(meta['player_pose_verified'])
        self.assertAlmostEqual(meta['radial_px_1080'], math.dist(ICONS[0], msi.CENTER), places=1)

    def test_failed_write_keeps_pending_and_numbers_are_not_reused(self):
        snaps = CandidateSnapshots(self.dir)
        first = self.add(snaps, (120, 100), 'a', 0.)
        with patch('src.map.candidate_snapshots.cv2.imwrite', return_value=False):
            self.assertFalse(snaps.flush())
        snaps.note({'event': 'x'})
        second = self.add(snaps, (160, 140), 'b', 0.)
        self.assertNotEqual(first, second)
        self.assertTrue(snaps.flush())
        self.assertEqual(snaps.saved, 2)

    def test_disabled_without_directory(self):
        snaps = CandidateSnapshots(None)
        self.assertIsNone(self.add(snaps, (120, 100), 'a', 0.))
        self.assertTrue(snaps.flush())


if __name__ == '__main__':
    unittest.main()
