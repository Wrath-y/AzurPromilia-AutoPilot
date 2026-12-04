"""界面状态判定契约：左上角 OCR 权威、像素仅降级、地名容错匹配。

回归背景（实机 201 航线，2026-10-26）：旧判定只用 ``fast_bigmap`` 的三个
固定单像素取色。游戏 UI 改版后右侧栏一个金色高亮图标压住第三点，命中率
从 100% 跌到 1.75%，开局定位 8.9s 即整轮中止。这里锁定新契约。
"""
import unittest

import numpy as np

from src.tasks.screen_state import (ADVENTURE_MAP, NOT_BIGMAP, WORLD_MAP,
                                    ScreenClassifier, ScreenState, map_level_from_texts, name_matches,
                                    read_adventure_identity, unique_ground_landmarks)


class _Box:
    def __init__(self, name, confidence=1.0):
        self.name = name
        self.confidence = confidence


def _frame(value=0):
    """一张 1080p 合成帧；默认全黑（不是大地图）。"""
    return np.full((1080, 1920, 3), value, dtype=np.uint8)


class MapLevelTextTests(unittest.TestCase):
    def test_adventure_and_world_titles(self):
        self.assertEqual(map_level_from_texts([("冒险地图", 1.0)]), ADVENTURE_MAP)
        self.assertEqual(map_level_from_texts([("世界地图", 1.0)]), WORLD_MAP)

    def test_title_survives_adjacent_text(self):
        # 实测左上角会同时输出等级昵称与标题两个 box。
        self.assertEqual(
            map_level_from_texts([("LV.68监羽西格尼", 0.891), ("冒险地图", 0.999)]),
            ADVENTURE_MAP)

    def test_world_screen_noise_is_not_a_map(self):
        # 实测世界帧左上角只有 Esc / 数字噪声。
        self.assertIsNone(map_level_from_texts([("Esc", 0.75)]))
        self.assertIsNone(map_level_from_texts([("7", 0.79), ("EsC", 0.794)]))
        self.assertIsNone(map_level_from_texts([]))


class NameMatchTests(unittest.TestCase):
    TARGET = "弗利斯城邦"

    def test_exact_and_prefix(self):
        for name in ("弗利斯城邦", "弗利斯城", "利斯城邦", "弗利斯"):
            self.assertTrue(name_matches(name, self.TARGET), name)

    def test_two_disjoint_chars_suffice(self):
        """用户要求：取几个字里有 2 个字对上即可，即使不连贯。"""
        self.assertTrue(name_matches("弗X利X邦", self.TARGET))
        self.assertTrue(name_matches("弗利", self.TARGET))
        self.assertTrue(name_matches("Lv.74环影猴弗利斯城邦", self.TARGET))

    def test_single_char_is_not_enough(self):
        for name in ("弗", "利", "斯", "城", "邦"):
            self.assertFalse(name_matches(name, self.TARGET), name)

    def test_generic_suffix_is_not_enough(self):
        # 冒险地图多以 城邦/山谷 结尾；只命中后缀不能确认是哪张图。
        self.assertFalse(name_matches("城邦", self.TARGET))
        self.assertFalse(name_matches("山谷", self.TARGET))
        self.assertFalse(name_matches("弗邦", self.TARGET))

    def test_other_map_rejected(self):
        for name in ("新芽山谷", "迷迹森林", ""):
            self.assertFalse(name_matches(name, self.TARGET), name)

    def test_sibling_adventure_map(self):
        """新芽山谷与弗利斯城邦是同级别冒险地图，互不误判。"""
        self.assertTrue(name_matches("新芽山谷", "新芽山谷"))
        self.assertTrue(name_matches("新芽", "新芽山谷"))
        self.assertFalse(name_matches("新芽山谷", self.TARGET))
        self.assertFalse(name_matches(self.TARGET, "新芽山谷"))


class CenteredTitleTests(unittest.TestCase):
    @staticmethod
    def box(text, center, y=51, width=90, confidence=.99):
        b = _Box(text, confidence)
        b.x, b.y = center-width/2-672, y-15-10  # coordinates local to TOP_BANNER
        b.width, b.height = width, 30
        return b

    def state(self, boxes, level='冒险地图'):
        output = iter(([_Box(level)], boxes))
        return ScreenClassifier().classify(_frame(), lambda _: next(output), force=True)

    def classify(self, boxes, level='冒险地图'):
        return self.state(boxes, level).map_name

    def test_either_map_title_wins_over_both_side_labels_and_box_order(self):
        for name, other in (('弗利斯城邦', '新芽山谷'), ('新芽山谷', '弗利斯城邦')):
            side = [self.box('雾梦幽境',1180,24), self.box(other,770,75)]
            title = self.box(name,957)
            for boxes in ([*side,title], [title,*side]):
                self.assertEqual(self.classify(boxes),name)

    def test_full_title_survives_centered_map_text_on_another_line(self):
        # V50 留存失败帧：上沿的地名也在中心范围内，以前连主标题一起拒绝。
        other = self.box('群鹰险崖', 998, 22, width=116, confidence=.90)
        title = self.box('新芽山谷', 958, width=124, confidence=.998)
        self.assertEqual(self.classify([other, title]), '新芽山谷')
        self.assertEqual(self.classify([self.box('新芽', 958)]), '新芽山谷')
        self.assertEqual(self.classify([other, self.box('新芽', 958)]), '')

    def test_conflicting_titles_are_distinguished_from_a_missing_title(self):
        for boxes in ([self.box('新芽山谷', 960), self.box('弗利斯城邦', 960, 78)],
                      [self.box('新芽山谷弗利斯城邦', 960)]):
            state = self.state(boxes)
            self.assertTrue(state.title_conflict)
            self.assertEqual(state.map_name, '')
        self.assertFalse(self.state([self.box('群鹰险崖', 998, 22)]).title_conflict)

    def test_split_title_joins_in_spatial_order_only(self):
        self.assertEqual(self.classify([self.box('山谷',992,width=54),self.box('新芽',932,width=56)]),'新芽山谷')
        self.assertEqual(self.classify([self.box('新',890,width=25), self.box('芽',1030,width=25)]),'')

    def test_7036_merged_landmark_needs_exact_title_on_a_second_crop(self):
        # 实图宽框来自 576×119 的顶部区域，局部坐标为 (110,17,242,64)。
        wide = self.box('鸣风森林新芽山谷', 903, confidence=.992)
        wide.x, wide.y, wide.width, wide.height = 110, 17, 242, 64
        for narrow, name, conflict in (([_Box('新芽山谷', .995)], '新芽山谷', False),
                                       ([_Box('新芽山谷', .70)], '', False),
                                       ([_Box('新芽')], '', False), ([], '', False),
                                       ([_Box('弗利斯城邦')], '', True)):
            with self.subTest(narrow=[box.name for box in narrow]):
                seen = []
                replies = iter(([_Box('冒险地图')], [wide], narrow))
                def ocr(crop):
                    seen.append(crop.shape[:2])
                    return next(replies)
                frame = _frame()
                state = ScreenClassifier().classify(frame, ocr, force=True)
                self.assertEqual((state.map_name, state.title_conflict), (name, conflict))
                self.assertEqual(len(seen), 3)
                self.assertLess(seen[-1][1], seen[-2][1])
                if name:
                    identity = read_adventure_identity(
                        lambda _: self.fail('正中的标题已核对，不应读取地面入口'), frame, state, lambda: {})
                    self.assertEqual((identity.name, identity.source), ('新芽山谷', 'title'))

    def test_merged_title_candidate_must_reach_center_and_match_its_landmark(self):
        for box in (self.box('鸣风森林新芽山谷', 850, width=180),
                    self.box('鸣风森林弗利斯城邦', 906, width=242)):
            with self.subTest(text=box.name):
                self.assertEqual(self.classify([box]), '')

    def test_no_title_on_world_map_or_from_conflicts_noise_or_edges(self):
        self.assertEqual(self.classify([self.box('新芽山谷',960)], level='世界地图'),'')
        for boxes in ([], [self.box('新芽山谷',760)], [self.box('新芽山谷',960,confidence=.31)],
                      [self.box('雾梦幽境',960)], [self.box('新芽山谷',960),self.box('弗利斯城邦',960,78)],
                      [self.box('新芽山谷弗利斯城邦',960)]):
            self.assertEqual(self.classify(boxes),'')


class GroundLandmarkTests(unittest.TestCase):
    @staticmethod
    def row(title, *, kind=13, layer='G', category='地标'):
        return dict(category=category, source=dict(markType=kind, layer=layer, title=title))

    def setUp(self):
        self.felis, self.sprout = '弗利斯城邦', '新芽山谷'
        self.frame = _frame()
        self.state = ScreenState('bigmap', ADVENTURE_MAP, '', (), 'ocr')
        self.rows = {
            self.felis: [self.row('融冬飞瀑'), self.row('重名地标', kind=3)],
            self.sprout: [self.row('风障山坞'), self.row('重名地标'), self.row('星脉节点'),
                          self.row('非地面层', layer='U'), self.row('巨刺凶鸟', category='首领'),
                          self.row('低级地标', kind=3), None],
        }
        self.names = unique_ground_landmarks(self.rows)

    def read(self, boxes, *, state=None, names=None):
        return read_adventure_identity(lambda _img: boxes, self.frame, state or self.state,
                                       lambda: self.names if names is None else names)

    def test_only_full_high_confidence_unique_ground_names_count(self):
        # 仅在本夹具提供的目录行内核对筛选结果；实际目录另含无传送点的地面地名。
        fixture_titles = {row['source']['title'] for rows in self.rows.values() for row in rows if row}
        self.assertEqual({name: labels & fixture_titles for name, labels in self.names.items()},
                         {self.felis: {'融冬飞瀑'}, self.sprout: {'风障山坞'}})
        self.assertIn('鸣风森林', self.names[self.sprout])
        for text in ('风障', '任务：风障山坞', '风障山坞·星脉节点', '星脉节点', '重名地标', '非地面层', '巨刺凶鸟'):
            with self.subTest(text=text):
                self.assertEqual(self.read([_Box(text, .999)]).name, '')
        for conf in (.94, float('nan'), float('inf')):
            self.assertEqual(self.read([_Box('风障山坞', conf)]).name, '')
        found = self.read([_Box('风障 山坞', .99), _Box('风障山坞', .98)])
        self.assertEqual((found.name, found.source, found.landmarks),
                         (self.sprout, 'ground_landmark', ('风障山坞',)))

    def test_missing_comparison_catalog_and_conflicting_landmarks_fail_closed(self):
        incomplete = unique_ground_landmarks({self.sprout: self.rows[self.sprout]})
        self.assertEqual(self.read([_Box('风障山坞')], names=incomplete).source, 'no_landmark_catalog')
        conflict = self.read([_Box('融冬飞瀑'), _Box('风障山坞')])
        self.assertEqual((conflict.name, conflict.source), ('', 'landmark_conflict'))

    def test_title_wrong_level_and_conflict_do_not_run_ground_ocr(self):
        def forbidden(*args):
            self.fail('不得读取地面 OCR 或点位目录')

        for state, expected, name in (
            (ScreenState('bigmap', WORLD_MAP, '', (), 'ocr'), 'wrong_level', ''),
            (ScreenState('world', None, '', (), 'ocr'), 'wrong_level', ''),
            (ScreenState('bigmap', ADVENTURE_MAP, '', (), 'ocr', title_conflict=True), 'title_conflict', ''),
            (ScreenState('bigmap', ADVENTURE_MAP, self.felis, (), 'ocr'), 'title', self.felis),
        ):
            found = read_adventure_identity(forbidden, self.frame, state, forbidden)
            self.assertEqual((found.name, found.source), (name, expected))


class ClassifierTests(unittest.TestCase):
    def test_ocr_is_authoritative_over_pixel_signature(self):
        """像素签名命中也不能绕过 OCR —— 这正是原 bug 的根因。"""
        frame = _frame()
        calls = []

        def ocr(_image):
            calls.append(1)
            return [_Box("冒险地图")]

        state = ScreenClassifier(cache_size=1).classify(frame, ocr, force=True)
        self.assertTrue(state.is_bigmap)
        self.assertEqual(state.map_level, ADVENTURE_MAP)
        self.assertEqual(state.source, "ocr")
        self.assertTrue(calls, "OCR must be consulted even when pixels look like a map")

    def test_pixel_signature_cannot_fake_a_bigmap(self):
        """左侧没有标题文本时，即便像素像大图也必须判 world。"""
        frame = _frame()
        state = ScreenClassifier(cache_size=1).classify(
            frame, lambda _i: [_Box("Esc", 0.75)], force=True)
        self.assertFalse(state.is_bigmap)
        self.assertEqual(state.source, "ocr")

    def test_low_confidence_text_is_discarded(self):
        state = ScreenClassifier(cache_size=1).classify(
            frame := _frame(), lambda _i: [_Box("冒险地图", 0.30)], force=True)
        self.assertFalse(state.is_bigmap)

    def test_cache_avoids_repeated_evaluation(self):
        """同一帧重复判定只做一次 OCR（大图帧含标题+地名两次 OCR 调用）。"""
        frame = _frame()
        counter = {"n": 0}

        def ocr(_image):
            counter["n"] += 1
            return [_Box("冒险地图")]

        cls = ScreenClassifier(cache_size=4, ttl=0.0)
        cls.classify(frame, ocr)
        first = counter["n"]
        self.assertGreater(first, 0, "first classify must consult OCR")
        for _ in range(5):
            cls.classify(frame, ocr)
        self.assertEqual(counter["n"], first,
                         "same frame must be classified exactly once")

    def test_force_bypasses_time_window_cache(self):
        counter = {"n": 0}

        def ocr(_image):
            counter["n"] += 1
            return [_Box("冒险地图")]

        cls = ScreenClassifier(cache_size=4, ttl=5.0)
        cls.classify(_frame(), ocr, force=True)
        first = counter["n"]
        # 不同的新帧 + force：必须重新判定，不能吃 ttl 时窗缓存。
        cls.classify(_frame(), ocr, force=True)
        self.assertEqual(counter["n"], first * 2,
                         "force=True must re-evaluate a new frame")

    def test_forced_frame_cannot_inherit_another_frames_level_or_title(self):
        cls = ScreenClassifier(ttl=10.)
        first, second = _frame(), _frame()
        cls.classify(first, lambda _: [_Box('冒险地图')], force=True)
        self.assertTrue(cls.classify(second, lambda _: [_Box('Esc')]).is_bigmap)
        state = cls.classify(second, lambda _: [_Box('Esc')], force=True)
        self.assertFalse(state.is_bigmap)
        self.assertEqual(state.source, 'ocr')

    def test_invalid_frame_is_unknown(self):
        cls = ScreenClassifier()
        for bad in (None, np.zeros((10, 10), dtype=np.uint8),
                    np.zeros((1080, 1920, 4), dtype=np.uint8)):
            self.assertEqual(cls.classify(bad, lambda _i: []).kind, "unknown")

    def test_no_ocr_falls_back_to_pixel_signature(self):
        """只有离线无 OCR 时才允许降级；此时给不出地图层级。"""
        frame = _frame()
        state = ScreenClassifier(cache_size=1).classify(frame, None, force=True)
        self.assertEqual(state.source, "pixel")




if __name__ == "__main__":
    unittest.main()
