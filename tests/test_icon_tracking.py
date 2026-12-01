"""共享图标时序合同测试；只构造内存图像，不读取素材或发送游戏输入。"""
from __future__ import annotations

import json
import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from src.image.actual_special_kibo import IconObservation
from src.image.minimap_special_icon import minimap_icon_edge_clamped, minimap_icon_geometry
from src.perception.icon_tracking import SharedIconTracker, VERSION


def _special(center=(110., 90.)):
    map_center, _ = minimap_icon_geometry(1920, 1080)
    offset = tuple(v-o for v, o in zip(center, map_center))
    return IconObservation(center, (round(center[0]-8), round(center[1]-8), 17, 17),
                           .88, minimap_icon_edge_clamped(offset), offset,
                           math.degrees(math.atan2(offset[0], -offset[1])) % 360)


def _frame(centers=(), *, gain=1., bias=0):
    image = np.full((1080, 1920, 3), 24, np.uint8)
    # 非周期小核心；所有可用角点都位于图标内，避免大背景替图标跟踪。
    core = np.random.default_rng(773).integers(40, 190, (17, 17), dtype=np.uint8)
    core = cv2.GaussianBlur(core, (3, 3), .5)
    core[3:6, 3:6] = 210
    core[10:14, 10:13] = 45
    core = np.clip(core.astype(float)*gain+bias, 0, 255).astype(np.uint8)
    for x, y in centers:
        x, y = round(x), round(y)
        image[y-8:y+9, x-8:x+9] = core[:, :, None]
    return image


class SharedIconTrackingTests(unittest.TestCase):
    def _update(self, tracker, frame, i, stamp=None, specials=(), eggs=(), context=("run", "map")):
        return tracker.update(frame, frame_id=str(i), captured_at=float(i if stamp is None else stamp),
                              context=context, specials=list(specials), eggs=list(eggs))

    def test_duplicate_ids_timestamps_and_backwards_never_confirm(self):
        tracker = SharedIconTracker()
        frame = _frame([(110, 90)])
        first = self._update(tracker, frame, "a", 10., [_special()])
        self.assertFalse(first.specials)
        self.assertEqual(first.diagnostics["pending"][0]["status"], "pending")
        track_id = first.diagnostics["pending"][0]["track_id"]
        for frame_id, stamp in (("a", 10.), ("a", 10.1), ("b", 10.), ("c", 9.)):
            result = self._update(tracker, frame, frame_id, stamp, [_special()])
            self.assertFalse(result.specials)
            self.assertFalse(result.diagnostics["accepted"])
        result = self._update(tracker, frame, "next", 10.2, [_special()])
        self.assertEqual(len(result.specials), 1)
        entry = result.evidence["special"][0]
        self.assertEqual(entry["track_id"], track_id)
        self.assertEqual([h["frame_id"] for h in entry["source_history"]], ["a", "next"])
        self.assertTrue(entry["class_confirmed"])

    def test_context_reset_dormant_gap_and_explicit_reset(self):
        tracker = SharedIconTracker()
        frame = _frame([(110, 90)])
        first = self._update(tracker, frame, "a", 1., [_special()])
        first_id = first.diagnostics["pending"][0]["track_id"]
        changed = self._update(tracker, frame, "a", 1., [_special()], context=("other", "map"))
        self.assertTrue(changed.diagnostics["context_reset"])
        self.assertFalse(changed.specials)
        self.assertNotEqual(changed.diagnostics["pending"][0]["track_id"], first_id)
        gap = self._update(tracker, frame, "b", 2., [_special()], context=("other", "map"))
        self.assertEqual(len(gap.specials), 1)
        self.assertEqual(gap.evidence["special"][0]["support"]["association"], "strict")
        self.assertEqual(gap.diagnostics["lk_tracks"], 0)
        tracker.reset()
        empty = self._update(tracker, frame, "c", 2.1, context=("other", "map"))
        self.assertFalse(empty.specials)
        self.assertEqual(empty.diagnostics["active_tracks"], 0)

    def test_class_witness_expires_even_with_continuous_real_flow(self):
        tracker = SharedIconTracker()
        frame = _frame([(110, 90)])
        self._update(tracker, frame, "seed", 0., [_special()])
        for i, stamp in enumerate((.5, 1., 1.5, 2., 2.5, 3.)):
            result = self._update(tracker, frame, f"flow{i}", stamp)
            self.assertEqual(len(result.specials), 1)
            self.assertEqual(result.evidence["special"][0]["witness_captured_at"], 0.)
        result = self._update(tracker, frame, "expired", 3.01)
        self.assertFalse(result.specials)
        self.assertEqual(result.diagnostics["lost"][0]["reason"], "witness_expired")

    def test_actual_forward_backward_translation_and_glow_for_both_labels(self):
        tracker = SharedIconTracker()
        special, egg = (110., 90.), (185., 145.)
        frame = _frame([special, egg])
        seed = self._update(tracker, frame, "a", 5., [_special(special)], [(egg, 90., 25.)])
        self.assertEqual(len(seed.diagnostics["pending"]), 2)
        moved_special, moved_egg = (113., 92.), (188., 147.)
        moved = _frame([moved_special, moved_egg], gain=.9, bias=18)
        real_lk = cv2.calcOpticalFlowPyrLK
        with patch("src.perception.icon_tracking.cv2.calcOpticalFlowPyrLK", wraps=real_lk) as lk:
            result = self._update(tracker, moved, "b", 5.3)
        self.assertEqual(lk.call_count, 4)
        self.assertEqual(len(result.specials), 1)
        self.assertEqual(len(result.eggs), 1)
        observation = result.specials[0]
        self.assertIsInstance(observation, IconObservation)
        self.assertEqual(observation.mode, "tracked")
        self.assertLess(math.dist(observation.center, moved_special), .8)
        self.assertLess(math.dist(result.eggs[0][0], moved_egg), .8)
        self.assertEqual(result.eggs[0][1:], (90., 25.))
        self.assertEqual(observation.bbox, (105, 84, 17, 17))
        for label in ("special", "egg"):
            entry = result.evidence[label][0]
            self.assertEqual(entry["status"], "flow_supported")
            self.assertEqual(entry["support"]["kind"], "lk")
            self.assertLessEqual(entry["support"]["fb_max_px"], 1.5)
            self.assertEqual(entry["witness_frame_id"], "a")
            self.assertEqual(entry["source_history"][-1]["frame_id"], "b")

    def test_background_and_occlusion_do_not_create_or_continue(self):
        tracker = SharedIconTracker()
        background = _frame()
        background[55:75, 95:115] = (0, 200, 255)
        self.assertFalse(self._update(tracker, background, "gold", 1.).specials)
        self.assertFalse(self._update(tracker, background, "gold2", 1.2).eggs)
        self._update(tracker, _frame([(110, 90)]), "seed", 1.4, [_special()])
        hidden = self._update(tracker, _frame(), "hidden", 1.6)
        self.assertFalse(hidden.specials)
        self.assertEqual(hidden.diagnostics["lost"][0]["reason"], "no_current_image_support")
        returned = self._update(tracker, _frame([(110, 90)]), "returned", 1.8)
        self.assertFalse(returned.specials)
        self.assertEqual(returned.diagnostics["active_tracks"], 1)
        self.assertTrue(returned.diagnostics["dormant"][0]["identity_retained"])
        self.assertFalse(returned.diagnostics["dormant"][0]["image_supported"])

    def test_same_label_neighbors_cannot_claim_each_others_history(self):
        tracker = SharedIconTracker()
        points = [(105., 90.), (123., 90.)]
        ambiguous = self._update(tracker, _frame(points), "a", 1., [_special(c) for c in points])
        self.assertFalse(ambiguous.specials)
        self.assertEqual(ambiguous.diagnostics["ambiguous_candidates"], 2)
        self.assertEqual(ambiguous.diagnostics["active_tracks"], 0)
        separated = [(100., 90.), (130., 90.)]
        self._update(tracker, _frame(separated), "b", 1.2, [_special(c) for c in separated])
        result = self._update(tracker, _frame(separated), "c", 1.4,
                              [_special((115., 90.))])
        # 无法唯一关联的中点不能借任一旧轨取得确认票。
        self.assertFalse(any(e["center"] == [115., 90.] for e in result.evidence["special"]))
        self.assertTrue(all(e["witness_frame_id"] == "b" for e in result.evidence["special"]))

    def test_class_conflict_rejects_both_and_does_not_relabel_track(self):
        tracker = SharedIconTracker()
        frame = _frame([(110, 90)])
        self._update(tracker, frame, "a", 1., [_special()])
        conflict = self._update(tracker, frame, "b", 1.2, [_special()], [((111., 90.), 90., 20.)])
        self.assertFalse(conflict.specials)
        self.assertFalse(conflict.eggs)
        self.assertEqual(conflict.diagnostics["ambiguous_candidates"], 2)
        self.assertEqual(conflict.diagnostics["lost"][0]["status"], "lost")
        self.assertEqual(conflict.diagnostics["active_tracks"], 0)
        self._update(tracker, frame, "c", 1.4, [_special()])
        opposite = self._update(tracker, frame, "d", 1.6, eggs=[((110., 90.), 90., 20.)])
        self.assertFalse(opposite.specials)
        self.assertFalse(opposite.eggs)
        self.assertEqual(opposite.diagnostics["lost"][0]["reason"], "class_or_candidate_conflict")

    def test_source_support_readonly_and_detached_finite_evidence(self):
        tracker = SharedIconTracker()
        frame = _frame([(110, 90)])
        original = frame.copy()
        frame.setflags(write=False)
        self._update(tracker, frame, "a", 10., [_special()])
        result = self._update(tracker, frame, "b", 10.2)
        np.testing.assert_array_equal(frame, original)
        entry = result.evidence["special"][0]
        self.assertTrue(entry["flow_supported"])
        self.assertEqual(entry["captured_at"], 10.2)
        self.assertEqual(entry["source_history"][-1]["kind"], "lk")
        entry["source_history"][0]["center"][0] = -999.
        again = self._update(tracker, frame, "c", 10.4)
        self.assertEqual(again.evidence["special"][0]["source_history"][0]["center"], [110., 90.])
        json.dumps(again.diagnostics, allow_nan=False)
        json.dumps(again.evidence, allow_nan=False)
        self.assertEqual(SharedIconTracker.VERSION, VERSION)
        invalid = self._update(tracker, None, "invalid", 10.5)
        self.assertFalse(invalid.specials)
        self.assertEqual(invalid.diagnostics["reason"], "invalid_frame")
        self.assertFalse(self._update(tracker, frame, "d", 10.6).specials)

    def test_limits_cover_full_rim_and_never_track_background_corners(self):
        tracker = SharedIconTracker()
        center, _ = minimap_icon_geometry(1920, 1080)
        centers = [(center[0]+68*math.cos(i*math.pi/5), center[1]+68*math.sin(i*math.pi/5))
                   for i in range(10)]
        frame = _frame(centers)
        real_corners = cv2.goodFeaturesToTrack
        masks = []

        def inspect(gray, **kwargs):
            self.assertEqual(gray.shape, (220, 220))
            self.assertEqual(kwargs["maxCorners"], 12)
            masks.append(kwargs["mask"].copy())
            return real_corners(gray, **kwargs)

        with patch("src.perception.icon_tracking.cv2.goodFeaturesToTrack", side_effect=inspect):
            result = self._update(tracker, frame, "a", 1., [_special(c) for c in centers])
        self.assertEqual(result.diagnostics["active_tracks"], 8)
        self.assertEqual(result.diagnostics["budget_dropped"], 2)
        self.assertLessEqual(result.diagnostics["stored_corners"], 96)
        self.assertEqual(len(masks), 8)
        self.assertEqual(tracker._gray.shape, (220, 220))
        self.assertFalse(np.shares_memory(tracker._gray, frame))
        x, y, w, h = result.diagnostics["roi_xywh"]
        for c, mask in zip(centers, masks):
            yy, xx = np.nonzero(mask)
            self.assertLessEqual(float(np.max(np.hypot(xx+x-c[0], yy+y-c[1]))), 9.)
            self.assertTrue(x <= c[0]-8 and c[0]+8 < x+w)
            self.assertTrue(y <= c[1]-8 and c[1]+8 < y+h)

    def test_dormant_strict_reacquisition_preserves_identity_and_expires(self):
        tracker = SharedIconTracker()
        center = (110., 90.)
        frame = _frame([center])
        seed = self._update(tracker, frame, "a", 0., eggs=[(center, 90., 20.)])
        tid = seed.diagnostics["pending"][0]["track_id"]
        hidden = self._update(tracker, _frame(), "b", .5)
        self.assertFalse(hidden.eggs)
        self.assertEqual(hidden.diagnostics["dormant"][0]["measurement_captured_at"], 0.)
        with patch("src.perception.icon_tracking.cv2.calcOpticalFlowPyrLK") as lk:
            reacquired = self._update(tracker, frame, "c", 1., eggs=[(center, 91., 21.)])
        lk.assert_not_called()
        self.assertEqual(len(reacquired.eggs), 1)
        entry = reacquired.evidence["egg"][0]
        self.assertEqual(entry["track_id"], tid)
        self.assertEqual(entry["witness_frame_id"], "c")
        self.assertEqual([h["frame_id"] for h in entry["source_history"]], ["a", "c"])
        self.assertEqual(entry["support"]["association"], "strict")
        self._update(tracker, _frame(), "d", 1.5)
        expired = self._update(tracker, frame, "e", 4.01, eggs=[(center, 90., 20.)])
        self.assertFalse(expired.eggs)
        self.assertNotEqual(expired.diagnostics["pending"][0]["track_id"], tid)
        self.assertEqual(expired.diagnostics["lost"][0]["reason"], "witness_expired")

    def test_patch_fallback_requires_current_unique_bidirectional_support(self):
        tracker = SharedIconTracker()
        center, moved = (110., 90.), (113., 92.)
        self._update(tracker, _frame([center]), "a", 1., eggs=[(center, 90., 20.)])
        with patch.object(tracker, "_flow", return_value=None):
            result = self._update(tracker, _frame([moved], gain=.9, bias=18), "b", 1.5)
        self.assertEqual(len(result.eggs), 1)
        entry = result.evidence["egg"][0]
        self.assertTrue(entry["patch_supported"])
        self.assertFalse(entry["flow_supported"])
        self.assertEqual(entry["support"]["kind"], "patch")
        self.assertEqual(entry["witness_frame_id"], "a")
        self.assertLess(math.dist(result.eggs[0][0], moved), .1)
        self.assertGreaterEqual(entry["support"]["forward"]["peak"], .8)
        self.assertGreaterEqual(entry["support"]["forward"]["margin"], .12)
        # 两个同纹理峰不允许任取其一延续身份。
        other = SharedIconTracker()
        self._update(other, _frame([center]), "a", 1., eggs=[(center, 90., 20.)])
        with patch.object(other, "_flow", return_value=None):
            ambiguous = self._update(other, _frame([(100., 90.), (120., 90.)]), "b", 1.5)
        self.assertFalse(ambiguous.eggs)
        self.assertEqual(len(ambiguous.diagnostics["dormant"]), 1)

    def test_occluded_only_needs_two_strict_sources_and_never_seeds_flow(self):
        tracker = SharedIconTracker()
        frame = _frame([(110, 90)])
        weak = SimpleNamespace(center=(110., 90.), confidence=.7, mode="occluded")
        seed = self._update(tracker, frame, "a", 1., [weak])
        self.assertTrue(seed.diagnostics["pending"][0]["weak_only"])
        with patch.object(tracker, "_flow") as lk:
            unsupported = self._update(tracker, frame, "b", 1.5)
            confirmed = self._update(tracker, frame, "c", 2., [weak])
        lk.assert_not_called()
        self.assertFalse(unsupported.specials)
        self.assertEqual(len(confirmed.specials), 1)
        self.assertTrue(confirmed.evidence["special"][0]["weak_only"])
        self.assertFalse(self._update(tracker, frame, "d", 2.5).specials)

    def test_invalid_candidates_and_strict_frames_without_flow_texture(self):
        tracker = SharedIconTracker()
        frame = _frame()
        result = self._update(tracker, frame, "a", 1.,
                              [_special(), SimpleNamespace(center=(float("nan"), 100.), confidence=.8)],
                              [((190., 140.), float("inf"), 4.)])
        self.assertEqual(result.diagnostics["rejected_candidates"], 2)
        self.assertFalse(result.specials)
        # 两次已严格检测的当前测量仍可确认；不把它标成有光流支持。
        confirmed = self._update(tracker, frame, "b", 1.2, [_special()])
        self.assertEqual(len(confirmed.specials), 1)
        entry = confirmed.evidence["special"][0]
        self.assertEqual(entry["status"], "class_confirmed")
        self.assertFalse(entry["flow_supported"])
        self.assertEqual(entry["witness_frame_id"], "b")
        self.assertFalse(self._update(tracker, frame, "c", 1.4).specials)


if __name__ == "__main__":
    unittest.main()
