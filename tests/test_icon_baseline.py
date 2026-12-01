"""独立图标基线的合成契约。所有图像由内存生成，无采集、游戏输入或真实批次计算。"""
from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.icons import (  # noqa: E402
    BASELINE_VERSION, SCORE_TYPE, IconTemplate, LegacyIconBaseline, MatchCalibration,
    MaskBuildError, TemporalConfirmer, TemporalPolicy, derive_shell_masks,
    load_template, match_candidates, resize_template,
)
from src.perception.icons.masks import resize_masked_pixels  # noqa: E402
from tools.prepare_icon_baseline import prepare_template  # noqa: E402


# 仅用于精确合成拷贝契约，不是生产门槛，更不表示百分之多少的准确率。
SYNTHETIC_CALIBRATION = MatchCalibration("synthetic-exact-copy-only", 0.92, 0.92, 0.92)
ANCHOR = (22.0, 22.0)


def egg_fixture():
    height, width = 40, 44
    yy, xx = np.indices((height, width))
    image = np.empty((height, width, 3), np.uint8)
    image[:] = (35, 70, 55)
    foreground = np.zeros((height, width), np.uint8)
    cv2.ellipse(foreground, (22, 22), (10, 13), 0, 0, 360, 255, -1)
    texture = ((xx * 3 + yy * 7) % 24).astype(np.uint8)
    shell = np.repeat((222 + texture)[:, :, None], 3, axis=2)
    image[foreground > 0] = shell[foreground > 0]
    pattern = np.zeros_like(foreground)
    cv2.ellipse(pattern, (22, 23), (5, 7), 0, 0, 360, 255, -1)
    gold = np.stack((42 + texture, 158 + texture, 220 + texture), axis=2)
    image[pattern > 0] = gold[pattern > 0]
    return image, foreground


def template_fixture(scales=(1.0,)):
    image, foreground = egg_fixture()
    masks = derive_shell_masks(image, seed=ANCHOR, foreground_mask=foreground)
    template = IconTemplate("egg", image, masks.mask, ANCHOR, masks.white_mask, masks.gold_mask,
                            supported_scales=scales)
    return template, masks, image


def place(template, x, y, shape=(100, 120)):
    image = np.full((*shape, 3), (31, 67, 48), np.uint8)
    height, width = template.mask.shape
    window = image[y:y + height, x:x + width]
    window[template.mask > 0] = template.template_bgr[template.mask > 0]
    return image


def candidate(center=(30.0, 40.0), label="egg", score=0.98):
    return {"label": label, "center": list(center), "bbox": [8, 18, 44, 40],
            "score": score, "shell_score": score, "pattern_score": score,
            "score_type": SCORE_TYPE, "status": "candidate", "coordinate_space": "input_roi_pixels"}


class ShellMaskTests(unittest.TestCase):
    def test_preserves_white_interior_pattern_and_complete_bottom(self):
        spec, masks, image = template_fixture()
        self.assertGreater(np.count_nonzero(spec.white_mask), np.count_nonzero(spec.gold_mask))
        self.assertGreater(np.count_nonzero(spec.mask), np.count_nonzero(spec.gold_mask))
        self.assertFalse(np.any((spec.white_mask > 0) & (spec.gold_mask > 0)))
        self.assertFalse(np.any((spec.mask > 0) & (masks.reviewed_foreground == 0)))
        expected = cv2.erode(masks.silhouette, np.ones((3, 3), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        np.testing.assert_array_equal(spec.mask, expected)
        np.testing.assert_array_equal(spec.template_bgr[spec.mask > 0], image[spec.mask > 0])
        gy = np.nonzero(spec.gold_mask)[0]
        wy = np.nonzero(spec.white_mask)[0]
        self.assertLess(wy.min(), gy.min())
        self.assertGreater(wy.max(), gy.max())

    def test_gold_halo_and_rectangle_are_not_the_foreground(self):
        image, foreground = egg_fixture()
        gold_ring = cv2.dilate(foreground, np.ones((7, 7), np.uint8)) > 0
        image[gold_ring & (foreground == 0)] = (40, 175, 245)
        masks = derive_shell_masks(image, seed=ANCHOR, foreground_mask=foreground)
        self.assertFalse(np.any((masks.mask > 0) & (foreground == 0)))
        # 即使人工上界较宽，真正的主体仍由白色连通结构的凸包确定。
        broad = derive_shell_masks(image, seed=ANCHOR, outline=((2, 2), (41, 2), (41, 38), (2, 38)))
        self.assertLess(np.count_nonzero(broad.mask), 44 * 40 // 2)
        self.assertFalse(np.any((broad.mask > 0) & (foreground == 0)))

    def test_gold_only_shell_cutoff_wrong_seed_and_missing_review_fail(self):
        image, foreground = egg_fixture()
        gold_only = image.copy()
        gold_only[foreground > 0] = (45, 180, 240)
        cases = ((gold_only, ANCHOR, foreground),
                 (image[:29], ANCHOR, foreground[:29]),
                 (image, (0, 0), foreground))
        for source, seed, mask in cases:
            with self.subTest(shape=source.shape, seed=seed):
                with self.assertRaises(MaskBuildError):
                    derive_shell_masks(source, seed=seed, foreground_mask=mask)
        with self.assertRaises(MaskBuildError):
            derive_shell_masks(image, seed=ANCHOR)
        with self.assertRaises(MaskBuildError):
            derive_shell_masks(image, seed=ANCHOR, foreground_mask=foreground,
                               outline=((0, 0), (40, 0), (40, 39)))

    def test_gold_only_template_and_flat_region_rejected(self):
        spec, _, _ = template_fixture()
        with self.assertRaises(ValueError):
            IconTemplate("egg", spec.template_bgr, spec.gold_mask, ANCHOR,
                         np.zeros_like(spec.mask), spec.gold_mask)
        flat = spec.template_bgr.copy()
        flat[spec.white_mask > 0] = 240
        with self.assertRaises(ValueError):
            IconTemplate("egg", flat, spec.mask, ANCHOR, spec.white_mask, spec.gold_mask)
        with self.assertRaises(ValueError):
            IconTemplate("egg", spec.template_bgr, spec.mask, (100, 22), spec.white_mask, spec.gold_mask)


class CandidateMatchingTests(unittest.TestCase):
    def test_translation_searches_complete_input_roi_and_retains_anchor(self):
        spec, _, _ = template_fixture()
        for x, y in ((0, 0), (71, 4), (8, 59), (59, 48)):
            with self.subTest(x=x, y=y):
                query = place(spec, x, y)
                original = query.copy()
                query.setflags(write=False)
                rows = match_candidates(query, [spec], max_candidates=1, calibration=SYNTHETIC_CALIBRATION)
                self.assertEqual(len(rows), 1)
                row = rows[0]
                self.assertEqual(row["center"], [x + ANCHOR[0], y + ANCHOR[1]])
                self.assertEqual(row["bbox"], [x, y, 44, 40])
                self.assertEqual(row["status"], "candidate")
                self.assertEqual(row["coordinate_space"], "input_roi_pixels")
                self.assertEqual(row["template_id"], spec.template_id)
                self.assertEqual(row["score_type"], SCORE_TYPE)
                self.assertGreater(row["score"], 0.99)
                self.assertLessEqual(row["score"], min(row["shell_score"], row["pattern_score"]))
                json.dumps(row, allow_nan=False)
                np.testing.assert_array_equal(query, original)

    def test_outside_mask_pixel_changes_leave_every_region_score_unchanged(self):
        spec, _, image = template_fixture()
        rng = np.random.default_rng(121)
        changed = image.copy()
        changed[spec.mask == 0] = rng.integers(0, 256, (np.count_nonzero(spec.mask == 0), 3), dtype=np.uint8)
        base = match_candidates(image, [spec], max_candidates=1)[0]
        actual = match_candidates(changed, [spec], max_candidates=1)[0]
        changed_template = IconTemplate("egg", changed, spec.mask, ANCHOR, spec.white_mask, spec.gold_mask)
        self.assertEqual(changed_template.template_id, spec.template_id)
        other = match_candidates(changed, [changed_template], max_candidates=1)[0]
        for key in ("score", "shell_score", "pattern_score", "composite_score"):
            self.assertAlmostEqual(base[key], actual[key], places=4)
            self.assertAlmostEqual(base[key], other[key], places=4)

    def test_white_and_gold_are_both_required_against_confusers(self):
        spec, _, image = template_fixture()
        yy, xx = np.indices(spec.mask.shape)
        t = ((xx * 5 + yy * 3) % 25).astype(np.uint8)
        terrain = np.stack((30 + t, 160 + t, 220 + t), axis=2)
        no_shell = image.copy()
        no_shell[spec.white_mask > 0] = terrain[spec.white_mask > 0]
        no_pattern = image.copy()
        no_pattern[spec.gold_mask > 0] = np.repeat((220 + t)[:, :, None], 3, axis=2)[spec.gold_mask > 0]
        boss = terrain.copy()
        cv2.circle(boss, (22, 22), 8, (165, 165, 165), -1)
        rabbit = np.full_like(image, (30, 65, 50))
        cv2.ellipse(rabbit, (22, 24), (8, 8), 0, 0, 360, (245, 245, 245), -1)
        cv2.ellipse(rabbit, (18, 13), (3, 8), -10, 0, 360, (240, 240, 240), -1)
        cv2.ellipse(rabbit, (26, 13), (3, 8), 10, 0, 360, (240, 240, 240), -1)
        cv2.circle(rabbit, (19, 23), 1, (40, 50, 40), -1)
        cv2.circle(rabbit, (25, 23), 1, (40, 50, 40), -1)
        rng = np.random.default_rng(15)
        confusers = {"yellow_terrain": terrain, "gold_boss": boss, "white_rabbit": rabbit,
                     "gold_without_shell": no_shell, "white_without_pattern": no_pattern,
                     "texture_noise": rng.integers(20, 230, image.shape, dtype=np.uint8),
                     "blank": np.full_like(image, 90)}
        for name, query in confusers.items():
            with self.subTest(name=name):
                self.assertEqual(match_candidates(query, [spec], calibration=SYNTHETIC_CALIBRATION), [])
        self.assertEqual(len(match_candidates(image, [spec], calibration=SYNTHETIC_CALIBRATION)), 1)

    def test_unfiltered_outputs_are_candidates_and_nonfinite_is_rejected(self):
        spec, _, image = template_fixture()
        rows = match_candidates(image, [spec])
        self.assertTrue(rows)
        self.assertTrue(all(r["status"] == "candidate" and r["calibration_id"] is None for r in rows))
        with mock.patch("src.perception.icons.baseline.cv2.matchTemplate",
                        return_value=np.array([[float("nan")]], np.float32)):
            self.assertEqual(match_candidates(image, [spec]), [])
        self.assertEqual(match_candidates(image[:5, :5], [spec]), [])
        self.assertEqual(match_candidates(image, [spec], max_candidates=0), [])
        with self.assertRaises(ValueError):
            match_candidates(image.astype(np.float32), [spec])
        with self.assertRaises(ValueError):
            match_candidates(image, [spec], max_candidates=-1)

    def test_two_icons_survive_and_multiple_templates_do_not_duplicate_marker(self):
        spec, _, _ = template_fixture()
        scene = place(spec, 3, 5, (100, 160))
        second = place(spec, 105, 55, (100, 160))
        scene[55:95, 105:149] = second[55:95, 105:149]
        rows = match_candidates(scene, [spec, spec], calibration=SYNTHETIC_CALIBRATION)
        self.assertEqual(len(rows), 2)
        self.assertEqual({tuple(row["center"]) for row in rows}, {(25.0, 27.0), (127.0, 77.0)})

    def test_no_runtime_or_input_import_during_matching_or_construction(self):
        spec, _, image = template_fixture()
        original_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.startswith(("pynput", "win32", "torch", "src.core", "src.interaction", "src.map.discovery_journal")):
                raise AssertionError(f"不允许导入运行时/输入依赖: {name}")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded):
            LegacyIconBaseline(ROOT)
            self.assertTrue(match_candidates(image, [spec]))


class ResizeTests(unittest.TestCase):
    def test_scale_is_explicit_and_resizing_excludes_boundary_background(self):
        spec, _, image = template_fixture(scales=(1.0, 0.75, 1.5))
        changed = image.copy()
        changed[spec.mask == 0] = (255, 0, 255)
        changed_spec = IconTemplate("egg", changed, spec.mask, ANCHOR, spec.white_mask, spec.gold_mask,
                                    supported_scales=spec.supported_scales)
        for scale in (0.75, 1.5):
            with self.subTest(scale=scale):
                a, b = resize_template(spec, scale), resize_template(changed_spec, scale)
                np.testing.assert_array_equal(a.template_bgr, b.template_bgr)
                np.testing.assert_array_equal(a.mask, b.mask)
                self.assertFalse(np.any((a.white_mask > 0) & (a.mask == 0)))
                self.assertFalse(np.any((a.gold_mask > 0) & (a.mask == 0)))
                self.assertEqual(a.anchor, ((22.0 + 0.5) * scale - 0.5,) * 2)
                scored = match_candidates(a.template_bgr, [a], calibration=SYNTHETIC_CALIBRATION)
                self.assertEqual(len(scored), 1)
                self.assertGreater(scored[0]["score"], 0.99)
                # 同一保守算子用于离线已裁出的模板局部像素，壳外改色不渗入。
                direct = resize_masked_pixels(image, spec.mask, spec.white_mask, spec.gold_mask,
                                              (a.mask.shape[1], a.mask.shape[0]))
                altered = resize_masked_pixels(changed, spec.mask, spec.white_mask, spec.gold_mask,
                                               (a.mask.shape[1], a.mask.shape[0]))
                for first, second in zip(direct, altered):
                    np.testing.assert_array_equal(first, second)
                for region, resized in ((spec.mask, a.mask), (spec.white_mask, a.white_mask), (spec.gold_mask, a.gold_mask)):
                    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                    coverage = cv2.resize(region.astype(np.float32) / 255,
                                          (a.mask.shape[1], a.mask.shape[0]), interpolation=interpolation)
                    self.assertTrue(np.all(coverage[resized > 0] >= 1 - 1e-6))
        self.assertIs(resize_template(spec, 1.0), spec)
        with self.assertRaises(ValueError):
            resize_template(spec, 0.6)
        with self.assertRaises(ValueError):
            resize_template(resize_template(spec, 0.75), 1.5)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image, self.foreground = egg_fixture()
        self.frame_path = self.root / "frame-001.png"
        ok, image_bytes = cv2.imencode(".png", self.image)
        self.assertTrue(ok)
        self.frame_path.write_bytes(image_bytes.tobytes())
        self.mask_path = self.root / "reviewed.png"
        ok, mask_bytes = cv2.imencode(".png", self.foreground)
        self.assertTrue(ok)
        self.mask_path.write_bytes(mask_bytes.tobytes())

    def build(self, output="model", **kwargs):
        options = dict(foreground_mask_path=self.mask_path, encounter_id="synthetic-encounter",
                       frame_sequence=1, reference_status="stable-shell")
        options.update(kwargs)
        return prepare_template(self.frame_path, (0, 0, 44, 40), ANCHOR, self.root / output, **options)

    def test_round_trip_hashes_preview_masks_and_no_calibration_claim(self):
        path = self.build()
        spec = load_template(path.parent)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(spec.version, BASELINE_VERSION)
        self.assertEqual(spec.anchor, ANCHOR)
        self.assertIsNone(data["calibration"])
        self.assertEqual(data["source"]["independent_encounters"], 1)
        self.assertEqual(data["source"]["sha256"], hashlib.sha256(self.frame_path.read_bytes()).hexdigest())
        for record in data["assets"].values():
            blob = (path.parent / record["path"]).read_bytes()
            self.assertEqual(record["sha256"], hashlib.sha256(blob).hexdigest())
        self.assertEqual(load_template(path).template_id, spec.template_id)
        self.assertEqual(len(match_candidates(self.image, [spec], calibration=SYNTHETIC_CALIBRATION)), 1)
        rgba = cv2.imdecode(np.frombuffer((path.parent / "template_rgba.png").read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(rgba[:, :, 3], spec.mask)
        self.assertGreater(np.count_nonzero(rgba[:, :, 3]), np.count_nonzero(spec.gold_mask))

    def test_all_assets_including_preview_are_checked(self):
        path = self.build()
        preview = path.parent / "comparison.png"
        preview.write_bytes(preview.read_bytes() + b"altered")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            load_template(path)

    def test_manifest_paths_and_versions_fail_closed(self):
        path = self.build()
        original = json.loads(path.read_text(encoding="utf-8"))
        altered = json.loads(json.dumps(original))
        altered["assets"]["white_mask"]["path"] = "../reviewed.png"
        path.write_text(json.dumps(altered), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_template(path)
        original["version"] = "unknown-version"
        path.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_template(path)

    def test_builder_never_overwrites_and_rejects_insufficient_review_evidence(self):
        self.build()
        with self.assertRaises(FileExistsError):
            self.build()
        with self.assertRaises(ValueError):
            self.build("uncertain", reference_status="uncertain")
        self.assertFalse((self.root / "uncertain").exists())
        with self.assertRaises(ValueError):
            self.build("excluded", reference_status="insufficient")
        self.assertFalse((self.root / "excluded").exists())

    def test_crop_anchor_is_retained_from_arbitrary_frame_location(self):
        scene = np.full((90, 120, 3), 25, np.uint8)
        scene[28:68, 57:101] = self.image
        ok, data = cv2.imencode(".png", scene)
        self.assertTrue(ok)
        self.frame_path.write_bytes(data.tobytes())
        path = prepare_template(self.frame_path, (57, 28, 101, 68), (79, 50), self.root / "translated",
                                foreground_mask_path=self.mask_path, encounter_id="synthetic-encounter",
                                frame_sequence=1, reference_status="stable-shell")
        spec = load_template(path)
        self.assertEqual(spec.anchor, ANCHOR)
        self.assertEqual(spec.metadata["source"]["roi_xyxy"], [57, 28, 101, 68])
        self.assertEqual(match_candidates(scene, [spec], max_candidates=1)[0]["center"], [79.0, 50.0])


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.confirmer = TemporalConfirmer(TemporalPolicy(SYNTHETIC_CALIBRATION, 2, 1.0, 5.0))

    def update(self, frame_id, timestamp, rows=None, epoch="route-1", visibility="visible"):
        return self.confirmer.update([candidate()] if rows is None else rows,
                                     source_frame_id=frame_id, timestamp=timestamp,
                                     route_epoch=epoch, visibility=visibility)

    def test_unique_sources_required_and_tracker_mode_has_no_shortcut(self):
        first = self.update("a", 1)
        self.assertEqual(first["status"], "candidate")
        duplicate = self.update("a", 1.1)
        self.assertEqual(duplicate["reason"], "duplicate_source_frame")
        self.assertEqual(duplicate["unique_frames"], 1)
        second = self.update("b", 1.2)
        self.assertEqual(second["status"], "confirmed")
        self.assertEqual(second["evidence_frame_ids"], ["a", "b"])
        forged = {"label": "egg", "mode": "confirmed", "status": "confirmed", "center": [30, 40]}
        self.assertEqual(self.update("c", 1.3, [forged])["status"], "no_candidate")

    def test_visibility_unknown_neither_votes_positive_nor_negative(self):
        self.update("a", 1)
        unknown = self.update("u", 1.3, [], visibility="unknown")
        self.assertEqual(unknown["status"], "unknown")
        self.assertEqual(unknown["unique_frames"], 1)
        duplicate_unknown = self.update("u", 1.4)
        self.assertEqual(duplicate_unknown["unique_frames"], 1)
        self.assertEqual(self.update("b", 1.6)["status"], "confirmed")
        expired = self.update("hidden", 3.0, visibility="hidden")
        self.assertEqual(expired["status"], "unknown")
        self.assertEqual(expired["unique_frames"], 0)
        self.assertEqual(self.update("c", 3.1)["status"], "candidate")

    def test_gap_epoch_visible_absence_and_out_of_order_reset_or_ignore(self):
        self.update("a", 1)
        self.assertEqual(self.update("old", 0.9)["reason"], "non_increasing_source_timestamp")
        after_gap = self.update("b", 3)
        self.assertEqual(after_gap["unique_frames"], 1)
        self.assertEqual(after_gap["reason"], "gap_reset")
        self.assertEqual(self.update("c", 3.2)["status"], "confirmed")
        self.assertEqual(self.update("d", 3.3, [candidate(score=0.1)])["status"], "no_candidate")
        self.assertEqual(self.update("e", 3.4)["unique_frames"], 1)
        new_route = self.update("a", 0.1, epoch="route-2")
        self.assertEqual(new_route["unique_frames"], 1)
        self.assertEqual(new_route["reason"], "route_epoch_reset")
        self.assertEqual(self.update("f", 0.2, epoch="route-2")["status"], "confirmed")

    def test_multiple_markers_or_labels_report_conflict_without_arbitrary_selection(self):
        self.update("a", 1)
        conflicting = self.update("b", 1.2, [candidate(), candidate((80, 80))])
        self.assertEqual(conflicting["status"], "conflict")
        self.assertEqual(conflicting["unique_frames"], 0)
        conflict_label = self.update("c", 1.3, [candidate(), candidate(label="puzzle")])
        self.assertEqual(conflict_label["status"], "conflict")
        duplicate_templates = self.update("d", 1.4, [candidate(), candidate((31, 41))])
        self.assertEqual(duplicate_templates["unique_frames"], 1)
        moved = self.update("e", 1.5, [candidate((80, 80))])
        self.assertEqual(moved["unique_frames"], 1)
        self.assertEqual(moved["status"], "candidate")

    def test_evidence_list_is_capped_after_100_votes_without_recounting_old_ids(self):
        self.confirmer = TemporalConfirmer(TemporalPolicy(SYNTHETIC_CALIBRATION, 3, 1.0, 5.0))
        for index in range(100):
            report = self.update(f"vote-{index}", index / 100)
            self.assertEqual(report["unique_frames"], min(index + 1, 3))
            self.assertEqual(len(self.confirmer._frames), min(index + 1, 3))
            self.assertEqual(report["status"], "candidate" if index < 2 else "confirmed")
        self.assertEqual(report["evidence_frame_ids"], ["vote-97", "vote-98", "vote-99"])
        self.assertEqual(len(self.confirmer._seen), 100)
        repeated = self.update("vote-0", 1.0)
        self.assertEqual(repeated["reason"], "duplicate_source_frame")
        self.assertEqual(repeated["evidence_frame_ids"], report["evidence_frame_ids"])
        for frame_id, timestamp in (("same-time", 0.99), ("older-time", 0.98)):
            stale = self.update(frame_id, timestamp)
            self.assertEqual(stale["reason"], "non_increasing_source_timestamp")
            self.assertEqual(stale["evidence_frame_ids"], report["evidence_frame_ids"])
        fresh = self.update("fresh", 1.01)
        self.assertEqual(fresh["status"], "confirmed")
        self.assertEqual(fresh["evidence_frame_ids"], ["vote-98", "vote-99", "fresh"])

    def exhaust_source_budget(self):
        for index in range(9998):
            self.update(f"source-{index}", index / 1000, visibility="unknown")
        before_limit = self.update("source-9998", 9.998)
        self.assertEqual(before_limit["status"], "candidate")
        self.assertEqual(before_limit["unique_frames"], 1)
        # 这一票本可确认，但达到预算必须先清空证据并停止确认。
        return self.update("source-9999", 9.999)

    def test_source_budget_exhaustion_clears_evidence_and_latches_without_eviction(self):
        exhausted = self.exhaust_source_budget()
        self.assertEqual(exhausted["status"], "unknown")
        self.assertEqual(exhausted["reason"], "source_budget_exhausted")
        self.assertEqual(exhausted["unique_frames"], 0)
        self.assertEqual(exhausted["evidence_frame_ids"], [])
        self.assertIsNone(exhausted["label"])
        self.assertIsNone(exhausted["candidate"])
        seen = self.confirmer._seen.copy()
        self.assertEqual(len(seen), 10000)
        for frame_id, timestamp, visibility in (
            ("overflow", 10.0, "visible"), ("source-0", 10.1, "visible"),
            ("backward", 0.0, "visible"), ("hidden", 100.0, "hidden"),
            ("after-gap", 101.0, "visible"),
        ):
            report = self.update(frame_id, timestamp, visibility=visibility)
            self.assertEqual(report["status"], "unknown")
            self.assertEqual(report["reason"], "source_budget_exhausted")
            self.assertEqual(report["unique_frames"], 0)
            self.assertEqual(self.confirmer._frames, [])
            self.assertEqual(self.confirmer._seen, seen)

    def test_source_capacity_restores_only_on_explicit_reset_or_epoch_change(self):
        for action in ("reset", "epoch"):
            with self.subTest(action=action):
                self.confirmer = TemporalConfirmer(TemporalPolicy(SYNTHETIC_CALIBRATION, 2, 1.0, 5.0))
                self.assertEqual(self.exhaust_source_budget()["reason"], "source_budget_exhausted")
                if action == "reset":
                    self.confirmer.reset()
                    self.assertEqual(self.confirmer._seen, set())
                    self.assertIsNone(self.confirmer._last_timestamp)
                epoch = "route-2" if action == "epoch" else "route-1"
                first = self.update("source-0", 0.0, epoch=epoch)
                self.assertEqual(first["status"], "candidate")
                self.assertEqual(first["unique_frames"], 1)
                self.assertEqual(self.confirmer._seen, {"source-0"})
                same_time = self.update("same-time", 0.0, epoch=epoch)
                self.assertEqual(same_time["reason"], "non_increasing_source_timestamp")
                self.assertEqual(same_time["unique_frames"], 1)
                confirmed = self.update("source-1", 0.1, epoch=epoch)
                self.assertEqual(confirmed["status"], "confirmed")
                self.assertEqual(confirmed["evidence_frame_ids"], ["source-0", "source-1"])

    def test_invalid_policy_has_no_silent_default_thresholds(self):
        with self.assertRaises(ValueError):
            MatchCalibration("", 0.5, 0.5, 0.5)
        for required in (1, 129, True):
            with self.subTest(required=required):
                with self.assertRaises(ValueError):
                    TemporalPolicy(SYNTHETIC_CALIBRATION, required, 1.0, 5.0)
        self.assertEqual(TemporalPolicy(SYNTHETIC_CALIBRATION, 128, 1.0, 5.0).min_unique_frames, 128)
        with self.assertRaises(ValueError):
            self.update("a", float("nan"))


class LegacyAdapterTests(unittest.TestCase):
    def test_lazy_adapter_keeps_raw_areas_distinct_from_scores_and_reports_sources(self):
        with mock.patch.object(LegacyIconBaseline, "_load", side_effect=AssertionError("构造时不能加载")):
            baseline = LegacyIconBaseline(ROOT)
        baseline._functions = {
            "detect_special_minimap": lambda frame: [SimpleNamespace(center=(20, 20), mode="clear", confidence=0.3)],
            "detect_world_marker": lambda frame: [((10, 10), 71)],
            "_egg_shells": lambda crop, scale: [((12, 13), 123, 47, (2, 3, 20, 25))],
            "_puzzle_rabbits": lambda crop, scale: [],
            "minimap_icon_geometry": lambda width, height: ((30, 30), 20),
        }
        baseline._actual = None
        baseline._load_errors = [{"source": "ActualSpecialKiboDetector", "error": "missing test resource"}]
        rows = baseline.detect(np.full((80, 80, 3), 60, np.uint8))
        self.assertEqual(rows["labels"], ["egg", "special"])
        self.assertEqual(len(rows["errors"]), 1)
        egg = next(row for row in rows["detections"] if row["label"] == "egg")
        self.assertIsNone(egg["score"])
        self.assertEqual(egg["raw_evidence"]["gold_area_pixels"], 47)
        self.assertEqual(egg["raw_evidence"]["area_origin"], "measured_connected_components")
        world = next(row for row in rows["detections"] if row["source"] == "detect_world_marker")
        self.assertIsNone(world["score"])
        self.assertEqual(world["raw_evidence"], {"pad_area_pixels": 71})
        self.assertTrue(all(row["status"] == "candidate" for row in rows["detections"]))
        json.dumps(rows, allow_nan=False)

    def test_source_failure_is_not_an_empty_success(self):
        baseline = LegacyIconBaseline(ROOT)
        baseline._functions = {
            "detect_special_minimap": mock.Mock(side_effect=RuntimeError("synthetic source failure")),
            "detect_world_marker": lambda frame: [], "_egg_shells": lambda crop, scale: [],
            "_puzzle_rabbits": lambda crop, scale: [],
            "minimap_icon_geometry": lambda width, height: ((30, 30), 20),
        }
        result = baseline.detect(np.full((80, 80, 3), 60, np.uint8))
        self.assertEqual(result["errors"][0]["source"], "detect_special_minimap")
        self.assertEqual(result["sources"][0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
