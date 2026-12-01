"""实验轨几何、颜色、负样本与采集时间门控；模板自检不代表实机准确率。"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.image.character_heading import CharacterHeading
from src.image.character_heading_experimental import ExperimentalCharacterHeadingReader
from src.image.detection_assets import read_image
from src.image.minimap_locator import minimap_frame

ROOT = Path(__file__).resolve().parents[1]


def embed(ref, background=(0, 0, 0)):
    crop = np.full((65, 65, 3), background, np.uint8)
    h, w = ref.shape[:2]
    region = crop[32-h//2:32-h//2+h, 32-w//2:32-w//2+w]
    hit = ref[:, :, 3] > 0
    region[hit] = ref[:, :, :3][hit]
    return crop


def frame_for(crop, height=1080, width=1920):
    frame = np.zeros((height, width, 3), np.uint8)
    x, y = minimap_frame(width, height).center_px
    radius = max(12, round(32*height/1080.))
    frame[y-radius:y+radius+1, x-radius:x+radius+1] = cv2.resize(crop, (2*radius+1, 2*radius+1))
    return frame


class ExperimentalGeometryTests(unittest.TestCase):
    def setUp(self):
        self.reader = ExperimentalCharacterHeadingReader(ROOT)
        self.ref = read_image(ROOT/"assets/map/minimap_arrow_south.png", cv2.IMREAD_UNCHANGED)

    def test_four_cardinals_have_correct_tip_and_non_adjacent_margin(self):
        for turns, heading in ((0, 270.), (1, 0.), (2, 90.), (3, 180.)):
            with self.subTest(heading=heading):
                result = self.reader._extract_heading_experimental(embed(np.rot90(self.ref, turns).copy()))
                self.assertEqual(result.heading, heading)
                self.assertGreaterEqual(result.direction_margin, .04)
                self.assertGreaterEqual(result.uncertainty_deg, 12.)

    def test_labeled_yellow_green_and_removed_negative(self):
        for name, expected in (("201_yellow_130", 130.), ("207_green_110", 110.), ("201_yellow_removed", None)):
            self.reader.reset()
            crop = read_image(ROOT/f"tests/fixtures/character_heading/{name}.png", cv2.IMREAD_COLOR)
            result = self.reader.read(frame_for(crop), source="minimap_arrow")
            if expected is None:
                self.assertIsNone(result.heading)
            else:
                self.assertIsNotNone(result.heading)
                self.assertLessEqual(abs((result.heading-expected+180.)%360.-180.), 15.)
            self.assertTrue(result.method.startswith("experimental"))

    def test_high_frequency_white_blue_green_shapes_never_bypass_color(self):
        for color in ((255, 255, 255), (255, 200, 70), (70, 255, 100), (255, 0, 0)):
            ref = self.ref.copy()
            ref[:, :, :3] = color
            crop = embed(ref, (66, 168, 205))
            self.assertIsNone(self.reader._extract_heading_experimental(crop).heading)

    def test_center_background_competition_and_occlusion_reject(self):
        crop = embed(self.ref)
        opposite = embed(np.rot90(self.ref, 2).copy())
        cases = [np.roll(crop, 15, axis=1), np.maximum(crop, opposite),
                 np.full((65, 65, 3), (100, 240, 255), np.uint8)]
        occluded = crop.copy(); occluded[20:46, 20:46] = 0
        cases.append(occluded)
        for index, image in enumerate(cases):
            with self.subTest(index=index):
                self.assertIsNone(self.reader._extract_heading_experimental(image).heading)

    def test_yellow_terrain_shapes_are_not_heading(self):
        for shape in ("square", "circle", "triangle", "wheat"):
            crop = np.full((65, 65, 3), (66, 168, 205), np.uint8)
            color = (80, 235, 255)
            if shape == "square": cv2.rectangle(crop, (24, 24), (40, 40), color, -1)
            elif shape == "circle": cv2.circle(crop, (32, 32), 10, color, -1)
            elif shape == "triangle": cv2.fillConvexPoly(crop, np.array([[32, 22], [23, 39], [41, 39]], np.int32), color)
            else:
                for x in (20, 26, 32, 38, 44): cv2.line(crop, (x, 23), (x+3, 42), color, 2)
            self.assertIsNone(self.reader._extract_heading_experimental(crop).heading)

    def test_pollution_and_empty_layers_skip_matcher_and_highpass(self):
        # v220 污染但 v235 为空，不能让后者低分覆盖真实污染原因。
        for color, expected_gates in (((100, 240, 255), ("background_contamination", "background_contamination")),
                                      ((80, 180, 225), ("background_contamination", "foreground_pixels")),
                                      ((0, 0, 0), ("foreground_pixels", "foreground_pixels"))):
            with self.subTest(color=color):
                crop = np.full((65, 65, 3), color, np.uint8)
                with patch.object(self.reader._matcher, "_match_foreground", wraps=self.reader._matcher._match_foreground) as matcher, \
                        patch("src.image.character_heading_experimental.cv2.morphologyEx", wraps=cv2.morphologyEx) as highpass:
                    result = self.reader.read(frame_for(crop), source="minimap_arrow")
                matcher.assert_not_called()
                highpass.assert_not_called()
                self.assertIsNone(result.heading)
                diagnostic = self.reader.last_diagnostics
                self.assertEqual(diagnostic["failed_gate"], expected_gates[0])
                for name, gate in zip(("v220", "v235"), expected_gates):
                    layer = diagnostic["layers"][name]
                    self.assertEqual(layer["failed_gate"], gate)
                    self.assertIsNone(layer["candidate_heading"])
                    self.assertIsNone(layer["score"])
                if "background_contamination" in expected_gates:
                    self.assertIn("污染", result.reason)

    def test_identical_layers_reuse_matching_and_keep_acceptance(self):
        ref = self.ref.copy()
        ref[:, :, :3] = (100, 200, 255)
        with patch.object(self.reader._matcher, "_match_foreground", wraps=self.reader._matcher._match_foreground) as matcher, \
                patch("src.image.character_heading_experimental.cv2.morphologyEx", wraps=cv2.morphologyEx) as highpass:
            result = self.reader._extract_heading_experimental(embed(ref))
        self.assertEqual(result.heading, 270.)
        self.assertEqual(matcher.call_count, 1)
        self.assertEqual(highpass.call_count, 1)
        self.assertEqual(self.reader.last_diagnostics["layers"]["v235"]["reused_from"], "v220")

    def test_layer_failures_keep_raw_candidate_and_center_evidence(self):
        # 构造共享核返回的独立证据；低分与方向竞争不能被一个总括原因吞掉。
        low = CharacterHeading(score=.79, direction_margin=.08, center=(35., 32.), reason="形状分数不足")
        ambiguous = CharacterHeading(score=.9, direction_margin=.039, center=(32., 32.), reason="方向竞争")
        raw = {"candidate_heading": 130., "failed_gate": "score", "center_gate": {"tolerance_px": 4.}}
        if hasattr(low, "diagnostics"):
            low = replace(low, diagnostics=deepcopy(raw))
            ambiguous = replace(ambiguous, diagnostics={"candidate_heading": 110., "failed_gate": "direction_margin"})
        crop = embed(self.ref)
        crop[0, 0] = (80, 180, 225)  # 仅 v220 有此像素，保证两个层独立匹配。
        with patch.object(self.reader._matcher, "_match_foreground", side_effect=[low, ambiguous]), \
                patch("src.image.character_heading_experimental.cv2.morphologyEx", wraps=cv2.morphologyEx) as highpass:
            result = self.reader._extract_heading_experimental(crop)
        self.assertIsNone(result.heading)
        highpass.assert_not_called()
        layers = self.reader.last_diagnostics["layers"]
        self.assertEqual(layers["v220"]["failed_gate"], "score")
        self.assertEqual(layers["v235"]["failed_gate"], "direction_margin")
        self.assertEqual(layers["v220"]["center"], (35., 32.))
        if hasattr(low, "diagnostics"):
            self.assertEqual(layers["v220"]["candidate_heading"], 130.)
            layers["v220"]["matcher"]["center_gate"]["tolerance_px"] = 99.
            self.assertEqual(low.diagnostics, raw)
            self.assertEqual(result.diagnostics["layers"]["v220"]["matcher"]["center_gate"]["tolerance_px"], 4.)

    def test_direction_and_high_frequency_gates_remain_distinct(self):
        for difference, gate, method in ((15., "direction_conflict", "experimental_direction_conflict"),
                                         (0., "high_frequency", "experimental_highpass_rejected")):
            with self.subTest(gate=gate):
                results = [CharacterHeading(heading=heading, score=.9, direction_margin=.1, center=(32., 32.))
                           for heading in (270., 270.+difference)]
                crop = embed(self.ref)
                crop[0, 0] = (80, 180, 225)
                with patch.object(self.reader._matcher, "_match_foreground", side_effect=results), \
                        patch("src.image.character_heading_experimental.cv2.morphologyEx", return_value=np.zeros((65, 65, 3), np.uint8)) as highpass:
                    result = self.reader._extract_heading_experimental(crop)
                self.assertIsNone(result.heading)
                self.assertEqual(result.method, method)
                diagnostics = self.reader.last_diagnostics
                self.assertEqual(diagnostics["failed_gate"], gate)
                self.assertEqual(diagnostics["highlight_difference_deg"], difference)
                self.assertTrue(all(layer["accepted"] for layer in diagnostics["layers"].values()))
                self.assertEqual(highpass.call_count, int(difference == 0.))

    def test_exceptions_propagate_no_internal_legacy_call_or_fallback(self):
        self.assertFalse(hasattr(self.reader, "legacy_reader"))
        with patch.object(self.reader, "_extract_heading_experimental", side_effect=RuntimeError("raw fail")):
            with self.assertRaises(RuntimeError):
                self.reader.read(frame_for(embed(self.ref)), source="minimap_arrow")
        self.assertIsNone(self.reader.read(frame_for(embed(self.ref)), source="bigmap_arrow", center=(100, 100)).heading)

    def test_invalid_or_clipped_frame_resets_state(self):
        for frame in (None, np.zeros((65, 65), np.uint8), np.zeros((65, 65, 3), np.float32)):
            self.assertIsNone(self.reader.read(frame, source="minimap_arrow").heading)
        self.assertIsNone(self.reader.read(np.zeros((1080, 1920, 3), np.uint8), source="minimap_arrow", center=(0, 0)).heading)


class ExperimentalTemporalTests(unittest.TestCase):
    def setUp(self):
        self.clock = [100.]
        self.reader = ExperimentalCharacterHeadingReader(ROOT, clock=lambda: self.clock[0])

    def read(self, heading, captured_at=None):
        self.reader.set_context(captured_at=captured_at)
        result = CharacterHeading(heading=heading, score=.9, uncertainty_deg=15., method="measured")
        return self.reader._gate_temporal(result)

    def test_capture_time_not_processing_speed_controls_rate(self):
        self.assertEqual(self.read(0., 1.).heading, 0.)
        result = self.read(100., 1.01)
        self.assertIsNone(result.heading)
        self.assertIn("temporal_jump", result.method)
        self.assertGreaterEqual(result.uncertainty_deg, 100.)
        diagnostics = self.reader.last_diagnostics
        self.assertEqual(diagnostics["failed_gate"], "temporal_jump")
        self.assertEqual(diagnostics["failure_source"], "temporal")
        self.assertEqual(diagnostics["candidate_heading"], 100.)
        self.assertEqual(diagnostics["temporal"]["previous_heading"], 0.)
        self.assertIsNone(diagnostics["heading"])
        self.assertEqual(self.read(100., 1.5).heading, 100.)

    def test_wraparound_and_clock_injection_do_not_create_intermediate_angles(self):
        self.assertEqual(self.read(355.).heading, 355.)
        self.clock[0] += .1
        self.assertEqual(self.read(5.).heading, 5.)
        self.clock[0] += .01
        self.assertIsNone(self.read(180.).heading)
        self.assertEqual(self.reader._last_heading, 5.)

    def test_tp_reset_stale_gap_and_invalid_observation_reacquire(self):
        self.read(0., 1.)
        self.reader.reset("TP")
        self.assertEqual(self.read(180., 1.01).heading, 180.)
        self.assertEqual(self.read(0., 3.).heading, 0.)
        self.assertIsNone(self.read(None, 3.01).heading)
        self.assertEqual(self.read(180., 3.02).heading, 180.)

    def test_duplicate_backwards_nan_time_reject_and_reset(self):
        for timestamp in (1., .5, float("nan"), True):
            self.reader.reset()
            self.read(0., 1.)
            self.assertIsNone(self.read(90., timestamp).heading)
            self.assertIsNone(self.reader._last_heading)
            self.assertEqual(self.read(90., 2.).heading, 90.)


if __name__ == "__main__": unittest.main()
