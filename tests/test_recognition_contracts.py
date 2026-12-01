"""Offline recognition contracts: synthetic images, temporary assets, in-memory models."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from src.core import ocr as ocr_module
from src.core.geometry import Box
from src.core.ocr import OCREngine
from src.core.template_matcher import TemplateMatcher


def quad(x=1, y=2, width=8, height=6):
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


class MemoryModel:
    def __init__(self, results=None, error=None):
        self.results = [[]] if results is None else results
        self.error = error
        self.images = []

    def __call__(self, *_args, **_kwargs):
        raise AssertionError("The adapter must call .ocr, not __call__")

    def ocr(self, image):
        self.images.append(image.copy())
        if self.error:
            raise self.error
        return self.results


def fake_distribution(factory):
    package = types.ModuleType("onnxocr")
    package.__path__ = []
    module = types.ModuleType("onnxocr.onnx_paddleocr")
    module.ONNXPaddleOcr = factory
    package.onnx_paddleocr = module
    return patch.dict(sys.modules, {"onnxocr": package, "onnxocr.onnx_paddleocr": module})


class OCRContracts(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.engine = OCREngine(self.temp.name)
        self.frame = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)

    def attach(self, model):
        self.engine._ocr_model = model
        self.engine._initialized = True
        return model

    def test_lazy_status_snapshot_does_not_initialize(self):
        with fake_distribution(lambda **_kwargs: self.fail("status must not initialize")):
            status = self.engine.status
        self.assertEqual(status["initialization"], "not_initialized")
        self.assertFalse(status["available"])
        status["initialization"] = "changed"
        self.assertEqual(self.engine.status["initialization"], "not_initialized")

    def test_correct_distribution_and_local_constructor_options(self):
        calls = []
        model = MemoryModel()

        def factory(**kwargs):
            calls.append(kwargs)
            return model

        with fake_distribution(factory):
            self.assertTrue(self.engine.initialize())
            self.assertTrue(self.engine.initialize())
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["use_openvino"])
        self.assertFalse(calls[0]["use_angle_cls"])
        self.assertFalse(calls[0]["use_npu"])
        self.assertFalse(calls[0]["save_crop_res"])
        self.assertEqual(calls[0]["drop_score"], 0.0)
        self.assertEqual(self.engine.status["initialization"], "ready")

    def test_failure_is_queryable_cached_and_explicitly_retryable(self):
        calls = []
        model = MemoryModel()

        def factory(**_kwargs):
            calls.append(None)
            if len(calls) == 1:
                raise FileNotFoundError("local model missing")
            return model

        with fake_distribution(factory):
            self.assertEqual(self.engine.ocr(self.frame), [])
            status = self.engine.status
            self.assertEqual(status["initialization"], "failed")
            self.assertEqual(status["last_call"], "unavailable")
            self.assertIn("FileNotFoundError: local model missing", status["initialization_error"])
            self.assertEqual(self.engine.ocr(self.frame), [])
            self.assertEqual(len(calls), 1)
            self.assertTrue(self.engine.retry_initialization())
            self.assertEqual(self.engine.ocr(self.frame), [])
            self.assertTrue(self.engine.retry_initialization())
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.engine.status["last_call"], "empty")
        self.assertIsNone(self.engine.status["last_error"])
        self.assertIsNone(self.engine.status["initialization_error"])

    def test_concurrent_initialization_constructs_once(self):
        calls = []
        model = MemoryModel()

        def factory(**_kwargs):
            calls.append(None)
            time.sleep(0.02)
            return model

        with fake_distribution(factory), ThreadPoolExecutor(max_workers=8) as executor:
            models = list(executor.map(lambda _: self.engine._get_model(), range(16)))
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(candidate is model for candidate in models))

    def test_singleton_remains_compatible_and_thread_safe(self):
        calls = []
        engine_type = OCREngine

        def factory():
            calls.append(None)
            time.sleep(0.02)
            return engine_type(self.temp.name)

        with patch.object(ocr_module, "_OCR", None), patch.object(ocr_module, "OCREngine", factory):
            with ThreadPoolExecutor(max_workers=8) as executor:
                engines = list(executor.map(lambda _: ocr_module.get_ocr_engine(), range(16)))
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(engine is engines[0] for engine in engines))

    def test_nested_result_crop_offset_threshold_and_reading_order(self):
        model = self.attach(MemoryModel([[
            [quad(12, 3), (" right ", 0.95)],
            [quad(2, 4), ("left", 0.8)],
            [quad(3, 24), ("bottom", 0.9)],
            [quad(1, 1), ("low", 0.2)],
        ]]))
        boxes = self.engine.ocr(self.frame, box=Box(10, 8, 30, 40), threshold=0.8)
        self.assertEqual([box.name for box in boxes], ["left", "right", "bottom"])
        self.assertEqual((boxes[0].x, boxes[0].y, boxes[0].width, boxes[0].height), (12, 12, 8, 6))
        np.testing.assert_array_equal(model.images[0], self.frame[8:48, 10:40])
        self.assertEqual(self.engine.status["last_call"], "ok")

    def test_tuple_region_clamps_to_frame(self):
        model = self.attach(MemoryModel([[[quad(), ("text", 0.9)]]]))
        boxes = self.engine.ocr(self.frame, box=(70, 50, 50, 50))
        self.assertEqual((boxes[0].x, boxes[0].y), (71, 52))
        self.assertEqual(model.images[0].shape, (10, 10, 3))

    def test_fuzzy_literal_and_compiled_regex_filter_remain_supported(self):
        fix_dir = Path(self.temp.name) / "ocr_fix"
        fix_dir.mkdir()
        (fix_dir / "confusions.json").write_text(json.dumps({"O": ["0"]}), encoding="utf-8")
        self.engine = OCREngine(self.temp.name)
        self.attach(MemoryModel([[[quad(), ("f00", 0.9)], [quad(20), ("fOO", 0.8)]]]))
        self.assertEqual([b.name for b in self.engine.ocr(self.frame, match="fOO")], ["f00", "fOO"])
        import re
        self.assertEqual([b.name for b in self.engine.ocr(self.frame, match=re.compile("0+$"))], ["f00"])
        self.assertEqual(self.engine.ocr(self.frame, match="."), [])
        self.assertEqual(self.engine.status["last_call"], "empty")

    def test_empty_inputs_do_not_initialize(self):
        with fake_distribution(lambda **_kwargs: self.fail("invalid input must not initialize")):
            for frame, region in [(None, None), (np.zeros((0, 0, 3), np.uint8), None),
                                  (self.frame, (80, 60, 5, 5))]:
                with self.subTest(region=region):
                    self.assertEqual(self.engine.ocr(frame, box=region), [])
                    self.assertEqual(self.engine.status["last_call"], "empty_input")
        self.assertEqual(self.engine.status["initialization"], "not_initialized")

    def test_empty_results_and_inference_failure_are_distinct_and_recoverable(self):
        model = self.attach(MemoryModel(error=RuntimeError("inference failed")))
        self.assertEqual(self.engine.ocr(self.frame), [])
        self.assertEqual(self.engine.status["last_call"], "error")
        self.assertIn("inference failed", self.engine.status["last_error"])
        self.assertTrue(self.engine.status["available"])
        model.error = None
        for result in ([], [[]], [None], None):
            model.results = result
            with self.subTest(result=result):
                self.assertEqual(self.engine.ocr(self.frame), [])
                self.assertEqual(self.engine.status["last_call"], "empty")
                self.assertIsNone(self.engine.status["last_error"])

    def test_malformed_protocol_and_nonfinite_values_report_error(self):
        for result in ([1], [[[]]], [[[quad(), ("x", float("nan"))]]],
                       [[[quad(), ("x",)]]], [[[[[float("nan"), 0]] * 4, ("x", 0.9)]]]):
            with self.subTest(result=result):
                self.attach(MemoryModel(result))
                self.assertEqual(self.engine.ocr(self.frame), [])
                self.assertEqual(self.engine.status["last_call"], "error")
                self.assertIsNotNone(self.engine.status["last_error"])

    def test_inference_on_shared_model_is_serialized(self):
        gate = threading.Lock()

        class ConcurrentModel(MemoryModel):
            def ocr(model, image):
                if not gate.acquire(blocking=False):
                    raise RuntimeError("concurrent model access")
                try:
                    time.sleep(0.005)
                    return super().ocr(image)
                finally:
                    gate.release()

        model = self.attach(ConcurrentModel([[[quad(), ("text", 0.9)]]]))
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: self.engine.ocr(self.frame), range(16)))
        self.assertTrue(all(len(boxes) == 1 for boxes in results))
        self.assertEqual(len(model.images), 16)


class InstalledAdapterContracts(unittest.TestCase):
    """Use the installed .ocr and TextSystem adapters, fake only detector/recognizer."""

    @classmethod
    def setUpClass(cls):
        try:
            from onnxocr.onnx_paddleocr import ONNXPaddleOcr
        except ImportError as exc:
            raise unittest.SkipTest(f"onnxocr distribution unavailable: {exc}")
        cls.model_type = ONNXPaddleOcr

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.engine = OCREngine(self.temp.name)
        self.frame = np.full((40, 60, 3), 255, np.uint8)
        self.model = object.__new__(self.model_type)
        self.model.use_angle_cls = False
        self.model.drop_score = 0.0
        self.model.args = types.SimpleNamespace(det_box_type="quad", save_crop_res=False)
        self.engine._ocr_model = self.model
        self.engine._initialized = True

    def test_real_installed_adapter_nested_result_and_offset(self):
        crops = []
        self.model.text_detector = lambda _image: np.array([quad(2, 3, 10, 8)], dtype=np.float32)

        def recognize(images):
            crops.extend(images)
            return [("fixture", 0.92)]

        self.model.text_recognizer = recognize
        boxes = self.engine.ocr(self.frame, box=Box(10, 5, 30, 25), threshold=0.9)
        self.assertEqual(len(boxes), 1)
        self.assertEqual((boxes[0].x, boxes[0].y, boxes[0].width, boxes[0].height), (12, 8, 10, 8))
        self.assertEqual(boxes[0].name, "fixture")
        self.assertEqual(len(crops), 1)
        self.assertEqual(crops[0].shape, (8, 10, 3))

    def test_real_installed_adapter_no_detections_is_normal_empty(self):
        self.model.text_detector = lambda _image: np.empty((0, 4, 2), dtype=np.float32)
        self.model.text_recognizer = lambda _images: []
        self.assertEqual(self.engine.ocr(self.frame), [])
        self.assertEqual(self.engine.status["last_call"], "empty")
        self.assertIsNone(self.engine.status["last_error"])

    def test_real_installed_adapter_low_score_is_filtered_by_engine(self):
        self.model.text_detector = lambda _image: np.array([quad()], dtype=np.float32)
        self.model.text_recognizer = lambda _images: [("low", 0.3)]
        self.assertEqual(len(self.engine.ocr(self.frame, threshold=0.2)), 1)
        self.assertEqual(self.engine.ocr(self.frame, threshold=0.5), [])


class TemplateContracts(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.matcher = TemplateMatcher(self.temp.name)
        rng = np.random.default_rng(20261009)
        self.template = rng.integers(0, 256, size=(9, 11, 3), dtype=np.uint8)
        self.frame = rng.integers(0, 60, size=(60, 90, 3), dtype=np.uint8)
        self.frame[4:13, 5:16] = self.template
        self.frame[4:13, 5:16, 0] //= 2  # Earlier scanning hit is weaker.
        self.frame[38:47, 65:76] = self.template
        self.assertTrue(cv2.imwrite(str(Path(self.temp.name) / "icon.png"), self.template))

    def test_find_one_selects_late_global_maximum(self):
        box = self.matcher.find_one(self.frame, "icon", threshold=0.7)
        self.assertIsNotNone(box)
        self.assertEqual((box.x, box.y), (65, 38))
        self.assertGreater(box.confidence, 0.99)

    def test_limit_applies_after_ranking_and_preserves_multipoint_matches(self):
        all_boxes = self.matcher.find_feature(self.frame, "icon", threshold=0.7)
        self.assertEqual([(b.x, b.y) for b in all_boxes], [(65, 38), (5, 4)])
        for limit in (1, 2, 3):
            limited = self.matcher.find_feature(self.frame, "icon", threshold=0.7, limit=limit)
            self.assertEqual([b.to_dict() for b in limited], [b.to_dict() for b in all_boxes[:limit]])

    def test_single_match_allocates_only_one_box(self):
        with patch("src.core.template_matcher.Box", wraps=Box) as box_type:
            boxes = self.matcher.find_feature(self.frame, "icon", threshold=0.0, limit=1)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(box_type.call_count, 1)

    def test_region_and_gray_mode_preserve_absolute_coordinates(self):
        for region in (Box(60, 30, 25, 25), (60, 30, 25, 25)):
            with self.subTest(region=region):
                box = self.matcher.find_one(self.frame, "icon", box=region, use_gray_scale=True)
                self.assertEqual((box.x, box.y), (65, 38))

    def test_feature_lists_choose_global_best_and_global_limit(self):
        rng = np.random.default_rng(20261010)
        other = rng.integers(0, 256, size=(8, 10, 3), dtype=np.uint8)
        self.frame[18:26, 30:40] = other
        self.frame[18:26, 30:40, 0] //= 2
        self.assertTrue(cv2.imwrite(str(Path(self.temp.name) / "other.png"), other))
        names = ["missing", "other", "icon"]
        box = self.matcher.find_one(self.frame, names)
        self.assertEqual((box.name, box.x, box.y), ("icon", 65, 38))
        all_boxes = self.matcher.find_feature(self.frame, names)
        self.assertEqual(len(all_boxes), 3)
        self.assertEqual(all_boxes[0].name, "icon")
        limited = self.matcher.find_feature(self.frame, names, limit=2)
        self.assertEqual([b.to_dict() for b in limited], [b.to_dict() for b in all_boxes[:2]])
        self.assertIsNone(self.matcher.find_one(self.frame, []))
        self.assertEqual(self.matcher.find_feature(self.frame, ()), [])

    def test_no_hit_missing_template_empty_and_small_regions(self):
        self.assertIsNone(self.matcher.find_one(self.frame, "icon", threshold=1.01))
        self.assertIsNone(self.matcher.find_one(self.frame, "missing"))
        self.assertIsNone(self.matcher.find_one(None, "icon"))
        self.assertEqual(self.matcher.find_feature(np.zeros((0, 0, 3), np.uint8), "icon"), [])
        self.assertIsNone(self.matcher.find_one(self.frame, "icon", box=(1, 1, 3, 3)))

    def test_equal_scores_keep_scan_order_and_all_points(self):
        score_map = np.array([[0.8, 0.9], [0.9, 0.75]], dtype=np.float32)
        with patch("src.core.template_matcher.cv2.matchTemplate", return_value=score_map):
            boxes = self.matcher.find_feature(self.frame, "icon", threshold=0.7)
            single = self.matcher.find_one(self.frame, "icon", threshold=0.7)
        self.assertEqual([(b.x, b.y) for b in boxes], [(1, 0), (0, 1), (0, 0), (1, 1)])
        self.assertEqual((single.x, single.y), (1, 0))

    def test_coco_variance_search_and_explicit_region_priority(self):
        self.matcher._templates["coco"] = [{"file": "icon.png", "bbox": (0, 0, 11, 9),
                                            "coco_pos": (60, 33, 11, 9)}]
        box = self.matcher.find_one(self.frame, "coco", horizontal_variance=0.15, vertical_variance=0.2)
        self.assertEqual((box.x, box.y), (65, 38))
        box = self.matcher.find_one(self.frame, "coco", box=Box(0, 0, 30, 25))
        self.assertEqual((box.x, box.y), (5, 4))


class OverrideContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the real module without package-level runtime/UI side effects or OS input.
        mouse = types.ModuleType("src.interaction.mouse")
        mouse.run_at_window_pos = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("OS input forbidden"))
        path = Path(__file__).resolve().parents[1] / "src/core/base_mixin/framework_override_mixin.py"
        spec = importlib.util.spec_from_file_location("recognition_contract_override", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"src.interaction.mouse": mouse}):
            spec.loader.exec_module(module)

        class Sink:
            def find_feature(self, **kwargs):
                self.received = kwargs
                return kwargs

            def find_one(self, **kwargs):
                self.received = kwargs
                return kwargs

        class Task(module.FrameworkOverrideMixin, Sink):
            def get_feature_by_resolution(self, name):
                return name + "_2k"

        cls.task_type = Task
        cls.mixin_type = module.FrameworkOverrideMixin

    def test_find_feature_passes_every_parameter_by_keyword(self):
        task = self.task_type()
        frame = np.zeros((5, 7, 3), np.uint8)
        box = Box(1, 2, 3, 4)
        processor, template, mask = object(), object(), object()
        supplied = dict(horizontal_variance=0.11, vertical_variance=0.22, threshold=0.83,
                        use_gray_scale=True, x=0.1, y=0.2, to_x=0.8, to_y=0.9,
                        width=0.5, height=0.6, box=box, canny_lower=10, canny_higher=20,
                        frame_processor=processor, template=template, match_method=cv2.TM_CCORR_NORMED,
                        screenshot=True, mask_function=mask, frame=frame, limit=3, target_height=77)
        result = task.find_feature(feature_name="icon", **supplied)
        self.assertEqual(result.pop("feature_name"), "icon_2k")
        self.assertEqual(result.keys(), supplied.keys())
        for key, value in supplied.items():
            if key in ("frame", "box", "frame_processor", "template", "mask_function"):
                self.assertIs(result[key], value)
            else:
                self.assertEqual(result[key], value)

    def test_feature_alias_and_name_lists_remain_mapped(self):
        task = self.task_type()
        result = task.find_feature(feature=["first", "second"])
        self.assertEqual(result["feature_name"], ["first_2k", "second_2k"])
        with self.assertRaises(ValueError):
            task.find_feature()

    def test_find_one_passes_every_parameter_by_keyword(self):
        task = self.task_type()
        supplied = dict(horizontal_variance=0.1, vertical_variance=0.2, threshold=0.9,
                        use_gray_scale=True, box=Box(1, 2, 3, 4), canny_lower=11, canny_higher=22,
                        frame_processor=object(), template=object(), mask_function=object(),
                        frame=np.zeros((3, 4, 3), np.uint8), match_method=cv2.TM_CCORR_NORMED,
                        screenshot=True, limit=1, target_height=88)
        result = task.find_one(feature="icon", **supplied)
        self.assertEqual(result.pop("feature_name"), "icon_2k")
        self.assertEqual(result.keys(), supplied.keys())
        for key, value in supplied.items():
            self.assertIs(result[key], value)

    def test_find_one_maps_each_feature_once(self):
        task = self.task_type()
        result = task.find_one(feature_name=["first", "second"])
        self.assertEqual(result["feature_name"], ["first_2k", "second_2k"])

    def test_find_one_alias_validation(self):
        task = self.task_type()
        with self.assertRaises(ValueError):
            task.find_one()
        with self.assertRaises(ValueError):
            task.find_one(feature="icon", feature_name="other")


class TaskRecognitionIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.task_engine import BaseTask
        OverrideContracts.setUpClass()
        cls.base_type = BaseTask
        mixin = OverrideContracts.mixin_type

        class Task(mixin, BaseTask):
            def get_feature_by_resolution(self, name):
                return name + "_2k"

        cls.task_type = Task
        from src.core.config import Config
        from src.core.capture import ScreenCapture
        from src.core.interaction import NativeInteraction
        forbidden = AssertionError("Configuration/capture/input construction forbidden")
        with patch.object(Config, "__init__", side_effect=forbidden), \
                patch.object(ScreenCapture, "__init__", side_effect=forbidden), \
                patch.object(NativeInteraction, "__init__", side_effect=forbidden):
            from src.core.base_game_task import BaseGameTask
        cls.game_task_type = BaseGameTask

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.engine = OCREngine(self.temp.name)
        self.matcher = TemplateMatcher(self.temp.name)
        # No BaseTask constructor: no configuration access or OS channel construction.
        self.task = object.__new__(self.task_type)
        self.task._dependency_lock = threading.RLock()
        self.task._ocr_engine = self.engine
        self.task._template_matcher = self.matcher
        self.task.frame = np.full((200, 300, 3), 17, np.uint8)
        self.task.metadata_only = True
        self.frame = np.full((60, 80, 3), 255, np.uint8)
        self.task.next_frame = lambda: self.fail("Explicit frame must not trigger OS capture")
        self.model = MemoryModel([[[quad(2, 3, 10, 8), ("text", 0.9)]]])
        self.engine._ocr_model = self.model
        self.engine._initialized = True

    def test_legacy_ocr_ratios_use_explicit_frame_dimensions(self):
        boxes = self.task.ocr(frame=self.frame, x=0.25, y=0.2, to_x=0.75, to_y=0.8,
                              match="text", threshold=0.8)
        self.assertEqual((boxes[0].x, boxes[0].y), (22, 15))
        self.assertEqual(self.model.images[0].shape, (36, 40, 3))

    def test_legacy_ocr_explicit_box_beats_ratios_and_unknown_keyword_rejected(self):
        boxes = self.task.ocr(frame=self.frame, box=Box(10, 5, 30, 25), x=0.8, y=0.8)
        self.assertEqual((boxes[0].x, boxes[0].y), (12, 8))
        with self.assertRaises(TypeError):
            self.task.ocr(frame=self.frame, unknown_parameter=True)

    def test_ocr_target_height_restores_coordinates(self):
        boxes = self.task.ocr(frame=self.frame, box=Box(10, 5, 30, 20), target_height=40)
        self.assertEqual(self.model.images[0].shape, (40, 60, 3))
        self.assertEqual((boxes[0].x, boxes[0].y, boxes[0].width, boxes[0].height), (11, 7, 5, 4))
        self.assertEqual(boxes[0].name, "text")
        self.assertAlmostEqual(boxes[0].confidence, 0.9)

    def test_framework_to_basetask_to_real_matcher_default_chain(self):
        rng = np.random.default_rng(20261009)
        template = rng.integers(0, 256, size=(7, 9, 3), dtype=np.uint8)
        frame = np.zeros((40, 70, 3), dtype=np.uint8)
        frame[20:27, 40:49] = template
        self.assertTrue(cv2.imwrite(str(Path(self.temp.name) / "icon_2k.png"), template))
        boxes = self.task.find_feature(feature="icon", frame=frame, threshold=0.99,
                                       box=Box(30, 10, 35, 25))
        self.assertEqual([(box.x, box.y) for box in boxes], [(40, 20)])
        box = self.task.find_one(feature="icon", frame=frame, threshold=0.99,
                                 box=Box(30, 10, 35, 25))
        self.assertEqual((box.x, box.y), (40, 20))
        self.assertEqual(box.name, "icon_2k")


if __name__ == "__main__":
    unittest.main()
