"""导航离线评价合同：纯 JSON / 临时目录，不调用图像、模型、采集或输入。"""
from __future__ import annotations

import builtins
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.perception.navigation_evaluation import (
    MAX_FILE_BYTES, MAX_SAMPLES, NavigationEvaluationError,
    evaluate_navigation_evidence, read_navigation_evidence, validate_navigation_evidence,
)


ROOT = Path(__file__).resolve().parents[1]


def heading_sample(identity="s1", group="g1", captured=10.0, *, predicted=1.0, actual=359.0, accepted=True):
    return {"id": identity, "group_id": group, "source_frame_id": identity, "captured_at": captured,
            "prediction": {"heading": predicted, "accepted": accepted, "captured_at": captured},
            "truth": {"heading": actual, "review_status": "reviewed", "source": "manual_visual",
                      "independent": True, "frame_id": identity}}


def position_sample(identity="s1", group="g1", captured=10.0, *, predicted=None, accepted=True):
    sample = heading_sample(identity, group, captured, accepted=accepted)
    del sample["prediction"]["heading"], sample["truth"]["heading"]
    sample["prediction"]["position"] = [3.0, 4.0] if predicted is None and accepted else predicted
    sample["truth"].update(position=[0.0, 0.0], source="independent_bigmap")
    return sample


def evidence(*samples, task="heading"):
    return {"schema": 1, "task": task, "samples": list(samples)}


def load_tool():
    spec = importlib.util.spec_from_file_location("_navigation_evaluation_tool", ROOT / "tools/evaluate_navigation_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NavigationEvaluationTests(unittest.TestCase):
    def test_circular_errors_rejection_coverage_and_severe_boundary(self):
        samples = [heading_sample("wrap", predicted=1, actual=359),
                   heading_sample("boundary", predicted=45, actual=0),
                   heading_sample("opposite", predicted=540, actual=0),
                   heading_sample("rejected", predicted=None, accepted=False)]
        report = evaluate_navigation_evidence(evidence(*samples))
        stats = report["overall"]
        self.assertEqual((stats["sample_count"], stats["labeled_count"], stats["accepted"], stats["rejected"]), (4, 4, 3, 1))
        self.assertEqual(stats["coverage"], .75)
        self.assertEqual(stats["labeled_coverage"], .75)
        self.assertEqual(stats["heading"]["absolute_error_deg"], {"count": 3, "p50": 45, "p95": 180, "max": 180})
        self.assertEqual(stats["heading"]["severe_error_count"], 2)
        self.assertEqual(stats["heading"]["severe_error_rate"], 2 / 3)
        self.assertIsNone(report["rows"][-1]["absolute_heading_error_deg"])
        negative = evaluate_navigation_evidence(evidence(heading_sample(predicted=-1, actual=1)))
        self.assertEqual(negative["overall"]["heading"]["absolute_error_deg"]["max"], 2)

    def test_percentiles_use_nearest_rank(self):
        samples = [heading_sample(f"s{i}", captured=i, predicted=i, actual=0) for i in range(1, 21)]
        report = evaluate_navigation_evidence(evidence(*samples))
        self.assertEqual(report["percentile_method"], "nearest_rank")
        self.assertEqual(report["overall"]["heading"]["absolute_error_deg"], {"count": 20, "p50": 10, "p95": 19, "max": 20})

    def test_only_reviewed_independent_non_model_truth_is_labeled(self):
        samples = [heading_sample(str(index)) for index in range(5)]
        samples[1]["truth"]["review_status"] = "pending"
        samples[2]["truth"]["independent"] = False
        samples[3]["truth"]["source"] = "model_prediction"
        samples[4]["truth"]["heading"] = None
        for sample in samples:
            sample["prediction"]["confidence"] = 1.0
        stats = evaluate_navigation_evidence(evidence(*samples))["overall"]
        self.assertEqual((stats["labeled_count"], stats["unlabeled_count"], stats["unlabeled_accepted"]), (1, 4, 4))
        self.assertEqual(stats["heading"]["absolute_error_deg"]["count"], 1)
        self.assertEqual(stats["unlabeled_reasons"], {"pending_review": 1, "non_independent_truth": 1,
                                                    "model_prediction_truth": 1, "missing_truth_value": 1})

    def test_empty_unlabeled_and_rejected_reports_do_not_claim_accuracy(self):
        pending = heading_sample()
        pending["truth"]["review_status"] = "pending"
        for document in (evidence(), evidence(pending)):
            with self.subTest(document=document):
                report = evaluate_navigation_evidence(document)
                self.assertEqual(report["status"], "insufficient_labels")
                self.assertTrue(report["insufficient_labels"])
                self.assertFalse(report["overall"]["accuracy_available"])
                self.assertIsNone(report["overall"]["heading"]["absolute_error_deg"]["p95"])
                self.assertIsNone(report["overall"]["heading"]["severe_error_rate"])
                self.assertFalse(report["production_enabled"])
                self.assertFalse(report["generalization_claim"])
        rejected = evaluate_navigation_evidence(evidence(heading_sample(predicted=None, accepted=False)))["overall"]
        self.assertEqual(rejected["labeled_count"], 1)
        self.assertEqual(rejected["coverage"], 0)
        self.assertFalse(rejected["accuracy_available"])
        self.assertIsNone(rejected["heading"]["absolute_error_deg"]["max"])

    def test_localization_units_meters_and_explicit_false_accept_threshold(self):
        boundary = position_sample("boundary", predicted=[6, 8])
        boundary["units_per_meter"] = 2
        beyond = position_sample("beyond")
        beyond["units_per_meter"] = .5
        no_scale = position_sample("no-scale", predicted=[9, 12])
        rejected = position_sample("rejected", accepted=False)
        stats = evaluate_navigation_evidence(evidence(boundary, beyond, no_scale, rejected, task="localization"),
                                             max_position_error_m=5)["overall"]
        self.assertEqual((stats["accepted"], stats["rejected"], stats["labeled_count"]), (3, 1, 4))
        position = stats["localization"]
        self.assertEqual(position["distance_units"], {"count": 3, "p50": 10, "p95": 15, "max": 15})
        self.assertEqual(position["distance_m"], {"count": 2, "p50": 5, "p95": 10, "max": 10})
        self.assertEqual(position["missing_scale_count"], 1)
        self.assertEqual(position["false_accepted"], {"threshold_m": 5, "comparison": ">", "count": 1,
                                                    "evaluated_count": 2, "unknown_count": 1, "rate": .5})

    def test_model_position_and_missing_scale_never_become_zero_false_accepts(self):
        for change in ("model", "dependent", "scale"):
            with self.subTest(change=change):
                sample = position_sample()
                sample["prediction"]["confidence"] = 1.0
                if change != "scale":
                    sample["units_per_meter"] = 2
                    if change == "model":
                        sample["truth"]["source"] = "model_prediction"
                    else:
                        sample["truth"]["independent"] = False
                stats = evaluate_navigation_evidence(evidence(sample, task="localization"), max_position_error_m=1)["overall"]
                self.assertEqual(stats["labeled_count"], 1 if change == "scale" else 0)
                false_accepted = stats["localization"]["false_accepted"]
                self.assertEqual(false_accepted["evaluated_count"], 0)
                self.assertEqual(false_accepted["unknown_count"], 1)
                self.assertIsNone(false_accepted["count"])
                self.assertIsNone(false_accepted["rate"])

    def test_position_threshold_is_required_finite_nonnegative_and_not_boolean(self):
        document = evidence(position_sample(), task="localization")
        for threshold in (None, -1, True, False, "5", float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(NavigationEvaluationError):
                evaluate_navigation_evidence(document, max_position_error_m=threshold)
        self.assertEqual(evaluate_navigation_evidence(document, max_position_error_m=0)["task"], "localization")
        with self.assertRaises(NavigationEvaluationError):
            evaluate_navigation_evidence(evidence(heading_sample()), max_position_error_m=1)

    def test_group_order_is_deterministic_without_global_clock_comparison_or_mutation(self):
        a1, a2 = heading_sample("a1", "a", 1), heading_sample("a2", "a", 2)
        b1, b2 = heading_sample("b1", "b", 100), heading_sample("b2", "b", 101)
        # 帧号只在各自来源组内唯一，两个独立时钟不比较大小。
        for sample in (a1, b1):
            sample["source_frame_id"] = sample["truth"]["frame_id"] = 1
        b2["truth"]["review_status"] = "pending"
        first = evidence(b1, a1, b2, a2)
        original = deepcopy(first)
        report = evaluate_navigation_evidence(first)
        self.assertEqual(first, original)
        self.assertEqual(report, evaluate_navigation_evidence(evidence(a1, a2, b1, b2)))
        self.assertEqual(list(report["groups"]), ["a", "b"])
        self.assertEqual([row["id"] for row in report["rows"]], ["a1", "a2", "b1", "b2"])
        self.assertEqual(report["groups"]["b"]["unlabeled_count"], 1)

    def test_recorded_timestamps_and_latency_are_preserved_without_fresh_now(self):
        declared = heading_sample("declared", captured=-2)
        declared["prediction"]["completed_at"] = -1
        declared["latency_ms"] = 7
        derived = heading_sample("derived", captured=0)
        derived["prediction"]["completed_at"] = .125
        unknown = heading_sample("unknown", captured=1)
        unknown["source_frame_id"] = None
        del unknown["truth"]["frame_id"]
        report = evaluate_navigation_evidence(evidence(declared, derived, unknown))
        self.assertEqual(report["rows"][0]["captured_at"], -2)
        self.assertEqual(report["rows"][0]["prediction_captured_at"], -2)
        self.assertEqual(report["rows"][0]["completed_at"], -1)
        self.assertEqual([row["latency_ms"] for row in report["rows"]], [7, 125, None])
        self.assertIsNone(report["rows"][-1]["source_frame_id"])
        self.assertEqual(report["overall"]["latency_ms"], {"count": 2, "p50": 7, "p95": 125, "max": 125})
        self.assertEqual(report["overall"]["latency_sources"], {"declared": 1, "completed_minus_captured": 1})
        self.assertNotIn("generated_at", report)
        self.assertNotIn("frame_age_ms", report["rows"][0])

    def test_duplicate_ids_and_frames_fail_instead_of_counting_again(self):
        first = heading_sample()
        duplicate_id = heading_sample(group="other-group")
        duplicate_frame = heading_sample("different-id")
        duplicate_frame["source_frame_id"] = duplicate_frame["truth"]["frame_id"] = "s1"
        for duplicate in (duplicate_id, duplicate_frame):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(NavigationEvaluationError, "重复"):
                evaluate_navigation_evidence(evidence(first, duplicate))

    def test_regression_is_checked_before_group_sort_and_equal_times_are_allowed(self):
        with self.assertRaisesRegex(NavigationEvaluationError, "回退"):
            evaluate_navigation_evidence(evidence(heading_sample("a1", "a", 2), heading_sample("b", "b", 99),
                                                  heading_sample("a2", "a", 1)))
        validate_navigation_evidence(evidence(heading_sample("a"), heading_sample("b")))

    def test_source_prediction_and_truth_correspondence_is_required(self):
        cases = [("prediction", "captured_at", 11), ("prediction", "completed_at", 9),
                 ("truth", "frame_id", "wrong-frame"), ("truth", "frame_id", True)]
        for section, key, value in cases:
            sample = heading_sample()
            sample[section][key] = value
            with self.subTest(case=(section, key, value)), self.assertRaises(NavigationEvaluationError):
                validate_navigation_evidence(evidence(sample))
        sample = heading_sample()
        sample["source_frame_id"] = None
        with self.assertRaisesRegex(NavigationEvaluationError, "来源帧"):
            validate_navigation_evidence(evidence(sample))
        sample["source_frame_id"] = 1
        sample["truth"]["frame_id"] = "1"
        with self.assertRaisesRegex(NavigationEvaluationError, "来源帧"):
            validate_navigation_evidence(evidence(sample))

    def test_structural_validation_and_boolean_fields_are_strict(self):
        invalid_documents = [[], {}, {"schema": True, "task": "heading", "samples": []},
                             {"schema": 1.0, "task": "heading", "samples": []},
                             {"schema": 1, "task": "unknown", "samples": []},
                             {"schema": 1, "task": "heading", "samples": {}},
                             evidence(None), evidence({}), evidence(*([heading_sample()] * (MAX_SAMPLES + 1)))]
        for document in invalid_documents:
            with self.subTest(kind=type(document)), self.assertRaises(NavigationEvaluationError):
                validate_navigation_evidence(document)
        for section, key in (("prediction", "accepted"), ("truth", "independent")):
            for value in (0, 1, "true", None):
                sample = heading_sample()
                sample[section][key] = value
                with self.subTest(field=key, value=value), self.assertRaises(NavigationEvaluationError):
                    validate_navigation_evidence(evidence(sample))
        for key in heading_sample():
            sample = heading_sample()
            del sample[key]
            with self.subTest(missing=key), self.assertRaises(NavigationEvaluationError):
                validate_navigation_evidence(evidence(sample))

    def test_nonfinite_numbers_boolean_numbers_invalid_scales_and_labels_fail(self):
        cases = [("prediction", "heading", True), ("prediction", "heading", None),
                 ("truth", "heading", float("inf")), ("prediction", "captured_at", False),
                 ("prediction", "completed_at", None), ("truth", "source", "confidence"),
                 ("truth", "review_status", "approved"), (None, "latency_ms", -1),
                 (None, "latency_ms", True), (None, "units_per_meter", 0),
                 (None, "units_per_meter", -1), (None, "units_per_meter", True),
                 (None, "units_per_meter", None), (None, "captured_at", float("nan")),
                 (None, "source_frame_id", False), (None, "id", ""), (None, "group_id", " g ")]
        for section, key, value in cases:
            sample = heading_sample()
            (sample if section is None else sample[section])[key] = value
            with self.subTest(case=(section, key, value)), self.assertRaises(NavigationEvaluationError):
                validate_navigation_evidence(evidence(sample))
        for value in (float("nan"), float("inf"), float("-inf"), 10 ** 400):
            sample = heading_sample()
            sample["metadata"] = {"ignored_confidence": value}
            with self.subTest(value=value), self.assertRaises(NavigationEvaluationError):
                validate_navigation_evidence(evidence(sample))

    def test_position_shape_and_derived_numeric_overflow_fail(self):
        for position in ((1, 2), [1], [1, 2, 3], [True, 2], [float("inf"), 2], "1,2"):
            sample = position_sample(predicted=position)
            with self.subTest(position=position), self.assertRaises(NavigationEvaluationError):
                validate_navigation_evidence(evidence(sample, task="localization"))
        sample = position_sample(predicted=[1e308, 1e308])
        sample["truth"]["position"] = [-1e308, -1e308]
        with self.assertRaises(NavigationEvaluationError):
            evaluate_navigation_evidence(evidence(sample, task="localization"), max_position_error_m=1)
        sample = position_sample()
        sample["units_per_meter"] = 5e-324
        with self.assertRaises(NavigationEvaluationError):
            evaluate_navigation_evidence(evidence(sample, task="localization"), max_position_error_m=1)
        sample = heading_sample(captured=-1e308)
        sample["prediction"]["completed_at"] = 1e308
        with self.assertRaises(NavigationEvaluationError):
            validate_navigation_evidence(evidence(sample))


class NavigationEvaluationIOTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "recorded.json"
        self.document = evidence(heading_sample())
        self.save()
        self.tool = load_tool()

    def save(self):
        self.source.write_text(json.dumps(self.document, allow_nan=False), encoding="utf-8")

    def arguments(self, output):
        return ["--report", str(self.source), "--output", str(output)]

    def test_file_round_trip_and_eight_mib_boundary(self):
        original = self.source.read_bytes()
        self.assertEqual(read_navigation_evidence(self.source), self.document)
        self.source.write_bytes(original + b" " * (MAX_FILE_BYTES - len(original)))
        self.assertEqual(read_navigation_evidence(self.source), self.document)
        with self.source.open("ab") as output:
            output.write(b" ")
        with patch.object(Path, "open") as opener:
            with self.assertRaisesRegex(NavigationEvaluationError, "8 MiB"):
                read_navigation_evidence(self.source)
            opener.assert_not_called()

    def test_read_remains_bounded_if_file_grows_after_stat(self):
        stream = io.BytesIO(b" " * (MAX_FILE_BYTES + 1))
        with patch.object(Path, "open", return_value=stream):
            with self.assertRaisesRegex(NavigationEvaluationError, "8 MiB"):
                read_navigation_evidence(self.source)

    def test_invalid_json_duplicate_keys_and_nonfinite_tokens_fail(self):
        values = [b"{", b"\xff", b'{"schema":1,"schema":1,"task":"heading","samples":[]}',
                  b'{"schema":1,"task":"heading","samples":[],"extra":{"x":1,"x":2}}']
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            values.append(('{"schema":1,"task":"heading","samples":[],"extra":' + token + '}').encode())
        for value in values:
            self.source.write_bytes(value)
            with self.subTest(value=value), self.assertRaises(NavigationEvaluationError):
                read_navigation_evidence(self.source)
        with self.assertRaises(NavigationEvaluationError):
            read_navigation_evidence(self.root)

    def test_cli_writes_only_new_directory_and_preserves_source_and_existing_output(self):
        destination = self.root / "new-evaluation"
        source_before = self.source.read_bytes()
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(self.tool.main(self.arguments(destination)), 0)
        report_path = destination / "evaluation.json"
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "complete")
        self.assertEqual(report["source_report"], str(self.source.resolve()))
        self.assertEqual(report["overall"]["heading"]["absolute_error_deg"]["max"], 2)
        self.assertEqual([path.name for path in destination.iterdir()], ["evaluation.json"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.tool.main(self.arguments(destination))
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.source.read_bytes(), source_before)
        self.assertEqual(report_path.read_bytes(), report_bytes)

    def test_cli_missing_position_threshold_fails_before_output(self):
        self.document = evidence(position_sample(), task="localization")
        self.save()
        destination = self.root / "missing-threshold"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.tool.main(self.arguments(destination))
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(destination.exists())
        self.document["samples"][0]["units_per_meter"] = 1
        self.save()
        with redirect_stdout(io.StringIO()):
            code = self.tool.main(self.arguments(destination) + ["--max-position-error-m", "4"])
        self.assertEqual(code, 0)
        report = json.loads((destination / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["overall"]["localization"]["false_accepted"]["count"], 1)

    def test_cli_invalid_evidence_fails_before_creating_any_output(self):
        self.document["samples"].append(deepcopy(self.document["samples"][0]))
        self.save()
        destination = self.root / "invalid"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.tool.main(self.arguments(destination))
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(destination.exists())

    def test_cli_insufficient_labels_still_writes_honest_report_and_returns_two(self):
        self.document["samples"][0]["truth"]["source"] = "model_prediction"
        self.save()
        destination = self.root / "unlabeled"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.tool.main(self.arguments(destination)), 2)
        report = json.loads((destination / "evaluation.json").read_text(encoding="utf-8"))
        self.assertTrue(report["insufficient_labels"])
        self.assertIsNone(report["overall"]["heading"]["absolute_error_deg"]["max"])

    def test_cli_help_and_evaluation_need_no_model_or_capture_dependencies(self):
        original_import = builtins.__import__
        forbidden = ("numpy", "cv2", "torch", "openvino", "onnxruntime", "src.perception.tiny_model",
                     "src.autopilot", "src.core", "src.interaction", "skibo")

        def guarded_import(name, *args, **kwargs):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                raise AssertionError(f"离线 JSON 评价不能加载 {name}")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            # 即使其它测试已缓存 helper，也重新读取其导入行为，禁止依赖模型替身。
            spec = importlib.util.spec_from_file_location("_navigation_lab_io_contract", ROOT / "src/perception/lab_io.py")
            helper = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
            tool = load_tool()
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as help_exit:
                tool.main(["--help"])
            self.assertEqual(help_exit.exception.code, 0)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(tool.main(self.arguments(self.root / "stdlib-only")), 0)


if __name__ == "__main__":
    unittest.main()
