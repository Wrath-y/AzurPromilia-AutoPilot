"""离线数据集契约与隔离测试；全部输入和输出使用临时目录，不采集或发输入。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import cv2
import numpy as np

from src.perception.dataset import (
    DatasetError, MAX_IMAGE_BYTES, MAX_MANIFEST_BYTES, apply_labels, export_dataset,
    import_candidates, import_sampler, load_sample, read_dataset, review_sheet, split_dataset,
    validate_dataset,
)
from tools.perception_dataset import main


class PerceptionDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        yy, xx = np.indices((24, 32))
        self.image = np.stack(((xx * 7) % 256, (yy * 9) % 256, (xx + yy) * 3), axis=2).astype(np.uint8)

    def image_file(self, name="frame.png", image=None):
        image = self.image if image is None else image
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(path.suffix, image)
        self.assertTrue(success)
        path.write_bytes(encoded.tobytes())
        return path

    def json_file(self, name, value):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        return path

    def sampler(self, *, records=None, mode="real"):
        self.image_file()
        if records is None:
            records = [{"index": 0, "status": "saved", "full_frame": "frame.png", "sequence": 17,
                        "capture_timestamp": 1065469.4696813, "capture_time_unix": 1794164921.957543,
                        "capture_clock": "perf_counter", "capture_time_basis": "original_clock"}]
        return self.json_file("summary.json", {"schema": 1, "mode": mode, "frame_size": [32, 24],
                                              "capture_clock": "perf_counter", "frames": records,
                                              "minimap_bounds_xyxy": [3, 5, 17, 19]})

    def imported(self, **kwargs):
        summary = self.sampler(**kwargs)
        output = self.root / "dataset"
        return output, import_sampler(summary, output, source_root=self.source)

    def review(self, sample_id="sampler-000001", *, visibility="visible", class_id="egg", confirmed=True,
               roi=None, complete=True, dataset_id=None):
        label = {"class_id": class_id, "status": "user_confirmed", "visibility": visibility,
                 "provenance": {"reviewer": "fixture-user", "reviewed_at": "2026-11-09T00:00:00Z",
                                "evidence": "explicit ROI review", "identity_confirmed": confirmed}}
        row = {"sample_id": sample_id, "label": label, "annotation_complete": complete}
        if roi is not None:
            row["roi"] = roi
        review = {"schema": 1, "classes": [{"id": "egg", "name": "奇波蛋", "kind": "positive"}],
                  "reviews": [row]}
        if dataset_id is not None:
            review["dataset_id"] = dataset_id
        return review

    def document(self, count=3):
        samples = []
        for index in range(count):
            image = np.random.default_rng(index).integers(0, 256, (24, 32, 3), dtype=np.uint8)
            path = self.image_file(f"item-{index}.png", image)
            samples.append({"id": f"s{index}", "group_id": f"g{index}", "split": "unassigned",
                            "source": {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                       "frame_id": index, "captured_at": index / 4, "clock_domain": "fixture",
                                       "size": [32, 24], "scope": "full_frame"},
                            "roi": [1, 2, 10, 11], "parents": [], "annotation_complete": False,
                            "synthetic": False,
                            "label": {"class_id": None, "status": "pending", "visibility": "unknown", "provenance": {}}})
        return {"schema": 1, "dataset_id": "fixture-dataset", "roots": {"source": "."},
                "classes": [], "samples": samples}

    def test_sampler_crops_exact_pixels_preserves_exact_timestamps_and_source_readonly(self):
        summary = self.sampler()
        before = {path.name: path.read_bytes() for path in self.source.iterdir()}
        output = self.root / "dataset"
        document = import_sampler(summary, output, source_root=self.source)
        sample = document["samples"][0]
        self.assertEqual(sample["source"]["captured_at"], 1065469.4696813)
        self.assertEqual(sample["source"]["capture_time_unix"], 1794164921.957543)
        self.assertEqual(sample["source"]["frame_id"], 17)
        self.assertEqual(sample["source"]["sequence"], 17)
        self.assertEqual(sample["source"]["clock_domain"], "perf_counter")
        self.assertEqual(sample["roi"], [3, 5, 14, 14])
        self.assertTrue(np.array_equal(load_sample(output, sample), self.image[5:19, 3:17]))
        self.assertEqual(sample["crop"]["transform"]["roi"], sample["roi"])
        self.assertEqual(document, read_dataset(output))
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.source.iterdir()})

    def test_pending_is_not_background_or_prediction_truth_and_insufficient_groups_reported(self):
        output, document = self.imported()
        sample = document["samples"][0]
        self.assertEqual(sample["label"]["status"], "pending")
        self.assertIsNone(sample["label"]["class_id"])
        self.assertEqual(sample["label"]["visibility"], "unknown")
        self.assertFalse(sample["annotation_complete"])
        self.assertFalse(sample["label"]["provenance"]["identity_confirmed"])
        split = split_dataset(document, 9)
        self.assertEqual(split["samples"][0]["split"], "train")
        self.assertFalse(split["split_metadata"]["feasibility"]["train_validation_test_possible"])
        self.assertEqual(document["samples"][0]["split"], "unassigned")
        self.assertTrue(validate_dataset(output)["ok"])

    def test_missing_slots_are_diagnostics_and_unknown_times_remain_unknown(self):
        output, document = self.imported(records=[
            {"index": 0, "status": "missing_frame", "full_frame": None},
            {"index": 16, "status": "saved", "full_frame": "frame.png", "capture_timestamp": None},
        ])
        self.assertEqual(len(document["samples"]), 1)
        self.assertEqual(document["samples"][0]["id"], "sampler-000017")
        self.assertIsNone(document["samples"][0]["source"]["captured_at"])
        self.assertIsNone(document["samples"][0]["source"]["frame_id"])
        self.assertIsNone(document["samples"][0]["label"]["class_id"])
        self.assertEqual(document["import_diagnostics"][0]["code"], "frame_not_saved")
        self.assertTrue(validate_dataset(output)["ok"])

    def test_missing_declared_saved_image_fails_before_output(self):
        summary = self.sampler(records=[{"index": 0, "status": "saved", "full_frame": "missing.png"}])
        output = self.root / "missing-out"
        with self.assertRaises(DatasetError):
            import_sampler(summary, output, source_root=self.source)
        self.assertFalse(output.exists())

    def test_same_full_frame_is_copied_once_and_cannot_cross_splits(self):
        output, document = self.imported(records=[
            {"index": 0, "status": "saved", "full_frame": "frame.png", "capture_timestamp": 0},
            {"index": 1, "status": "saved", "full_frame": "frame.png", "capture_timestamp": 0.25},
        ])
        self.assertEqual(len(list((output / "sources").iterdir())), 1)
        self.assertEqual(len(list((output / "crops").iterdir())), 1)
        self.assertEqual(document["samples"][0]["source"]["captured_at"], 0)
        first, second = document["samples"]
        first["split"], second["split"] = "train", "test"
        second["group_id"] = "pretend-independent"
        second["source"]["session_id"] = "pretend-session"
        self.assertFalse(validate_dataset(document, verify=False)["ok"])
        with self.assertRaises(DatasetError):
            split_dataset(document, 123)

    def test_review_roi_is_explicit_positive_and_frame17_unknown_stays_unlabeled(self):
        summary = self.sampler(records=[
            {"index": 0, "status": "saved", "full_frame": "frame.png"},
            {"index": 16, "status": "saved", "full_frame": "frame.png"},
        ])
        review = self.review(roi=[7, 8, 3, 4])
        unknown = self.review("sampler-000017", visibility="unknown", class_id=None, confirmed=False, complete=False)
        review["reviews"].extend(unknown["reviews"])
        review_path = self.json_file("review.json", review)
        output = self.root / "reviewed"
        document = import_sampler(summary, output, source_root=self.source, label_review=review_path)
        positive, unknown_sample = document["samples"]
        self.assertTrue(np.array_equal(load_sample(output, positive), self.image[8:12, 7:10]))
        self.assertEqual(positive["label"]["class_id"], "egg")
        self.assertEqual(positive["label"]["status"], "user_confirmed")
        self.assertIn("review_file_sha256", positive["label"]["provenance"])
        self.assertIsNone(unknown_sample["label"]["class_id"])
        self.assertFalse(unknown_sample["annotation_complete"])
        diagnostics = validate_dataset(output)
        self.assertEqual(diagnostics["feasibility"]["per_class"]["egg"]["independent_positive_groups"], 1)
        self.assertFalse(diagnostics["feasibility"]["per_class"]["egg"]["train_validation_test_possible"])

    def test_apply_labels_makes_new_selfcontained_dataset_and_preserves_original(self):
        original, document = self.imported()
        before = (original / "manifest.json").read_bytes()
        review = self.review(dataset_id=document["dataset_id"], roi=[7, 8, 3, 4])
        review_path = self.json_file("review.json", review)
        output = self.root / "labeled"
        labeled = apply_labels(original, review_path, output)
        self.assertNotEqual(labeled["dataset_id"], document["dataset_id"])
        self.assertEqual(labeled["parent_dataset_id"], document["dataset_id"])
        self.assertEqual(before, (original / "manifest.json").read_bytes())
        self.assertTrue(np.array_equal(load_sample(output, "sampler-000001"), self.image[8:12, 7:10]))
        self.assertTrue(validate_dataset(output)["ok"])
        with self.assertRaises(DatasetError):
            apply_labels(original, review_path, output)

    def test_review_rejects_wrong_identity_incomplete_provenance_absent_positive_and_unknown_sample(self):
        original, document = self.imported()
        reviews = [self.review(confirmed=False), self.review(visibility="absent"), self.review("unknown-id"),
                   self.review(dataset_id="foreign-dataset")]
        missing_provenance = self.review()
        del missing_provenance["reviews"][0]["label"]["provenance"]["evidence"]
        reviews.append(missing_provenance)
        unknown_field = self.review()
        unknown_field["reviews"][0]["split"] = "test"
        reviews.append(unknown_field)
        wrong_hash = self.review()
        wrong_hash["reviews"][0]["source_sha256"] = "0" * 64
        reviews.append(wrong_hash)
        for index, review in enumerate(reviews):
            with self.subTest(index=index), self.assertRaises(DatasetError):
                apply_labels(original, self.json_file(f"review-{index}.json", review), self.root / f"bad-{index}")
            self.assertFalse((self.root / f"bad-{index}").exists())
        self.assertEqual(document, read_dataset(original))

    def test_background_requires_explicit_complete_roi_review(self):
        document = self.document(1)
        document["classes"] = [{"id": "background", "name": "背景", "kind": "background"}]
        sample = document["samples"][0]
        sample["label"] = self.review(class_id="background", visibility="absent")["reviews"][0]["label"]
        sample["annotation_complete"] = True
        self.assertFalse(validate_dataset(document, verify=False)["ok"])
        sample["label"]["provenance"]["review_scope"] = "roi"
        self.assertTrue(validate_dataset(document, verify=False)["ok"])
        sample["annotation_complete"] = False
        self.assertFalse(validate_dataset(document, verify=False)["ok"])
        sample["label"] = {"class_id": None, "status": "pending", "visibility": "absent", "provenance": {}}
        self.assertTrue(validate_dataset(document, verify=False)["ok"])

    def test_parent_hashes_shared_sessions_encounters_bursts_and_clusters_cannot_leak(self):
        for mode in ("parent", "shared_parent", "session_id", "run_id", "encounter_id", "burst_id", "duplicate_cluster"):
            document = self.document(2)
            first, second = document["samples"]
            first["split"], second["split"] = "train", "test"
            if mode == "parent":
                second["parents"] = [first["source"]["sha256"]]
            elif mode == "shared_parent":
                first["parents"] = second["parents"] = ["f" * 64]
            else:
                first["source"][mode] = second["source"][mode] = "same-encounter"
            with self.subTest(mode=mode):
                self.assertFalse(validate_dataset(document, verify=False)["ok"])
                with self.assertRaises(DatasetError):
                    split_dataset(document, 42)

    def test_lineage_union_is_transitive_and_all_unassigned_derivatives_inherit_split(self):
        document = self.document(3)
        first, second, third = document["samples"]
        first["split"] = "train"
        second["parents"] = [first["source"]["sha256"]]
        third["parents"] = [second["source"]["sha256"]]
        original = deepcopy(document)
        assigned = split_dataset(document, 7)
        self.assertEqual({sample["split"] for sample in assigned["samples"]}, {"train"})
        self.assertEqual(len({sample["group_id"] for sample in assigned["samples"]}), 1)
        self.assertEqual(document, original)

    def test_split_is_deterministic_by_seed_and_independent_of_manifest_order(self):
        document = self.document(5)
        first = split_dataset(document, 41)
        reverse = deepcopy(document)
        reverse["samples"].reverse()
        second = split_dataset(reverse, 41)
        self.assertEqual({sample["id"]: sample["split"] for sample in first["samples"]},
                         {sample["id"]: sample["split"] for sample in second["samples"]})
        self.assertEqual({sample["split"] for sample in first["samples"]}, {"train", "validation", "test"})
        self.assertEqual(first, split_dataset(document, 41))
        two = split_dataset(self.document(2), 41)
        self.assertEqual({sample["split"] for sample in two["samples"]}, {"train", "validation"})

    def test_source_split_conflict_and_augmentation_before_split_rejected(self):
        document = self.document(1)
        sample = document["samples"][0]
        sample["split"] = "train"
        sample["source"]["split"] = "test"
        self.assertFalse(validate_dataset(document, verify=False)["ok"])
        del sample["source"]["split"]
        sample["synthetic"], sample["augmentation"] = True, {"kind": "rotate"}
        self.assertFalse(validate_dataset(document, verify=False)["ok"])
        sample["parents"] = ["a" * 64]
        self.assertTrue(validate_dataset(document, verify=False)["ok"])
        sample["split"] = "unassigned"
        self.assertFalse(validate_dataset(document, verify=False)["ok"])
        sample["split"] = "test"
        self.assertFalse(validate_dataset(document, verify=False)["ok"])

    def test_exact_pixels_with_different_png_encoding_cannot_cross_split(self):
        document = self.document(2)
        success, encoded = cv2.imencode(".png", self.image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        self.assertTrue(success)
        (self.source / "first.png").write_bytes(encoded.tobytes())
        success, encoded = cv2.imencode(".png", self.image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        self.assertTrue(success)
        (self.source / "second.png").write_bytes(encoded.tobytes())
        for sample, name, split in zip(document["samples"], ("first.png", "second.png"), ("train", "test")):
            sample["source"]["path"] = name
            sample["source"]["sha256"] = hashlib.sha256((self.source / name).read_bytes()).hexdigest()
            sample["split"] = split
        self.assertNotEqual(document["samples"][0]["source"]["sha256"], document["samples"][1]["source"]["sha256"])
        report = validate_dataset(document, root=self.source)
        self.assertFalse(report["ok"])
        self.assertIn("split", report["errors"][0]["message"])

    def test_near_duplicate_warning_does_not_alone_union_independent_groups(self):
        document = self.document(3)
        document["samples"][0]["phash"] = "0000000000000000"
        document["samples"][1]["phash"] = "0000000000000001"
        report = validate_dataset(document, verify=False)
        self.assertTrue(report["ok"])
        self.assertEqual(report["counts"]["independent_groups"], 3)
        self.assertTrue(any(item["code"] == "near_duplicate" for item in report["warnings"]))

    def test_foreign_paths_and_noncanonical_roots_are_rejected_cross_platform(self):
        for path in ("../frame.png", "/frame.png", "C:/frame.png", "C:frame.png", "\\\\server\\share\\x.png",
                     "a/../frame.png", "a//frame.png", "./frame.png", "a\\frame.png", "x.png:stream", "NUL.png"):
            document = self.document(1)
            document["samples"][0]["source"]["path"] = path
            with self.subTest(path=path):
                self.assertFalse(validate_dataset(document, verify=False)["ok"])
        for roots in ({"source": ".."}, {"source": ".", "foreign": "C:/"}, None):
            document = self.document(1)
            document["roots"] = roots
            self.assertFalse(validate_dataset(document, verify=False)["ok"])

    def test_import_rejects_foreign_manifest_and_source_image_escape(self):
        summary = self.sampler()
        outside = self.root / "outside.json"
        outside.write_bytes(summary.read_bytes())
        with self.assertRaises(DatasetError):
            import_sampler(outside, self.root / "outside-out", source_root=self.source)
        document = json.loads(summary.read_text(encoding="utf-8"))
        document["frames"][0]["full_frame"] = "../outside.png"
        summary.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(DatasetError):
            import_sampler(summary, self.root / "escaped-out", source_root=self.source)

    def test_link_to_external_image_is_rejected_when_platform_allows_symlinks(self):
        external = self.root / "external.png"
        external.write_bytes(self.image_file().read_bytes())
        link = self.source / "linked.png"
        try:
            link.symlink_to(external)
        except OSError:
            self.skipTest("当前账号无创建符号链接权限")
        document = self.document(1)
        document["samples"][0]["source"]["path"] = "linked.png"
        document["samples"][0]["source"]["sha256"] = hashlib.sha256(external.read_bytes()).hexdigest()
        self.assertFalse(validate_dataset(document, root=self.source)["ok"])

    def test_oversized_png_header_rejected_before_decode(self):
        document = self.document(1)
        ihdr = struct.pack(">IIBBBBB", 100000, 100000, 8, 2, 0, 0, 0)
        payload = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr
                   + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xffffffff))
        path = self.source / "item-0.png"
        path.write_bytes(payload)
        document["samples"][0]["source"]["sha256"] = hashlib.sha256(payload).hexdigest()
        with patch("cv2.imdecode") as decode:
            report = validate_dataset(document, root=self.source)
        self.assertFalse(report["ok"])
        decode.assert_not_called()

    def test_corrupt_png_and_oversized_file_rejected_before_decode(self):
        document = self.document(1)
        path = self.source / "item-0.png"
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 255
        path.write_bytes(payload)
        document["samples"][0]["source"]["sha256"] = hashlib.sha256(payload).hexdigest()
        with patch("cv2.imdecode") as decode:
            self.assertFalse(validate_dataset(document, root=self.source)["ok"])
        decode.assert_not_called()
        with path.open("wb") as handle:
            handle.truncate(MAX_IMAGE_BYTES + 1)
        with patch("cv2.imdecode") as decode:
            self.assertFalse(validate_dataset(document, root=self.source)["ok"])
        decode.assert_not_called()

    def test_jpeg_headers_are_accepted_without_auto_orientation_and_images_are_bounded(self):
        document = self.document(1)
        path = self.image_file("photo.jpg")
        sample = document["samples"][0]
        sample["source"]["path"] = path.name
        sample["source"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        output = self.root / "jpeg-out"
        exported = export_dataset(document, self.source, output)
        self.assertEqual(load_sample(output, exported["samples"][0]).shape, (11, 10, 3))
        self.assertTrue(validate_dataset(output)["ok"])

    def test_hash_tampering_missing_assets_and_cached_crop_offset_are_detected(self):
        output, document = self.imported()
        sample = document["samples"][0]
        document["samples"][0]["roi"][0] += 1
        self.assertFalse(validate_dataset(document, root=output)["ok"])
        document = read_dataset(output)
        source_path = output / document["samples"][0]["source"]["path"]
        good = source_path.read_bytes()
        source_path.write_bytes(self.image_file("different.png", np.zeros_like(self.image)).read_bytes())
        with self.assertRaises(DatasetError):
            read_dataset(output)
        source_path.write_bytes(good)
        source_path.unlink()
        self.assertFalse(validate_dataset(output, verify=False)["ok"])

    def test_load_sample_rejects_foreign_dict_even_with_matching_id(self):
        output, document = self.imported()
        sample = deepcopy(document["samples"][0])
        sample["roi"] = [0, 0, 1, 1]
        with self.assertRaises(DatasetError):
            load_sample(output, sample)
        with self.assertRaises(DatasetError):
            load_sample(output, "unknown")

    def test_existing_protected_and_source_nested_outputs_never_written(self):
        summary = self.sampler()
        existing = self.root / "existing"
        existing.mkdir()
        marker = existing / "keep.txt"
        marker.write_text("unchanged", encoding="utf-8")
        with self.assertRaises(DatasetError):
            import_sampler(summary, existing, source_root=self.source)
        self.assertEqual(marker.read_text(encoding="utf-8"), "unchanged")
        with self.assertRaises(DatasetError):
            import_sampler(summary, self.source / "new", source_root=self.source)
        self.assertFalse((self.source / "new").exists())
        for folder in ("configs", "checkpoints", "logs", "cache", "special_kibo_outputs", "specialoutputs"):
            parent = self.root / folder
            parent.mkdir()
            with self.subTest(folder=folder), self.assertRaises(DatasetError):
                import_sampler(summary, parent / "new", source_root=self.source)
            self.assertFalse((parent / "new").exists())

    def test_limits_bound_samples_manifest_and_output_without_completion_marker(self):
        summary = self.sampler(records=[{"index": i, "status": "saved", "full_frame": "frame.png"} for i in range(2)])
        for limit in (0, 1, 5001):
            with self.subTest(limit=limit), self.assertRaises(DatasetError):
                import_sampler(summary, self.root / f"limit-{limit}", source_root=self.source, max_samples=limit)
        with self.assertRaises(DatasetError):
            import_sampler(summary, self.root / "budget", source_root=self.source, max_output_bytes=1)
        self.assertFalse((self.root / "budget/manifest.json").exists())
        large = self.source / "oversized.json"
        with large.open("wb") as handle:
            handle.truncate(MAX_MANIFEST_BYTES + 1)
        with self.assertRaises(DatasetError):
            import_sampler(large, self.root / "large", source_root=self.source)
        document = self.document(1)
        self.assertFalse(validate_dataset(document, max_samples=1)["ok"])
        self.assertTrue(validate_dataset(document, verify=False, max_samples=1)["ok"])

    def test_duplicate_json_keys_nan_and_python_sources_are_rejected(self):
        for name, content in (("duplicate.json", '{"schema":1,"schema":1}'),
                              ("nan.json", '{"schema":1,"capture_clock":NaN}'),
                              ("execute.py", 'raise RuntimeError("must not execute")')):
            path = self.source / name
            path.write_text(content, encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(DatasetError):
                import_sampler(path, self.root / (name + "-out"), source_root=self.source)

    def test_candidates_preserve_crop_origin_and_predictions_are_only_metadata(self):
        self.image_file("predicted_special.png")
        metadata = {"image": "predicted_special.png", "timestamp": 102.125, "status": "confirmed",
                    "reason": "special_notification", "center": [108, 207], "crop_origin": [100, 200],
                    "frame_size": [1920, 1080], "roi": [7, 8, 3, 4], "identity_confirmed": False}
        manifest = self.source / "candidates.jsonl"
        manifest.write_text(json.dumps(metadata) + '\n{"event":"track_expired"}\n', encoding="utf-8")
        (self.source / "unrelated.png").write_bytes(b"not an image")
        output = self.root / "candidates"
        document = import_candidates([manifest], output, source_root=self.source)
        sample = document["samples"][0]
        self.assertIsNone(sample["source"]["captured_at"])
        self.assertEqual(sample["source"]["observed_at"], 102.125)
        self.assertEqual(sample["source"]["clock_domain"], "unknown")
        self.assertEqual(sample["source"]["original_frame"], {"size": [1920, 1080], "crop_origin": [100, 200]})
        self.assertEqual(sample["source"]["metadata"]["status"], "confirmed")
        self.assertIsNone(sample["label"]["class_id"])
        self.assertEqual(sample["label"]["status"], "pending")
        self.assertFalse(sample["label"]["provenance"]["identity_confirmed"])
        self.assertTrue(np.array_equal(load_sample(output, sample), self.image[8:12, 7:10]))
        self.assertEqual(document["import_diagnostics"][0]["code"], "event_without_image")

    def test_candidate_record_limits_include_events_and_repeated_manifests(self):
        self.image_file()
        manifest = self.source / "candidates.jsonl"
        manifest.write_text('{"event":"skip"}\n{"image":"frame.png"}\n', encoding="utf-8")
        with self.assertRaises(DatasetError):
            import_candidates([manifest], self.root / "limited", source_root=self.source, max_samples=1)
        with self.assertRaises(DatasetError):
            import_candidates([manifest, manifest], self.root / "duplicate", source_root=self.source)
        self.assertFalse((self.root / "limited").exists())
        self.assertFalse((self.root / "duplicate").exists())

    def test_failure_manifest_keeps_exact_stamps_missing_slots_and_no_negative_labels(self):
        image = self.image_file()
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        row = {"available": True, "image": image.name, "png_sha256": digest,
               "captured_at": 12.75000000001, "frame_id": "capture:12.75000000001", "details": {"reason": "no_hit"}}
        manifest = self.json_file("metadata.json", {"schema": "patrol_failure_evidence", "schema_version": 1,
                                                  "context": {"run": 3, "route_id": "r7"},
                                                  "frames": {"latest_capture": row,
                                                             "latest_world": {"available": False, "missing": ["not_remembered"]}}})
        output = self.root / "failures"
        document = import_candidates([manifest], output, source_root=self.source)
        sample = document["samples"][0]
        self.assertEqual(sample["source"]["captured_at"], 12.75000000001)
        self.assertEqual(sample["source"]["frame_id"], "capture:12.75000000001")
        self.assertEqual(sample["source"]["clock_domain"], "caller_clock")
        self.assertEqual(sample["source"]["route_id"], "r7")
        self.assertEqual(sample["roi"], [0, 0, 32, 24])
        self.assertIsNone(sample["label"]["class_id"])
        self.assertFalse(sample["annotation_complete"])
        self.assertEqual(document["import_diagnostics"][0]["code"], "failure_frame_unavailable")
        self.assertTrue(validate_dataset(output)["ok"])

    def test_failure_declared_hash_mismatch_is_not_silently_imported(self):
        image = self.image_file()
        manifest = self.json_file("metadata.json", {"schema": "patrol_failure_evidence", "schema_version": 1,
                                                  "frames": {"latest_capture": {"available": True, "image": image.name,
                                                                                "png_sha256": "0" * 64}}})
        with self.assertRaises(DatasetError):
            import_candidates([manifest], self.root / "bad-failure", source_root=self.source)
        self.assertFalse((self.root / "bad-failure").exists())

    def test_mock_samples_remain_synthetic_and_cannot_be_user_confirmed_truth(self):
        output, document = self.imported(mode="mock")
        self.assertTrue(document["samples"][0]["synthetic"])
        with self.assertRaises(DatasetError):
            apply_labels(output, self.json_file("review.json", self.review()), self.root / "mock-confirmed")
        document["samples"][0]["split"] = "test"
        self.assertFalse(validate_dataset(document, verify=False)["ok"])

    def test_review_sheet_uses_manifest_ids_bbox_and_preserves_pending_state(self):
        output, document = self.imported()
        review_output = self.root / "sheets"
        report = review_sheet(output, review_output)
        self.assertEqual(report["samples"][0]["sample_id"], "sampler-000001")
        self.assertEqual(report["samples"][0]["roi"], [3, 5, 14, 14])
        self.assertEqual(report["samples"][0]["label"]["status"], "pending")
        self.assertEqual(len(report["pages"]), 1)
        sheet = cv2.imread(str(review_output / report["pages"][0]))
        self.assertEqual(sheet.shape, (240, 1280, 3))
        template = json.loads((review_output / "labels-template.json").read_text(encoding="utf-8"))
        self.assertEqual(template["dataset_id"], document["dataset_id"])
        self.assertFalse(template["reviews"][0]["annotation_complete"])
        with self.assertRaises(DatasetError):
            review_sheet(output, review_output)

    def test_cli_has_offline_subcommands_and_no_live_or_input_mode(self):
        output, _ = self.imported()
        with patch("builtins.print"):
            self.assertEqual(main(["validate", "--dataset", str(output)]), 0)
            self.assertEqual(main(["validate", "--dataset", str(self.root / "missing")]), 2)
            self.assertEqual(main(["split", "--dataset", str(output), "--output", str(self.root / "split"), "--seed", "8"]), 0)
        self.assertEqual(read_dataset(self.root / "split")["samples"][0]["split"], "train")
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            main(["--real"])


if __name__ == "__main__":
    unittest.main()
