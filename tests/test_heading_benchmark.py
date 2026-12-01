"""离线比较工具不把实验回退算作 raw 成功，并只向临时目录写结果。"""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from tools.benchmark_heading import ROOT, compare_frame, fixture_frame, run
from src.image.detection_assets import read_image


class HeadingBenchmarkTests(unittest.TestCase):
    def test_negative_raw_reject_and_formal_fallback_are_separate(self):
        crop = read_image(ROOT/"tests/fixtures/character_heading/201_yellow_removed.png")
        row = compare_frame(fixture_frame(crop), name="negative")
        self.assertIsNone(row["raw_experimental"]["heading"])
        self.assertTrue(row["formal_fallback"])
        self.assertTrue(row["shadow_control_equals_legacy"])
        self.assertEqual(row["modes"]["shadow"]["legacy_calls"], 1)
        self.assertEqual(row["modes"]["experimental"]["legacy_calls"], 1)
        self.assertEqual(row["modes"]["legacy"]["experimental_calls"], 0)
        self.assertEqual(row["modes"]["shadow"]["experimental_calls"], 1)
        self.assertEqual(row["modes"]["shadow"]["diagnostics"]["async"]["completed"], 1)
        self.assertGreaterEqual(row["modes"]["shadow"]["read_and_flush_elapsed_ms"],
                                row["modes"]["shadow"]["read_elapsed_ms"])

    def test_result_output_is_temporary_and_has_no_accuracy_claim(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)/"result"
            output.mkdir()
            with patch("tools.benchmark_heading.tempfile.mkdtemp", return_value=str(output)):
                path, report = run()
            self.assertEqual(path.parent, output)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["summary"]["raw_experimental_available"], 2)
            self.assertEqual(saved["summary"]["formal_fallback_count"], 1)
            self.assertEqual(saved["summary"]["negative_frames"], 1)
            self.assertEqual(saved["summary"]["raw_negative_false_accepts"], 0)
            self.assertNotIn("accuracy", saved["summary"])
            self.assertTrue(report["limitations"])


if __name__ == "__main__": unittest.main()
