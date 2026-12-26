import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.export_onnx import check_parity, require_resources, run, validation_batches


CONFIG = json.loads(Path("configs/onnx_export.json").read_text(encoding="utf-8"))
FROZEN = {"calibration": {"slope": 1., "intercept": 0.},
          "cutoffs": {"binary_generated_margin_cutoff": 1., "human_margin_cutoff": -1., "generated_margin_cutoff": 1.}}


class ExportTests(unittest.TestCase):
    def test_resources_guard_checks_disk_and_ram(self):
        with (patch("scripts.export_onnx.shutil.disk_usage", return_value=SimpleNamespace(free=2**30)),
              patch("scripts.export_onnx.psutil.virtual_memory", return_value=SimpleNamespace(available=4 * 2**30))):
            with self.assertRaisesRegex(RuntimeError, "resource guard"):
                require_resources(Path.cwd(), CONFIG)
        with (patch("scripts.export_onnx.shutil.disk_usage", return_value=SimpleNamespace(free=4 * 2**30)),
              patch("scripts.export_onnx.psutil.virtual_memory", return_value=SimpleNamespace(available=2**30))):
            with self.assertRaisesRegex(RuntimeError, "resource guard"):
                require_resources(Path.cwd(), CONFIG)

    def test_paging_fallback_requires_explicit_opt_in(self):
        with (patch("scripts.export_onnx.shutil.disk_usage", return_value=SimpleNamespace(free=7 * 2**30)),
              patch("scripts.export_onnx.psutil.virtual_memory", return_value=SimpleNamespace(available=2 * 2**30)),
              patch("scripts.export_onnx.windows_commit_headroom_gib", return_value=8.) as query):
            with self.assertRaisesRegex(RuntimeError, "resource guard"):
                require_resources(Path.cwd(), CONFIG)
            query.assert_not_called()
            result = require_resources(Path.cwd(), CONFIG, allow_paging=True)
            self.assertTrue(result["paging_fallback_used"])
            self.assertEqual(result["windows_commit_headroom_gib"], 8.)

    def test_paging_fallback_rejects_each_insufficient_resource(self):
        for disk, ram, headroom in ((5, 2, 8.), (7, 1, 8.), (7, 2, 3.), (7, 2, None)):
            with self.subTest(disk=disk, ram=ram, headroom=headroom):
                with (patch("scripts.export_onnx.shutil.disk_usage", return_value=SimpleNamespace(free=disk * 2**30)),
                      patch("scripts.export_onnx.psutil.virtual_memory", return_value=SimpleNamespace(available=ram * 2**30)),
                      patch("scripts.export_onnx.windows_commit_headroom_gib", return_value=headroom)):
                    with self.assertRaisesRegex(RuntimeError, "Paging export guard"):
                        require_resources(Path.cwd(), CONFIG, allow_paging=True)

    def test_normal_resources_do_not_query_paging(self):
        with (patch("scripts.export_onnx.shutil.disk_usage", return_value=SimpleNamespace(free=3 * 2**30)),
              patch("scripts.export_onnx.psutil.virtual_memory", return_value=SimpleNamespace(available=4 * 2**30)),
              patch("scripts.export_onnx.windows_commit_headroom_gib") as query):
            self.assertFalse(require_resources(Path.cwd(), CONFIG, allow_paging=True)["paging_fallback_used"])
            query.assert_not_called()

    def test_existing_export_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch("scripts.export_onnx.require_resources") as guard:
                with self.assertRaises(FileExistsError):
                    run(Path.cwd(), Path(temp))
                guard.assert_not_called()

    def test_parity_rejects_changed_logits_and_decisions(self):
        reference = np.array([[0., 1.], [0., -2.]])
        self.assertEqual(check_parity(reference, reference, FROZEN, CONFIG)["selective_decision_matches"], 2)
        with self.assertRaisesRegex(ValueError, "parity check failed"):
            check_parity(reference, np.array([[0., 1.000001], [0., -2.]]), FROZEN, CONFIG)
        with self.assertRaisesRegex(ValueError, "parity check failed"):
            check_parity(reference, reference + .01, FROZEN, CONFIG)

    def test_validation_batches_cover_short_and_long_lengths(self):
        rows = [{"sample_id": str(i), "input_ids": [101] + [10] * i + [102]} for i in range(10, 0, -1)]
        result = validation_batches(rows)
        self.assertEqual(len(result["short_single"][0]["input_ids"]), 3)
        self.assertEqual(len(result["long_single"][0]["input_ids"]), 12)
        self.assertEqual(len(result["mixed_batch"]), 8)

    @unittest.skipUnless(all(importlib.util.find_spec(p) is not None for p in ("onnx", "onnxruntime", "torch", "peft", "transformers")),
                         "ONNX integration test requires the export environment")
    def test_tiny_dynamic_export(self):
        from scripts.check_onnx_export import tiny_export

        with tempfile.TemporaryDirectory() as temp:
            report = tiny_export(Path(temp) / "tiny", CONFIG)
            self.assertEqual(report["batch_shapes"], {"trace_batch": [2, 8], "short_single": [1, 4], "long_single": [1, 12]})
            for result in report["onnx_parity"].values():
                self.assertLessEqual(result["max_logit_delta"], CONFIG["max_logit_delta"])
                self.assertEqual(result["records"], result["selective_decision_matches"])


if __name__ == "__main__":
    unittest.main()
