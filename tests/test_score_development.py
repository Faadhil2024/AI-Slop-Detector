import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from scipy.special import expit

from scripts.prepare_wikipedia import fingerprint
from scripts.prepare_windows import REPRESENTATION, KEYS, token_fingerprint
from scripts.score_development import development_rows, locked_window_manifest, score_rows, verify_validation_replay
from scripts.split_documents import write_jsonl


def fixture(root):
    windows = root / "data/windows"
    windows.mkdir(parents=True)
    (root / "reports/data").mkdir(parents=True)
    rows = []
    for i, label in enumerate((0, 1, 0, 1)):
        text, ids = f"Example document {i}", [101, 1000 + i, 102]
        rows.append({"sample_id": f"calibration-{i}", "label": label, "text": text,
                     "input_ids": ids, "input_ids_sha256": token_fingerprint(ids), "window_fingerprint": fingerprint(text),
                     "partition": "calibration", "domain_status": "seen", "generator_status": "human" if label == 0 else "seen",
                     "leakage_group_id": f"group-{i // 2}"})
    manifest = {"input_representation": REPRESENTATION, "crossings_after": dict.fromkeys(KEYS, 0),
                "window_config": {"max_length": 128, "cls_id": 101, "sep_id": 102, "vocab_size": 30522},
                "output_sha256": {"calibration": write_jsonl(windows / "calibration.jsonl", rows)},
                "partitions": {"calibration": {"records": len(rows), "groups": 2,
                                               "labels": dict(Counter(str(r["label"]) for r in rows))}}}
    (windows / "split.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "reports/data/window_validation.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, rows


class DevelopmentScoreTests(unittest.TestCase):
    def test_locked_manifest_and_checked_development_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, rows = fixture(root)
            self.assertEqual(locked_window_manifest(root), manifest)
            self.assertEqual(development_rows(root, manifest, "calibration"), rows)
            manifest["output_sha256"]["calibration"] = "wrong"
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                development_rows(root, manifest, "calibration")

    def test_rejects_test_before_reading_any_files(self):
        with patch("scripts.score_development.verify_file") as verify, patch("scripts.score_development.read_jsonl") as read:
            for partition in ("test", "train", "../test"):
                with self.assertRaisesRegex(ValueError, "Only validation"):
                    development_rows(Path("unavailable"), {}, partition)
            verify.assert_not_called()
            read.assert_not_called()

    def test_rejects_modified_manifest_and_heldout_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, rows = fixture(root)
            rows[1]["generator_status"] = "unseen"
            manifest["output_sha256"]["calibration"] = write_jsonl(root / "data/windows/calibration.jsonl", rows)
            (root / "data/windows/split.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recorded leakage audit"):
                locked_window_manifest(root)
            with self.assertRaisesRegex(ValueError, "held-out"):
                development_rows(root, manifest, "calibration")

    def test_baseline_margins_preserve_order_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = Mock()
            model.decision_function.return_value = np.array([-1.0, 2.0])
            report = {"model": "tfidf_logistic_regression", "config": {"threads": 1}}
            rows = [{"sample_id": "a", "label": 0, "text": "one"}, {"sample_id": "b", "label": 1, "text": "two"}]
            np.testing.assert_array_equal(score_rows(model, report, rows), [-1., 2.])
            model.decision_function.assert_called_once_with(["one", "two"])
            predictions = [{"sample_id": r["sample_id"], "label": r["label"], "probability_generated": float(p)}
                           for r, p in zip(rows, expit([-1., 2.]), strict=True)]
            write_jsonl(root / "validation_predictions.jsonl", predictions)
            self.assertEqual(verify_validation_replay(model, report, root, rows)["max_probability_delta"], 0.)
            write_jsonl(root / "validation_predictions.jsonl", predictions[::-1])
            with self.assertRaisesRegex(ValueError, "out of order"):
                verify_validation_replay(model, report, root, rows)
            model.decision_function.return_value = np.array([np.nan, 0.])
            with self.assertRaisesRegex(ValueError, "finite margin"):
                score_rows(model, report, rows)


if __name__ == "__main__":
    unittest.main()
