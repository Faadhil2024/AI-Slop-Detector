import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.evaluate_final import (evaluate, grouped_bootstrap, panel_indices, run, verify_test_rows)
from scripts.prepare_wikipedia import file_sha256, fingerprint
from scripts.prepare_windows import summarize, token_fingerprint


def synthetic_test():
    rows, margins = [], []
    for domain, status in (("reviews", "seen"), ("recipes", "unseen")):
        for group in range(3):
            for label, family, generator_status, margin in ((0, "human", "human", -3.0 if group != 2 else 3.0),
                                                             (1, "gpt", "seen", 3.0 if group != 2 else 0.0),
                                                             (1, "llama", "unseen", 2.0 if group != 2 else -3.0)):
                index = len(rows)
                text, ids = f"Fixture document {index}", [101, 1000 + index, 102]
                group_id = f"{domain}-{group}"
                rows.append({"sample_id": f"fixture-{index}", "label": label, "text": text, "input_ids": ids,
                             "input_ids_sha256": token_fingerprint(ids), "window_fingerprint": fingerprint(text),
                             "window_truncated": False, "domain": domain, "domain_status": status,
                             "generator": family, "generator_family": family, "generator_status": generator_status,
                             "partition": "test", "source_group_id": group_id, "leakage_group_id": group_id})
                margins.append(margin)
    manifest = {"config": {"heldout_domains": ["recipes"], "heldout_generator_families": ["llama"]},
                "window_config": {"max_length": 128, "cls_id": 101, "sep_id": 102, "vocab_size": 30522},
                "partitions": {"test": summarize(rows)}, "output_sha256": {"test": "fixture-test-hash"}}
    return rows, np.asarray(margins), manifest


FROZEN = {"calibration": {"slope": 1., "intercept": 0.},
          "cutoffs": {"binary_generated_margin_cutoff": 1., "human_margin_cutoff": -2., "generated_margin_cutoff": 2.}}
BOOTSTRAP = {"bootstrap_replicates": 20, "bootstrap_seed": 42, "confidence_level": .95}


class FinalEvaluationTests(unittest.TestCase):
    def test_confirmation_gate_before_any_access(self):
        with patch("scripts.evaluate_final.locked_window_manifest") as read:
            with self.assertRaisesRegex(ValueError, "confirmation"):
                run(Path("unavailable"), "E4", Path("unavailable"))
            read.assert_not_called()

    def test_validates_window_and_holdout_metadata(self):
        rows, _, manifest = synthetic_test()
        verify_test_rows(rows, manifest)
        rows[-1]["generator_status"] = "seen"
        with self.assertRaisesRegex(ValueError, "shift metadata"):
            verify_test_rows(rows, manifest)
        rows, _, manifest = synthetic_test()
        rows[0]["text"] = "altered"
        with self.assertRaisesRegex(ValueError, "Invalid shared input"):
            verify_test_rows(rows, manifest)

    def test_panels_reuse_humans_but_pooled_does_not(self):
        rows, margins, _ = synthetic_test()
        panels = panel_indices(rows)
        self.assertEqual({len(idx) for idx in panels.values()}, {6})
        human_seen = {i for i in panels["seen_domain_seen_generator"] if rows[i]["label"] == 0}
        self.assertEqual(human_seen, {i for i in panels["seen_domain_unseen_generator"] if rows[i]["label"] == 0})
        result = evaluate(rows, margins, FROZEN, 10, BOOTSTRAP)
        self.assertEqual(result["pooled"]["records"], 18)
        self.assertEqual(result["pooled"]["human_records"], 6)
        self.assertEqual(result["pooled"]["frozen_binary_operating_point"]["confusion_matrix"], {"tn": 4, "fp": 2, "fn": 4, "tp": 8})
        self.assertEqual(result["generators"]["llama"]["generated_records"], 6)
        self.assertAlmostEqual(result["generators"]["llama"]["frozen_recall"], 2/3)
        self.assertEqual(result["generators"]["llama"]["selective_detection_rate"], 0.)
        self.assertNotIn("human", result["generators"])
        self.assertEqual(set(result["domains"]), {"recipes", "reviews"})

    def test_group_bootstrap_is_reproducible(self):
        rows, margins, _ = synthetic_test()
        first = grouped_bootstrap(rows, margins, FROZEN["calibration"], FROZEN["cutoffs"], BOOTSTRAP)
        self.assertEqual(first, grouped_bootstrap(rows, margins, FROZEN["calibration"], FROZEN["cutoffs"], BOOTSTRAP))
        self.assertEqual(first["groups"], 6)
        for interval in first["intervals"].values():
            self.assertTrue(0 <= interval["lower"] <= interval["upper"] <= 1)
            self.assertEqual(interval["valid_replicates"], 20)

    def test_synthetic_final_report_and_prediction_artifacts(self):
        rows, margins, manifest = synthetic_test()
        identity = {"experiment": "E4"}
        freeze = {"experiments": {"E4": {**FROZEN, "model_identity": identity}}, "config": {"calibration_bins": 10}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "configs").mkdir()
            (root / "configs/final_evaluation.json").write_text(json.dumps(BOOTSTRAP), encoding="utf-8")
            with (patch("scripts.evaluate_final.locked_window_manifest", return_value=manifest),
                  patch("scripts.evaluate_final.load_frozen_operating_points", return_value=(freeze, "freeze-hash")),
                  patch("scripts.evaluate_final.frozen_artifact", return_value=(root, {}, identity)),
                  patch("scripts.evaluate_final.load_frozen_model"), patch("scripts.evaluate_final.development_rows"),
                  patch("scripts.evaluate_final.verify_validation_replay", return_value={"records": 8, "max_probability_delta": 0.}),
                  patch("scripts.evaluate_final.load_locked_test", return_value=rows),
                  patch("scripts.evaluate_final.score_rows", return_value=margins)):
                output = root / "results"
                result = run(root, "E4", output, confirm_final=True)
                self.assertEqual(result["frozen_operating_points_sha256"], "freeze-hash")
                self.assertEqual(result["test_predictions_sha256"], file_sha256(output / "test_predictions.jsonl"))
                predictions = [json.loads(line) for line in (output / "test_predictions.jsonl").read_text().splitlines()]
                self.assertEqual([p["sample_id"] for p in predictions], [row["sample_id"] for row in rows])
                self.assertFalse(any("text" in p or "input_ids" in p for p in predictions))
                self.assertEqual(result, json.loads((output / "test_report.json").read_text()))
                with self.assertRaises(FileExistsError):
                    run(root, "E4", output, confirm_final=True)

    def test_mismatched_calibration_rejected_before_test_load(self):
        _, _, manifest = synthetic_test()
        freeze = {"experiments": {"E4": {**FROZEN, "model_identity": {"experiment": "E3"}}}}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results"
            with (patch("scripts.evaluate_final.locked_window_manifest", return_value=manifest),
                  patch("scripts.evaluate_final.load_frozen_operating_points", return_value=(freeze, "hash")),
                  patch("scripts.evaluate_final.frozen_artifact", return_value=(Path(temp), {}, {"experiment": "E4"})),
                  patch("scripts.evaluate_final.load_locked_test") as read):
                with self.assertRaisesRegex(ValueError, "another trained model"):
                    run(Path(temp), "E4", output, confirm_final=True)
                read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
