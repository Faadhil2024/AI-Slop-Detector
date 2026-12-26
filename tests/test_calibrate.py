import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.calibrate import (binary_operating_metrics, calibrated_probabilities, error_budget, fit_sigmoid,
                               human_group_error, probability_diagnostics, read_verified_scores,
                               select_cutoffs, selective_decisions, selective_metrics)
from scripts.split_documents import write_jsonl


class CalibrationTests(unittest.TestCase):
    def test_sigmoid_is_monotone_and_reduces_fit_loss(self):
        margins = [-5., -4., -3., -2., -1., 0., 1., 2., 3., 4.]
        labels = [0, 0, 1, 0, 0, 1, 0, 1, 1, 1]
        fitted = fit_sigmoid(labels, margins)
        self.assertGreater(fitted["slope"], 0)
        self.assertTrue(np.all(np.diff(calibrated_probabilities(margins, fitted)) > 0))
        diagnostics = probability_diagnostics(labels, margins, fitted, 10)
        self.assertLess(diagnostics["calibrated"]["negative_log_likelihood"], diagnostics["raw"]["negative_log_likelihood"])
        self.assertAlmostEqual(diagnostics["raw"]["auroc"], diagnostics["calibrated"]["auroc"])

    def test_low_fpr_cutoff_excludes_ties_and_respects_budget(self):
        # Two highest human scores tie, so a one-error budget cannot allow either.
        labels = [0] * 5 + [1] * 5
        margins = [-2., -1., 0., 3., 3., -3., -3., 4., 5., 6.]
        cutoffs = select_cutoffs(labels, margins, {"slope": 1., "intercept": 0.}, .2, .2)
        self.assertEqual(cutoffs["binary_generated_margin_cutoff"], 3.)
        self.assertEqual(cutoffs["human_margin_cutoff"], -3.)
        report = binary_operating_metrics(labels, margins, cutoffs["binary_generated_margin_cutoff"])
        self.assertEqual(report["confusion_matrix"], {"tn": 5, "fp": 0, "fn": 2, "tp": 3})
        np.testing.assert_array_equal(selective_decisions([-4., -3., 0., 3., 4.], cutoffs), [0, -1, -1, -1, 1])
        self.assertEqual(error_budget(.01, 2267), 22)

    def test_selective_coverage_and_class_specific_errors(self):
        result = selective_metrics([0, 0, 0, 1, 1, 1], [-3., 0., 3., -3., 0., 3.],
                                   {"human_margin_cutoff": -2., "generated_margin_cutoff": 2.})
        self.assertAlmostEqual(result["coverage"], 4 / 6)
        self.assertAlmostEqual(result["selective_accuracy"], .5)
        self.assertAlmostEqual(result["human_false_positive_rate"], 1 / 3)
        self.assertAlmostEqual(result["generated_false_human_rate"], 1 / 3)
        self.assertIsNone(selective_metrics([0, 1], [0., 0.], {"human_margin_cutoff": -1., "generated_margin_cutoff": 1.})["selective_accuracy"])

    def test_group_error_counts_groups_not_repeated_rows(self):
        rows = [{"leakage_group_id": "a", "label": 0}, {"leakage_group_id": "a", "label": 0},
                {"leakage_group_id": "b", "label": 0}, {"leakage_group_id": "c", "label": 1}]
        result = human_group_error(rows, [True, True, False, True])
        self.assertEqual(result, {"human_groups": 2, "groups_with_any_false_positive": 1, "group_false_positive_rate": .5})

    def test_score_loader_checks_hash_identity_and_rejects_smoke_or_test(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = [{"sample_id": "a", "label": 0}, {"sample_id": "b", "label": 1}]
            scores = [{**row, "margin": margin, "probability_generated": float(expit(margin))}
                      for row, margin in zip(rows, [-1., 2.], strict=True)]
            score_hash = write_jsonl(folder / "calibration_scores.jsonl", scores)
            manifest = {"output_sha256": {"calibration": "source"}}
            report = {"smoke_records": None, "partitions": {"calibration": {"records": 2, "full_partition_records": 2,
                      "input_sha256": "source", "scores_sha256": score_hash, "labels": {"0": 1, "1": 1}}}}
            np.testing.assert_array_equal(read_verified_scores(folder, report, "calibration", rows, manifest), [-1., 2.])
            with self.assertRaisesRegex(ValueError, "IDs or labels"):
                read_verified_scores(folder, report, "calibration", rows[::-1], manifest)
            with self.assertRaisesRegex(ValueError, "Only full"):
                read_verified_scores(folder, report, "test", rows, manifest)
            with self.assertRaisesRegex(ValueError, "Only full"):
                read_verified_scores(folder, {**report, "smoke_records": 2}, "calibration", rows, manifest)
            (folder / "calibration_scores.jsonl").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                read_verified_scores(folder, report, "calibration", rows, manifest)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            fit_sigmoid([0, 0], [1., 2.])
        with self.assertRaises(ValueError):
            fit_sigmoid([0, 1], [1., np.nan])
        with self.assertRaises(ValueError):
            calibrated_probabilities([0.], {"slope": -1., "intercept": 0.})
        with self.assertRaises(ValueError):
            selective_decisions([0.], {"human_margin_cutoff": 2., "generated_margin_cutoff": 1.})


if __name__ == "__main__":
    unittest.main()
