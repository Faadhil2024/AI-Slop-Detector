import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.binary_metrics import binary_metrics
from scripts.experiment_data import load_experiment_data
from scripts.prepare_wikipedia import fingerprint
from scripts.prepare_windows import token_fingerprint, REPRESENTATION
from scripts.split_documents import write_jsonl
from scripts.train_baseline import build_pipeline, run_training


def row(partition, i, label):
    text = f"This measured excerpt uses direct factual prose {partition} item {i}" if label == 0 else f"Furthermore, it is essential to note these remarkable insights {partition} item {i}"
    ids = [101, 200 + i * 2 + label + (100 if partition == "validation" else 0), 102]
    group = f"{partition}-{i}"
    return {"sample_id": f"{group}-{label}", "text": text, "label": label,
            "partition": partition, "domain_status": "seen", "generator_status": "human" if label == 0 else "seen",
            "domain": "wikipedia", "generator": "human" if label == 0 else "gpt", "source_dataset": "fixture",
            "source_group_id": group, "leakage_group_id": group, "window_fingerprint": fingerprint(text),
            "input_ids": ids, "input_ids_sha256": token_fingerprint(ids)}


def fixture(root):
    windows, cohorts = root / "windows", root / "cohorts"
    windows.mkdir()
    cohorts.mkdir()
    train = [row("train", i, label) for i in range(6) for label in (0, 1)]
    val = [row("validation", i, label) for i in range(3) for label in (0, 1)]
    hashes = {"train": write_jsonl(windows / "train.jsonl", train), "validation": write_jsonl(windows / "validation.jsonl", val)}
    window_manifest = {"input_representation": REPRESENTATION, "crossings_after": {"window_fingerprint": 0, "input_ids_sha256": 0},
                       "tokenizer_sha256": "fixture", "output_sha256": hashes,
                       "window_config": {"max_length": 128, "cls_id": 101, "sep_id": 102, "vocab_size": 30522},
                       "partitions": {"train": {"records": len(train)}, "validation": {"records": len(val)}}}
    (windows / "split.manifest.json").write_text(json.dumps(window_manifest), encoding="utf-8")
    index_hash = write_jsonl(cohorts / "wiki_only.jsonl", [
        {"human_sample_id": f"train-{i}-0", "generated_sample_id": f"train-{i}-1"} for i in range(6)])
    cohort_manifest = {"input_representation": REPRESENTATION, "tokenizer_sha256": "fixture", "input_train_sha256": hashes["train"],
                       "cohorts": {"wiki_only": {"pairs": 6, "records": 12, "labels": {"0": 6, "1": 6},
                                                "source_datasets": {"fixture": 12}, "pair_index_sha256": index_hash}}}
    (cohorts / "cohorts.manifest.json").write_text(json.dumps(cohort_manifest), encoding="utf-8")
    return windows, cohorts, val, window_manifest


class BaselineTests(unittest.TestCase):
    def test_metrics_match_hand_computation(self):
        result = binary_metrics([0, 0, 1, 1], [.1, .7, .8, .4])
        self.assertEqual(result["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        for metric in ("accuracy", "precision", "recall", "f1", "false_positive_rate"):
            self.assertAlmostEqual(result[metric], .5)
        self.assertAlmostEqual(result["auroc"], .75)
        self.assertAlmostEqual(result["brier_score"], .225)
        perfect = binary_metrics([0, 1], [0.0, 1.0])
        self.assertEqual(perfect["ece"], 0.0)
        self.assertEqual(perfect["reliability_bins"][-1]["count"], 1)
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [0.0, float("nan")])

    def test_loads_only_verified_development_files_and_balanced_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            windows, cohorts, val, _ = fixture(Path(directory))
            train, actual_val, lineage = load_experiment_data(windows, cohorts, "wiki_only")
            self.assertEqual(len(train), 12)
            self.assertEqual(actual_val, val)
            self.assertEqual(lineage["input_representation"], REPRESENTATION)
            first = load_experiment_data(windows, cohorts, "wiki_only", 2)
            second = load_experiment_data(windows, cohorts, "wiki_only", 2)
            self.assertEqual(first, second)
            self.assertEqual(Counter(r["label"] for r in first[0]), {0: 2, 1: 2})
            self.assertFalse((windows / "test.jsonl").exists())
            with (cohorts / "wiki_only.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_experiment_data(windows, cohorts, "wiki_only")

    def test_rejects_group_crossing_even_if_file_checksum_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            windows, cohorts, val, manifest = fixture(Path(directory))
            val[0]["leakage_group_id"] = "train-0"
            manifest["output_sha256"]["validation"] = write_jsonl(windows / "validation.jsonl", val)
            (windows / "split.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leakage_group_id"):
                load_experiment_data(windows, cohorts, "wiki_only")

    def test_fit_uses_training_vocabulary_only(self):
        config = json.loads(Path("configs/baseline.json").read_text(encoding="utf-8"))
        model = build_pipeline(config)
        texts = ["human measured prose", "human measured prose again", "generated verbose phrase", "generated verbose phrase again"]
        model.fit(texts, [0, 0, 1, 1])
        model.predict_proba(["unseenuniqueword"])
        vocab = dict(model.named_steps["tfidf"].transformer_list)["word"].vocabulary_
        self.assertNotIn("unseenuniqueword", vocab)
        self.assertTrue(np.isfinite(model.predict_proba(texts)).all())

    def test_end_to_end_training_saved_model_and_prediction_agreement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            windows, cohorts, _, _ = fixture(root)
            report = run_training(Path("configs/baseline.json"), windows, cohorts, root / "output", "wiki_only")
            self.assertEqual(report["evaluation_partition"], "validation")
            self.assertEqual(report["training_records"], 12)
            self.assertEqual(report["validation_metrics"]["records"], 6)
            self.assertLessEqual(report["reload_max_probability_delta"], 1e-12)
            self.assertTrue((root / "output" / "model.joblib").is_file())
            self.assertTrue((root / "output" / "validation_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
