import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.pretrained_checkpoint import HEAD_PARAMETERS, verify_checkpoint
from scripts.prepare_wikipedia import file_sha256


AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("transformers", "peft", "accelerate"))


@unittest.skipUnless(AVAILABLE, "Run pretrained-loader and trainer integration tests in the transformer environment")
class DistilbertTrainingTests(unittest.TestCase):
    def make_checkpoint(self, directory):
        from transformers import DistilBertConfig, DistilBertForMaskedLM
        architecture = {"model_type": "distilbert", "vocab_size": 100, "max_position_embeddings": 16,
                        "n_layers": 2, "n_heads": 4, "dim": 32, "hidden_dim": 64, "pad_token_id": 0}
        torch.manual_seed(7)
        model = DistilBertForMaskedLM(DistilBertConfig(**architecture, dropout=0.0, attention_dropout=0.0, seq_classif_dropout=0.0))
        model.save_pretrained(directory, safe_serialization=True)
        return {"model_id": "local/fixture", "revision": "fixture", "weights_sha256": file_sha256(directory / "model.safetensors"),
                "config_sha256": file_sha256(directory / "config.json"), "architecture": architecture}

    def test_verified_loader_only_initializes_classification_head(self):
        from scripts.pretrained_checkpoint import load_pretrained_base
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            spec = self.make_checkpoint(directory)
            self.assertEqual(verify_checkpoint(directory, spec)["weights_sha256"], spec["weights_sha256"])
            model, info = load_pretrained_base(directory, spec, 42)
            self.assertEqual(set(info["new_classification_parameters"]), HEAD_PARAMETERS)
            self.assertEqual(model.config.id2label, {0: "human", 1: "generated"})
            with self.assertRaisesRegex(ValueError, "Checksum"):
                verify_checkpoint(directory, {**spec, "weights_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "architecture"):
                verify_checkpoint(directory, {**spec, "architecture": {**spec["architecture"], "n_layers": 6}})

    def test_one_epoch_training_validation_and_adapter_reload(self):
        from scripts.train_distilbert import train_experiment
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            spec = self.make_checkpoint(checkpoint)
            def rows(prefix, n):
                return [{"sample_id": f"{prefix}-{i}", "input_ids": [1, 4 + i, 2], "label": i % 2,
                         "domain": "fixture", "generator": "fixture" if i % 2 else "human"} for i in range(n)]
            train, val = rows("train", 6), rows("val", 4)
            lineage = {"window_config": {"model_id": spec["model_id"], "revision": spec["revision"], "vocab_size": 100, "max_length": 16}}
            config = {"checkpoint": spec, "epochs": 3, "warmup_ratio": .1, "cpu_threads": 1,
                      "cuda_initial_loss_scale": 1024, "validation_threshold": .5, "calibration_bins": 10}
            batches = {"train_micro_batch_size": 2, "validation_batch_size": 2, "gradient_accumulation_steps": 2,
                       "bucket_size_multiplier": 2, "pad_to_multiple_of": 8, "pad_token_id": 0}
            lora = json.loads(Path("configs/lora.json").read_text(encoding="utf-8"))
            with patch("scripts.train_distilbert.load_experiment_data", return_value=(train, val, lineage)):
                result = train_experiment(checkpoint, root / "windows", root / "cohorts", root / "results", "mixed",
                                          config, batches, lora, torch.device("cpu"), smoke_pairs=3)
            self.assertEqual(result["training_records"], 6)
            self.assertEqual(result["epochs"][0]["optimizer_steps"], 2)
            self.assertEqual(result["validation_metrics"]["records"], 4)
            self.assertEqual(result["best_epoch"], 1)
            self.assertLessEqual(result["reload_max_logit_delta"], 1e-5)
            self.assertTrue((root / "results" / "adapter" / "adapter_model.safetensors").is_file())
            self.assertFalse((root / "results" / "adapter" / "model.safetensors").exists())
            adapter_config = json.loads((root / "results" / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(adapter_config["base_model_name_or_path"], spec["model_id"])
            self.assertEqual(adapter_config["revision"], spec["revision"])


if __name__ == "__main__":
    unittest.main()
