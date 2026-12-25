import importlib.util
import json
import unittest
from pathlib import Path

import torch

from scripts.check_lora import run_smoke, tiny_base
from scripts.lora_model import attach_lora, inspect_trainable_parameters


CONFIG = json.loads(Path("configs/lora.json").read_text(encoding="utf-8"))
HAS_LORA_PACKAGES = all(importlib.util.find_spec(name) is not None for name in ("transformers", "peft", "accelerate"))


class TrainableParameterTests(unittest.TestCase):
    def test_unexpected_trainable_base_parameter_is_rejected(self):
        model = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "Unintended trainable base parameter"):
            inspect_trainable_parameters(model, CONFIG)


@unittest.skipUnless(HAS_LORA_PACKAGES, "Run LoRA integration tests in the transformer environment")
class LoraIntegrationTests(unittest.TestCase):
    def test_tiny_distilbert_freezes_encoder_and_saves_both_head_layers(self):
        model = attach_lora(tiny_base(100, 16, CONFIG["seed"]), CONFIG)
        summary = inspect_trainable_parameters(model, CONFIG)
        self.assertGreater(summary["lora_parameters"], 0)
        self.assertGreater(summary["classification_head_parameters"], 0)
        self.assertLess(summary["trainable_parameter_fraction"], 1)
        self.assertFalse(model.base_model.model.distilbert.embeddings.word_embeddings.weight.requires_grad)

    def test_one_optimizer_step_and_adapter_only_round_trip(self):
        rows = [{"sample_id": str(i), "input_ids": [1, 4 + i, 2], "label": i % 2} for i in range(5)]
        window = {"vocab_size": 100, "max_length": 16}
        batches = {"train_micro_batch_size": 2, "gradient_accumulation_steps": 3, "pad_token_id": 0, "pad_to_multiple_of": 8}
        report = run_smoke(rows, window, batches, CONFIG, "cpu")
        self.assertEqual(report["examples_in_step"], 5)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertTrue(report["frozen_parameters_unchanged"])
        self.assertGreater(report["adapter_size_bytes"], 0)
        self.assertLessEqual(report["adapter_reload_max_logit_delta"], 1e-6)


if __name__ == "__main__":
    unittest.main()
