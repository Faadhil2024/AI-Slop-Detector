"""Verify and load the pinned local DistilBERT encoder without network access."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.experiment_data import verify_file
from scripts.prepare_wikipedia import file_sha256


HEAD_PARAMETERS = {"pre_classifier.weight", "pre_classifier.bias", "classifier.weight", "classifier.bias"}
MLM_PREFIXES = ("vocab_transform.", "vocab_layer_norm.", "vocab_projector.")


def verify_checkpoint(directory: Path, spec: dict) -> dict:
    config_path, weights_path = directory / "config.json", directory / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError("Download both pinned config.json and model.safetensors to the checkpoint directory")
    weights_hash = verify_file(weights_path, spec["weights_sha256"])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if any(config.get(name) != value for name, value in spec["architecture"].items()):
        raise ValueError("Checkpoint architecture differs from the pinned specification")
    config_hash = file_sha256(config_path)
    if "config_sha256" in spec and config_hash != spec["config_sha256"]:
        raise ValueError("Checkpoint configuration checksum differs from the pinned file")
    return {"model_id": spec["model_id"], "revision": spec["revision"], "config_sha256": config_hash,
            "weights_sha256": weights_hash, "weights_bytes": weights_path.stat().st_size}


def load_pretrained_base(directory: Path, spec: dict, seed: int):
    import torch
    from transformers import DistilBertForSequenceClassification

    torch.manual_seed(seed)
    model, info = DistilBertForSequenceClassification.from_pretrained(
        str(directory), local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True,
        num_labels=2, id2label={0: "human", 1: "generated"}, label2id={"human": 0, "generated": 1},
        output_loading_info=True)
    missing = set(info["missing_keys"])
    unexpected = info["unexpected_keys"]
    if missing != HEAD_PARAMETERS or any(not key.startswith(MLM_PREFIXES) for key in unexpected) or info["mismatched_keys"] or info.get("error_msgs"):
        raise ValueError(f"Unexpected pretrained encoder loading result: {info}")
    return model, {"new_classification_parameters": sorted(missing), "discarded_masked_language_model_parameters": sorted(unexpected)}
