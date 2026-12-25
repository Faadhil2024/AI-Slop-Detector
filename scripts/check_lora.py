"""Verify LoRA wiring, gradient accumulation and adapter serialization on a tiny random base."""

from __future__ import annotations

import argparse
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch

from scripts.experiment_data import load_experiment_data
from scripts.lora_model import attach_lora, inspect_trainable_parameters
from scripts.transformer_batches import accumulation_weights, collate_windows, make_index_batches


def tiny_base(vocab_size: int, max_length: int, seed: int):
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    torch.manual_seed(seed)
    config = DistilBertConfig(vocab_size=vocab_size, max_position_embeddings=max_length,
                             n_layers=2, n_heads=4, dim=32, hidden_dim=64, num_labels=2,
                             dropout=0.0, attention_dropout=0.0, seq_classif_dropout=0.0)
    return DistilBertForSequenceClassification(config)


def run_smoke(rows: list[dict], window_config: dict, batch_config: dict, lora_config: dict,
              device: torch.device | str) -> dict:
    from peft import PeftModel

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select CPU for this small architecture smoke test")
    if device.type == "cpu":
        torch.set_num_threads(1)
    model = attach_lora(tiny_base(window_config["vocab_size"], window_config["max_length"], lora_config["seed"]), lora_config).to(device)
    counts = inspect_trainable_parameters(model, lora_config)
    frozen = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if not p.requires_grad}
    original_trainable = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    batches = make_index_batches([len(row["input_ids"]) for row in rows], batch_config["train_micro_batch_size"], seed=lora_config["seed"])
    group = batches[:batch_config["gradient_accumulation_steps"]]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lora_config["learning_rate"],
                                  weight_decay=lora_config["weight_decay"])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for indices, weight in zip(group, accumulation_weights(group), strict=True):
        batch = collate_windows([rows[i] for i in indices], batch_config["pad_token_id"],
                                window_config["max_length"], batch_config["pad_to_multiple_of"])
        loss = model(**batch.model_inputs(device)).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Tiny-model loss is not finite")
        (loss * weight).backward()
    for name, p in model.named_parameters():
        if not p.requires_grad and p.grad is not None:
            raise RuntimeError(f"Frozen parameter unexpectedly received a gradient: {name}")
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
            raise RuntimeError(f"Invalid gradient on trainable parameter: {name}")
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], lora_config["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    changed = []
    for name, p in model.named_parameters():
        if not p.requires_grad and not torch.equal(p.detach().cpu(), frozen[name]):
            raise RuntimeError(f"Frozen parameter changed: {name}")
        if p.requires_grad and not torch.equal(p.detach().cpu(), original_trainable[name]):
            changed.append(name)
    if not any(".lora_" in name for name in changed) or not any(".modules_to_save." in name for name in changed):
        raise RuntimeError("Optimizer did not update both the LoRA adapter and the classification head")

    model.eval()
    check_batch = collate_windows(rows[:batch_config["train_micro_batch_size"]], batch_config["pad_token_id"],
                                  window_config["max_length"], batch_config["pad_to_multiple_of"])
    inputs = check_batch.model_inputs(device)
    with torch.no_grad():
        expected = model(**inputs).logits.detach().cpu()
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False)
        path = Path(directory)
        adapter = path / "adapter_model.safetensors"
        if not adapter.is_file() or (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists():
            raise RuntimeError("Expected adapter-only safetensors serialization")
        adapter_bytes = adapter.stat().st_size
        restored = PeftModel.from_pretrained(tiny_base(window_config["vocab_size"], window_config["max_length"], lora_config["seed"]), directory).to(device).eval()
        with torch.no_grad():
            actual = restored(**inputs).logits.detach().cpu()
        max_delta = float((expected - actual).abs().max().item())
        if max_delta > 1e-6:
            raise RuntimeError(f"Reloaded adapter logits differ by {max_delta}")
    return {"model": "tiny random-initialized DistilBERT architecture (not pretrained)", "device": str(device),
            "parameters": counts, "optimizer_steps": 1, "examples_in_step": sum(len(batch) for batch in group),
            "frozen_parameters_unchanged": True, "trainable_tensors_updated": len(changed),
            "adapter_size_bytes": adapter_bytes, "adapter_reload_max_logit_delta": max_delta,
            "environment": {"torch": torch.__version__, **{name: version(name) for name in ("transformers", "peft", "accelerate", "safetensors")}},
            "note": "Architecture and serialization smoke test only. No pretrained weights, detector metrics or final test used."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("artifacts/transformer/lora_smoke.json"))
    args = parser.parse_args()
    batch = json.loads(Path("configs/transformer_batches.json").read_text(encoding="utf-8"))
    lora = json.loads(Path("configs/lora.json").read_text(encoding="utf-8"))
    train, _, lineage = load_experiment_data(Path("data/windows"), Path("data/cohorts/windowed"), "mixed", smoke_pairs=16, seed=lora["seed"])
    report = run_smoke(train, lineage["window_config"], batch, lora, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
