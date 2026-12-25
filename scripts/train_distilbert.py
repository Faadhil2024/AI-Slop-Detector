"""Fine-tune pinned DistilBERT with LoRA on the same audited cohorts as the baseline."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup
from peft import PeftModel

from scripts.binary_metrics import binary_metrics
from scripts.experiment_data import CONDITIONS, load_experiment_data
from scripts.lora_model import attach_lora, inspect_trainable_parameters
from scripts.pretrained_checkpoint import load_pretrained_base, verify_checkpoint
from scripts.prepare_wikipedia import file_sha256
from scripts.split_documents import write_jsonl
from scripts.train_baseline import peak_process_memory, validation_breakdown
from scripts.transformer_batches import accumulation_groups, accumulation_weights, collate_windows, make_index_batches, schedule_fingerprint


def seed_training(seed: int, cpu_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def model_batch(rows: list[dict], ids: list[int], window: dict, batch: dict, device: torch.device) -> dict:
    return collate_windows([rows[i] for i in ids], batch["pad_token_id"], window["max_length"],
                           batch["pad_to_multiple_of"]).model_inputs(device)


def train_epoch(model, rows: list[dict], window: dict, batch: dict, lora: dict, epoch: int,
                optimizer, scheduler, scaler, device: torch.device) -> dict:
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    schedule = make_index_batches([len(row["input_ids"]) for row in rows], batch["train_micro_batch_size"],
                                  seed=lora["seed"], epoch=epoch, bucket_multiplier=batch["bucket_size_multiplier"])
    groups = accumulation_groups(schedule, batch["gradient_accumulation_steps"])
    total_loss = examples = 0
    start = time.perf_counter()
    for step, group in enumerate(groups, 1):
        optimizer.zero_grad(set_to_none=True)
        for indices, weight in zip(group, accumulation_weights(group), strict=True):
            inputs = model_batch(rows, indices, window, batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(**inputs).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite classification loss during training")
            scaler.scale(loss * weight).backward()
            total_loss += float(loss.detach().item()) * len(indices)
            examples += len(indices)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, lora["max_grad_norm"], error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if step % 25 == 0 or step == len(groups):
            print(f"Epoch {epoch + 1}: optimizer step {step}/{len(groups)}, examples {examples}/{len(rows)}", flush=True)
    if examples != len(rows) or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Invalid epoch coverage or frozen-parameter gradients")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"epoch": epoch + 1, "training_records": examples, "mean_training_loss": total_loss / examples,
            "optimizer_steps": len(groups), "train_seconds": time.perf_counter() - start,
            "schedule_sha256": schedule_fingerprint(rows, schedule)}


def ordered_logits(model, rows: list[dict], window: dict, batch: dict, device: torch.device) -> np.ndarray:
    model.eval()
    batches = make_index_batches([len(row["input_ids"]) for row in rows], batch["validation_batch_size"])
    parts = []
    with torch.inference_mode():
        for indices in batches:
            inputs = model_batch(rows, indices, window, batch, device)
            inputs.pop("labels")
            logits = model(**inputs).logits.float().cpu().numpy()
            if logits.shape != (len(indices), 2) or not np.isfinite(logits).all():
                raise RuntimeError("Invalid validation logits")
            parts.append(logits)
    return np.concatenate(parts, axis=0)


def generated_probabilities(logits: np.ndarray) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != 2 or not np.isfinite(logits).all():
        raise ValueError("Expected finite binary classification logits")
    return torch.from_numpy(logits).softmax(dim=-1)[:, 1].numpy()


def train_experiment(checkpoint_dir: Path, window_dir: Path, cohort_dir: Path, output: Path,
                     condition: str, config: dict, batch: dict, lora: dict, device: torch.device,
                     smoke_pairs: int | None = None) -> dict:
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for an explicit CPU fallback")
    if output.exists():
        raise FileExistsError(f"Run output already exists: {output}; choose a separate --output-dir")
    if shutil.disk_usage(output.parent if output.parent.exists() else checkpoint_dir).free < 512 * 1024**2:
        raise OSError("At least 512 MiB free storage required for training artifacts")
    if type(config["epochs"]) is not int or config["epochs"] < 1 or not 0 <= config["warmup_ratio"] < 1:
        raise ValueError("Invalid epoch count or warmup ratio")
    spec = config["checkpoint"]
    provenance = verify_checkpoint(checkpoint_dir, spec)
    train, validation, lineage = load_experiment_data(window_dir, cohort_dir, condition, smoke_pairs, lora["seed"])
    window = lineage["window_config"]
    if (window["model_id"] != spec["model_id"] or window["revision"] != spec["revision"] or
            window["vocab_size"] != spec["architecture"]["vocab_size"] or
            window["max_length"] > spec["architecture"]["max_position_embeddings"] or
            batch["pad_token_id"] != spec["architecture"]["pad_token_id"]):
        raise ValueError("Checkpoint does not match the shared tokenizer/window manifest")
    output.mkdir(parents=True, exist_ok=False)
    seed_training(lora["seed"], config["cpu_threads"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, loading = load_pretrained_base(checkpoint_dir, spec, lora["seed"])
    model = attach_lora(model, lora).to(device)
    model.peft_config["default"].base_model_name_or_path = spec["model_id"]
    model.peft_config["default"].revision = spec["revision"]
    counts = inspect_trainable_parameters(model, lora)
    print(f"Loaded pretrained encoder; {counts['trainable_parameters']:,} trainable / {counts['total_parameters']:,} total parameters", flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lora["learning_rate"], weight_decay=lora["weight_decay"])
    epochs = 1 if smoke_pairs is not None else config["epochs"]
    steps_per_epoch = math.ceil(math.ceil(len(train) / batch["train_micro_batch_size"]) / batch["gradient_accumulation_steps"])
    total_steps = epochs * steps_per_epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * config["warmup_ratio"]), total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["cuda_initial_loss_scale"], enabled=device.type == "cuda")
    results = []
    best_score = -1.0
    best_logits = None
    actual_labels = [row["label"] for row in validation]
    for epoch in range(epochs):
        epoch_report = train_epoch(model, train, window, batch, lora, epoch, optimizer, scheduler, scaler, device)
        start = time.perf_counter()
        logits = ordered_logits(model, validation, window, batch, device)
        probabilities = generated_probabilities(logits)
        metrics = binary_metrics(actual_labels, probabilities, config["validation_threshold"], config["calibration_bins"])
        epoch_report.update(validation_seconds=time.perf_counter() - start, validation_metrics=metrics)
        results.append(epoch_report)
        if metrics["auroc"] > best_score:
            best_score = metrics["auroc"]
            best_epoch, best_logits, best_metrics = epoch + 1, logits.copy(), metrics
            model.save_pretrained(output / "adapter", safe_serialization=True, save_embedding_layers=False)
        print(f"Epoch {epoch + 1}: validation AUROC {metrics['auroc']:.4f}, loss {epoch_report['mean_training_loss']:.4f}", flush=True)
    if best_logits is None or sum(r["optimizer_steps"] for r in results) != total_steps:
        raise RuntimeError("No valid model checkpoint or incomplete optimizer schedule")
    adapter_path = output / "adapter" / "adapter_model.safetensors"
    if not adapter_path.is_file() or (output / "adapter" / "model.safetensors").exists():
        raise RuntimeError("Expected adapter-only serialization")
    gpu_peak = None if device.type == "cpu" else {"allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                                                                  "reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2}
    # Drop the trained model before loading the adapter into the original base to limit peak memory.
    del model, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    fresh, _ = load_pretrained_base(checkpoint_dir, spec, lora["seed"])
    restored = PeftModel.from_pretrained(fresh, str(output / "adapter"), is_trainable=False).to(device)
    n = min(batch["validation_batch_size"], len(validation))
    reload_logits = ordered_logits(restored, validation[:n], window, batch, device)
    delta = float(np.max(np.abs(reload_logits - best_logits[:n])))
    if delta > 1e-5:
        raise RuntimeError(f"Best adapter reload changed validation logits by {delta}")
    probabilities = generated_probabilities(best_logits)
    pred_hash = write_jsonl(output / "validation_predictions.jsonl", [
        {"sample_id": row["sample_id"], "label": row["label"], "logits": [float(v) for v in logit],
         "probability_generated": float(probability)} for row, logit, probability in zip(validation, best_logits, probabilities, strict=True)])
    report = {"schema_version": 1, "experiment": "E2" if condition == "wiki_only" else "E4", "condition": condition,
              "model": "pretrained_distilbert_lora", "smoke_pairs": smoke_pairs, "evaluation_partition": "validation",
              "checkpoint": provenance, "checkpoint_loading": loading, "config": config, "batch_config": batch, "lora_config": lora,
              "lineage": lineage, "training_records": len(train), "training_labels": {str(k): sum(r["label"] == k for r in train) for k in (0, 1)},
              "trainable_parameter_counts": counts, "epochs": results, "best_epoch": best_epoch, "selection_metric": "validation_auroc",
              "validation_metrics": best_metrics, "validation_breakdown": validation_breakdown(validation, probabilities, config["validation_threshold"], config["calibration_bins"]),
              "validation_predictions_sha256": pred_hash, "adapter_sha256": file_sha256(adapter_path), "adapter_bytes": adapter_path.stat().st_size,
              "reload_checked_records": n, "reload_max_logit_delta": delta, "device": str(device), "gpu_peak_training_memory": gpu_peak,
              "process_memory": peak_process_memory(), "environment": {"torch": torch.__version__, **{p: version(p) for p in ("transformers", "peft", "accelerate", "safetensors", "numpy", "scikit-learn")}},
              "note": "Validation only, uncalibrated at 0.5. Smoke runs are readiness checks, not model comparisons. The final test was not opened."}
    (output / "validation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/distilbert-base"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/transformer/runs"))
    parser.add_argument("--smoke-pairs", type=int)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config, batch, lora = (json.loads(Path(f"configs/{name}.json").read_text(encoding="utf-8")) for name in
                           ("transformer_training", "transformer_batches", "lora"))
    output = args.output_dir / ("smoke" if args.smoke_pairs is not None else "full") / args.condition
    report = train_experiment(args.checkpoint_dir, Path("data/windows"), Path("data/cohorts/windowed"), output,
                              args.condition, config, batch, lora, torch.device(args.device), args.smoke_pairs)
    print(json.dumps({"experiment": report["experiment"], "training_records": report["training_records"], "best_epoch": report["best_epoch"],
                      "validation_metrics": {k: v for k, v in report["validation_metrics"].items() if k != "reliability_bins"},
                      "trainable_parameter_counts": report["trainable_parameter_counts"], "seconds_per_epoch": [r["train_seconds"] for r in report["epochs"]],
                      "adapter_bytes": report["adapter_bytes"], "reload_max_logit_delta": report["reload_max_logit_delta"],
                      "gpu_peak_training_memory": report["gpu_peak_training_memory"], "process_memory": report["process_memory"], "report": str(output / "validation_report.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
