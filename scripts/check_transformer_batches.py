"""Audit transformer data batches and optionally exercise CUDA/FP16 without pretrained weights."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from scripts.experiment_data import CONDITIONS, load_experiment_data, verify_file
from scripts.transformer_batches import (accumulation_groups, audit_schedule, collate_windows,
                                         make_index_batches, schedule_fingerprint)


def cuda_smoke(rows: list[dict], indices: list[int], config: dict, max_length: int) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the selected Python environment")
    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    batch = collate_windows([rows[i] for i in indices], config["pad_token_id"], max_length, config["pad_to_multiple_of"])
    moved = batch.model_inputs(device)
    for name, tensor in moved.items():
        if not torch.equal(tensor.cpu(), getattr(batch, name)):
            raise RuntimeError(f"CUDA transfer changed {name}")
    # A tiny differentiable matrix product checks autocast/backward, not detector quality.
    x = torch.ones((4, 8), device=device, requires_grad=True)
    w = torch.full((8, 2), 0.125, device=device, requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        y = x @ w
        loss = y.float().square().mean()
    loss.backward()
    torch.cuda.synchronize(device)
    if (y.dtype != torch.float16 or x.grad is None or w.grad is None or
            not torch.isfinite(x.grad).all() or not torch.isfinite(w.grad).all() or
            not x.grad.abs().sum().item() or not w.grad.abs().sum().item()):
        raise RuntimeError("CUDA FP16 smoke test produced invalid gradients")
    return {"device": torch.cuda.get_device_name(device), "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda, "free_gpu_mib_before_probe": free / 1024**2,
            "total_gpu_mib": total / 1024**2, "batch_shape": list(moved["input_ids"].shape),
            "cpu_gpu_tensor_agreement": True, "autocast_output_dtype": str(y.dtype),
            "finite_nonzero_backward_gradients": True,
            "probe_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
            "probe_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
            "scope": "Only batch transfer and synthetic FP16 matrix backward; no pretrained model loaded."}


def run_audit(config_path: Path, window_dir: Path, cohort_dir: Path, tokenizer_path: Path,
              device: str) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if any(type(config[key]) is not int or config[key] < 1 for key in
           ("train_micro_batch_size", "validation_batch_size", "gradient_accumulation_steps",
            "bucket_size_multiplier", "pad_to_multiple_of")):
        raise ValueError("Transformer batching parameters must be positive integers")
    conditions = {}
    validation = None
    validation_digest = None
    gpu = None
    for condition in CONDITIONS:
        train, val, lineage = load_experiment_data(window_dir, cohort_dir, condition)
        max_length = lineage["window_config"]["max_length"]
        verify_file(tokenizer_path, lineage["tokenizer_sha256"])
        tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        if tokenizer["model"]["vocab"]["[PAD]"] != config["pad_token_id"]:
            raise ValueError("Padding ID does not match the pinned tokenizer")
        lengths = [len(row["input_ids"]) for row in train]
        batch_size = config["train_micro_batch_size"]
        plain = make_index_batches(lengths, batch_size, seed=config["seed"])
        bucketed = make_index_batches(lengths, batch_size, seed=config["seed"], bucket_multiplier=config["bucket_size_multiplier"])
        epoch_two = make_index_batches(lengths, batch_size, seed=config["seed"], epoch=1, bucket_multiplier=config["bucket_size_multiplier"])
        if bucketed == epoch_two:
            raise ValueError("Training schedule did not change across epochs")
        kwargs = {"pad_id": config["pad_token_id"], "max_length": max_length, "multiple": config["pad_to_multiple_of"]}
        unbucketed_stats = audit_schedule(train, plain, **kwargs)
        bucketed_stats = audit_schedule(train, bucketed, **kwargs)
        if bucketed_stats["unmasked_token_count"] != unbucketed_stats["unmasked_token_count"]:
            raise ValueError("Length bucketing altered the underlying examples")
        updates = accumulation_groups(bucketed, config["gradient_accumulation_steps"])
        counts = [sum(len(batch) for batch in group) for group in updates]
        conditions[condition] = {"lineage": lineage, "unbucketed": unbucketed_stats, "bucketed": bucketed_stats,
                                 "next_epoch_schedule_sha256": schedule_fingerprint(train, epoch_two),
                                 "optimizer_steps_per_epoch_planned": len(updates),
                                 "min_samples_per_optimizer_step": min(counts), "max_samples_per_optimizer_step": max(counts),
                                 "allocated_slot_reduction_fraction": 1 - bucketed_stats["allocated_token_slots"] / unbucketed_stats["allocated_token_slots"],
                                 "padding_token_reduction_fraction": (1 - bucketed_stats["padding_tokens"] / unbucketed_stats["padding_tokens"]
                                                                      if unbucketed_stats["padding_tokens"] else None)}
        val_batches = make_index_batches([len(row["input_ids"]) for row in val], config["validation_batch_size"])
        current_val = audit_schedule(val, val_batches, **kwargs)
        if validation is None:
            validation = current_val
            validation_digest = lineage["window_validation_sha256"]
        elif validation != current_val or validation_digest != lineage["window_validation_sha256"]:
            raise ValueError("Both conditions must use identical ordered validation batches")
        if condition == "mixed" and device == "cuda":
            gpu = cuda_smoke(train, bucketed[0], config, max_length)
    return {"schema_version": 1, "config": config, "conditions": conditions, "validation": validation,
            "validation_sha256": validation_digest, "python_version": platform.python_version(),
            "torch_version": torch.__version__, "cuda_probe": gpu,
            "note": "Audited data batches and planned accumulation schedule only. No DistilBERT weights, training, validation scores or final test were accessed."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/transformer_batches.json"))
    parser.add_argument("--window-dir", type=Path, default=Path("data/windows"))
    parser.add_argument("--cohort-dir", type=Path, default=Path("data/cohorts/windowed"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("artifacts/transformer/batch_audit.json"))
    args = parser.parse_args()
    report = run_audit(args.config, args.window_dir, args.cohort_dir, args.tokenizer, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
