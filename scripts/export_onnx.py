"""Export the frozen E4 adapter and pinned encoder as one native ONNX inference bundle."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil
from scipy.special import expit

from scripts.calibrate import calibrated_probabilities, selective_decisions
from scripts.evaluate_final import load_frozen_operating_points
from scripts.experiment_data import verify_file
from scripts.prepare_wikipedia import file_sha256
from scripts.prepare_windows import clip_text, load_tokenizer
from scripts.score_development import (development_rows, frozen_artifact, load_frozen_model, locked_window_manifest,
                                       read_json, verify_validation_replay)
from scripts.train_baseline import peak_process_memory


def windows_commit_headroom_gib() -> float | None:
    """Read the current Windows commit limit without changing the page file."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class PerformanceInfo(ctypes.Structure):
        _fields_ = ([('cb', wintypes.DWORD)] +
                    [(name, ctypes.c_size_t) for name in ('CommitTotal', 'CommitLimit', 'CommitPeak', 'PhysicalTotal',
                                                         'PhysicalAvailable', 'SystemCache', 'KernelTotal', 'KernelPaged',
                                                         'KernelNonpaged', 'PageSize')] +
                    [(name, wintypes.DWORD) for name in ('HandleCount', 'ProcessCount', 'ThreadCount')])

    info = PerformanceInfo()
    info.cb = ctypes.sizeof(info)
    try:
        query = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
        query.argtypes = [ctypes.POINTER(PerformanceInfo), wintypes.DWORD]
        query.restype = wintypes.BOOL
        if not query(ctypes.byref(info), info.cb) or info.PageSize == 0 or info.CommitLimit < info.CommitTotal:
            return None
        return (info.CommitLimit - info.CommitTotal) * info.PageSize / 2**30
    except (AttributeError, OSError):
        return None


def require_resources(root: Path, config: dict, allow_paging: bool = False) -> dict:
    free = shutil.disk_usage(root).free / 2**30
    available = psutil.virtual_memory().available / 2**30
    if free >= config["minimum_free_disk_gib"] and available >= config["minimum_available_ram_gib"]:
        return {"free_disk_gib": free, "available_ram_gib": available, "paging_fallback_used": False}
    if not allow_paging:
        raise RuntimeError(f"Export resource guard: {free:.2f} GiB disk and {available:.2f} GiB RAM available; "
                           f"need at least {config['minimum_free_disk_gib']:.1f} GiB disk and "
                           f"{config['minimum_available_ram_gib']:.1f} GiB RAM. Close unused apps or free storage, then retry. "
                           "Windows users may explicitly opt into --allow-paging, which requires additional disk and commit headroom.")
    limits = config["paging_fallback"]
    headroom = windows_commit_headroom_gib()
    if (headroom is None or headroom < limits["minimum_commit_headroom_gib"] or
            free < limits["minimum_free_disk_gib"] or available < limits["minimum_available_ram_gib"]):
        measured = "unavailable" if headroom is None else f"{headroom:.2f} GiB"
        raise RuntimeError(f"Paging export guard: {free:.2f} GiB disk, {available:.2f} GiB RAM, {measured} commit headroom; "
                           f"need {limits['minimum_free_disk_gib']:.1f} GiB disk, {limits['minimum_available_ram_gib']:.1f} GiB RAM "
                           f"and {limits['minimum_commit_headroom_gib']:.1f} GiB verified Windows commit headroom. No export attempted.")
    print("Paging fallback permitted; export may be slower and temporarily affect system responsiveness.", flush=True)
    return {"free_disk_gib": free, "available_ram_gib": available, "paging_fallback_used": True,
            "windows_commit_headroom_gib": headroom}


def make_inputs(rows: list[dict], window: dict, batch: dict) -> dict[str, np.ndarray]:
    from scripts.transformer_batches import collate_windows

    data = collate_windows(rows, batch["pad_token_id"], window["max_length"], batch["pad_to_multiple_of"])
    return {"input_ids": data.input_ids.numpy(), "attention_mask": data.attention_mask.numpy()}


def pytorch_logits(model, inputs: dict[str, np.ndarray]) -> np.ndarray:
    import torch

    model.eval()
    with torch.inference_mode():
        predictions = model(**{key: torch.from_numpy(value) for key, value in inputs.items()}).logits.detach().cpu().numpy()
    if predictions.shape != (len(inputs["input_ids"]), 2) or not np.isfinite(predictions).all():
        raise ValueError("Invalid binary model logits")
    return predictions


def export_logits(model, inputs: dict[str, np.ndarray], path: Path, config: dict) -> None:
    import torch

    class LogitsOnly(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids, attention_mask):
            return self.wrapped(input_ids=input_ids, attention_mask=attention_mask).logits

    if path.exists() or config["precision"] != "float32":
        raise ValueError("Expected a new FP32 ONNX output path")
    wrapper = LogitsOnly(model).eval()
    with torch.no_grad():
        torch.onnx.export(wrapper, (torch.from_numpy(inputs["input_ids"]), torch.from_numpy(inputs["attention_mask"])),
                          str(path), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"},
                                        "logits": {0: "batch"}}, opset_version=config["opset"], dynamo=False, external_data=False)


def make_ort_session(path: Path, runtime: dict):
    import onnxruntime as ort

    if (runtime["provider"] != "CPUExecutionProvider" or runtime["execution_mode"] != "sequential" or
            runtime["graph_optimization"] != "all" or runtime["provider"] not in ort.get_available_providers()):
        raise ValueError("The recorded CPU execution provider and session policy are required")
    options = ort.SessionOptions()
    options.intra_op_num_threads = runtime["intra_op_threads"]
    options.inter_op_num_threads = runtime["inter_op_threads"]
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options, providers=[runtime["provider"]])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if ([(x.name, x.type, x.shape) for x in inputs] != [("input_ids", "tensor(int64)", ["batch", "sequence"]),
                                                        ("attention_mask", "tensor(int64)", ["batch", "sequence"])] or
            [(x.name, x.type, x.shape) for x in outputs] != [("logits", "tensor(float)", ["batch", 2])]):
        raise ValueError("ONNX model violates the dynamic binary inference contract")
    return session


def margins_from_logits(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite binary logits")
    return values[:, 1] - values[:, 0]


def check_parity(reference: np.ndarray, actual: np.ndarray, frozen: dict, config: dict) -> dict:
    ref, new = margins_from_logits(reference), margins_from_logits(actual)
    if reference.shape != actual.shape or not len(ref):
        raise ValueError("Parity inputs must have matching, nonempty logits")
    calibration, cutoffs = frozen["calibration"], frozen["cutoffs"]
    logit_delta = float(np.max(np.abs(reference.astype(np.float64) - actual.astype(np.float64))))
    raw_delta = float(np.max(np.abs(expit(ref) - expit(new))))
    calibrated_delta = float(np.max(np.abs(calibrated_probabilities(ref, calibration) - calibrated_probabilities(new, calibration))))
    binary_matches = int(np.sum((ref > cutoffs["binary_generated_margin_cutoff"]) == (new > cutoffs["binary_generated_margin_cutoff"])))
    selective_matches = int(np.sum(selective_decisions(ref, cutoffs) == selective_decisions(new, cutoffs)))
    result = {"records": len(ref), "max_logit_delta": logit_delta, "max_margin_delta": float(np.max(np.abs(ref - new))),
              "max_raw_probability_delta": raw_delta, "max_calibrated_probability_delta": calibrated_delta,
              "binary_prediction_matches": binary_matches, "selective_decision_matches": selective_matches}
    if (logit_delta > config["max_logit_delta"] or max(raw_delta, calibrated_delta) > config["max_probability_delta"] or
            binary_matches != len(ref) or selective_matches != len(ref)):
        raise ValueError(f"Export parity check failed: {result}")
    return result


def synthetic_examples(tokenizer, window: dict) -> list[dict]:
    texts = ["The lamp on the desk stopped working yesterday.",
             "The team's results were imperfect, but the analysis was useful.",
             "An unusually long interdisciplinary discussion can change a reader's interpretation.",
             "  Tabs\tand newlines\nshould preserve the same token sequence.  ",
             "Café, cafe\u0301, naïve, emoji 🙂, and 中文: tokenizer edge cases.",
             "A sentence with [PAD] inside it is not artificial batch padding.",
             "This document contains a series of notes about careful measurement and uncertainty. " * 24,
             "Short."]
    result = []
    for i, text in enumerate(texts):
        clipped = clip_text(text, tokenizer, window["max_length"], window["cls_id"], window["sep_id"])
        if clipped is None:
            raise ValueError("Unexpected empty synthetic fixture")
        result.append({"sample_id": f"synthetic-{i}", "label": 0, "original_text": text, **clipped})
    return result


def validation_batches(rows: list[dict]) -> dict[str, list[dict]]:
    ordered = sorted(rows, key=lambda row: (len(row["input_ids"]), row["sample_id"]))
    if len(ordered) < 8:
        raise ValueError("At least eight validation windows required for parity")
    mixed = [ordered[i * (len(ordered) - 1) // 7] for i in range(8)]
    return {"short_single": [ordered[0]], "long_single": [ordered[-1]], "mixed_batch": mixed}


def save_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run(root: Path, output: Path, allow_paging: bool = False) -> dict:
    config_path = root / "configs/onnx_export.json"
    config = read_json(config_path)
    if output.exists():
        raise FileExistsError(f"Export output already exists: {output}; use a new --output-dir")
    resources = require_resources(root, config, allow_paging)
    manifest = locked_window_manifest(root)
    freeze, freeze_hash = load_frozen_operating_points(root, manifest)
    experiment = config["experiment"]
    if experiment != "E4":
        raise ValueError("Version 1 deployment uses the preselected E4 transformer")
    folder, training, identity = frozen_artifact(root, experiment, manifest)
    frozen = freeze["experiments"][experiment]
    final = read_json(root / "reports/final/E4_test.json")
    if (identity != frozen["model_identity"] or final["model_identity"] != identity or
            final["frozen_operating_points_sha256"] != freeze_hash or final["evaluation_partition"] != "test"):
        raise ValueError("Deployment does not match the frozen and evaluated model")
    window, batch = manifest["window_config"], training["batch_config"]
    if config["runtime"]["intra_op_threads"] != training["config"]["cpu_threads"]:
        raise ValueError("ONNX and PyTorch must use the recorded CPU thread budget")
    tokenizer_path = root / "data/tokenizer/tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path, window)
    validation = development_rows(root, manifest, "validation")
    cases = validation_batches(validation)
    cases["synthetic_batch"] = synthetic_examples(tokenizer, window)
    inputs = {name: make_inputs(rows, window, batch) for name, rows in cases.items()}
    model = load_frozen_model(root, folder, training)
    replay = verify_validation_replay(model, training, folder, validation)
    references = {name: pytorch_logits(model, value) for name, value in inputs.items()}
    merged = model.merge_and_unload(safe_merge=True).eval()
    if any("lora_" in name or "modules_to_save" in name for name, _ in merged.named_parameters()):
        raise ValueError("Merged model still contains adapter wrappers")
    merge_checks = {name: check_parity(references[name], pytorch_logits(merged, value), frozen, config) for name, value in inputs.items()}
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "model.onnx"
    print("Exporting merged E4 model to ONNX (FP32, dynamic batch and sequence axes)", flush=True)
    start = time.perf_counter()
    export_logits(merged, inputs["mixed_batch"], model_path, config)
    export_seconds = time.perf_counter() - start
    del merged, model
    gc.collect()
    import onnx

    onnx.checker.check_model(str(model_path))
    session = make_ort_session(model_path, config["runtime"])
    ort_checks, predictions = {}, {}
    for name, value in inputs.items():
        predictions[name] = session.run(["logits"], value)[0]
        ort_checks[name] = check_parity(references[name], predictions[name], frozen, config)
    del session
    gc.collect()
    shutil.copyfile(tokenizer_path, output / "tokenizer.json")
    verify_file(output / "tokenizer.json", window["tokenizer_sha256"])
    margins = margins_from_logits(predictions["synthetic_batch"])
    probabilities = calibrated_probabilities(margins, frozen["calibration"])
    decisions = selective_decisions(margins, frozen["cutoffs"])
    fixtures = {"schema_version": 1, "note": "Original synthetic fixture texts for cross-runtime correctness, not detector-quality evaluation.",
                "cases": [{"text": row["original_text"], "input_ids": row["input_ids"], "logits": logit.tolist(),
                           "probability_generated_calibrated": float(probability),
                           "decision": {-1: "uncertain", 0: "human_like", 1: "generated_like"}[int(decision)]}
                          for row, logit, probability, decision in zip(cases["synthetic_batch"], predictions["synthetic_batch"], probabilities, decisions, strict=True)]}
    save_json(output / "parity_cases.json", fixtures)
    manifest_out = {"schema_version": 1, "experiment": experiment, "model_file": "model.onnx", "model_sha256": file_sha256(model_path),
                    "model_bytes": model_path.stat().st_size, "tokenizer_file": "tokenizer.json", "tokenizer_sha256": window["tokenizer_sha256"],
                    "parity_cases_sha256": file_sha256(output / "parity_cases.json"), "model_identity": identity,
                    "frozen_operating_points_sha256": freeze_hash, "export_config_sha256": file_sha256(config_path),
                    "window_config": window, "pad_token_id": batch["pad_token_id"], "pad_to_multiple_of": batch["pad_to_multiple_of"],
                    "class_labels": ["human", "generated"], "calibration": frozen["calibration"], "cutoffs": frozen["cutoffs"],
                    "opset": config["opset"], "precision": config["precision"], "runtime": config["runtime"], "onnxruntime_version": version("onnxruntime")}
    save_json(output / "bundle.json", manifest_out)
    report = {"schema_version": 1, "bundle": manifest_out, "bundle_sha256": file_sha256(output / "bundle.json"),
              "resources_before_export": resources, "export_seconds": export_seconds, "validation_replay": replay,
              "checked_batch_shapes": {name: list(value["input_ids"].shape) for name, value in inputs.items()},
              "merge_parity": merge_checks, "onnx_parity": ort_checks, "process_memory": peak_process_memory(),
              "packages": {name: version(name) for name in ("torch", "transformers", "peft", "onnx", "onnxruntime", "numpy", "tokenizers")},
              "note": "Export parity only, on validation and original synthetic inputs; no test evaluation or tuning performed."}
    save_json(output / "export_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/deployment/E4"))
    parser.add_argument("--allow-paging", action="store_true", help="Opt into slower, guarded Windows paging when physical RAM is constrained")
    args = parser.parse_args()
    report = run(Path.cwd(), args.output_dir, args.allow_paging)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
