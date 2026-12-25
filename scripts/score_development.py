"""Replay frozen training artifacts and score only calibration/threshold windows."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.experiment_data import read_jsonl, verify_development_rows, verify_file
from scripts.prepare_wikipedia import file_sha256
from scripts.prepare_windows import KEYS, REPRESENTATION
from scripts.split_documents import write_jsonl
from scripts.train_baseline import peak_process_memory


EXPERIMENTS = {"E1": ("baseline", "wiki_only"), "E2": ("transformer", "wiki_only"),
               "E3": ("baseline", "mixed"), "E4": ("transformer", "mixed")}
DEVELOPMENT = ("calibration", "threshold")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def locked_window_manifest(root: Path) -> dict:
    manifest = read_json(root / "data/windows/split.manifest.json")
    if (manifest != read_json(root / "reports/data/window_validation.json") or
            manifest.get("input_representation") != REPRESENTATION or
            manifest.get("crossings_after") != dict.fromkeys(KEYS, 0)):
        raise ValueError("Windows do not match the recorded leakage audit")
    return manifest


def development_rows(root: Path, manifest: dict, partition: str) -> list[dict]:
    if partition not in (*DEVELOPMENT, "validation"):
        raise ValueError("Only validation, calibration and threshold windows may be opened here")
    path = root / "data/windows" / f"{partition}.jsonl"
    verify_file(path, manifest["output_sha256"][partition])
    rows = read_jsonl(path)
    verify_development_rows(rows, partition, manifest["window_config"])
    expected = manifest["partitions"][partition]
    if (len(rows) != expected["records"] or
            dict(Counter(str(row["label"]) for row in rows)) != expected["labels"] or
            len({row["leakage_group_id"] for row in rows}) != expected["groups"]):
        raise ValueError(f"Partition counts do not match the locked manifest: {partition}")
    return rows


def frozen_artifact(root: Path, experiment: str, manifest: dict) -> tuple[Path, dict, dict]:
    family, condition = EXPERIMENTS[experiment]
    report_path = root / "reports" / family / f"{experiment}_validation.json"
    folder = root / "artifacts" / family / ("runs/full" if family == "transformer" else "full") / condition
    report = read_json(report_path)
    if (report != read_json(folder / "validation_report.json") or report["experiment"] != experiment or
            report["condition"] != condition or report["smoke_pairs"] is not None or
            report["evaluation_partition"] != "validation"):
        raise ValueError("Expected the recorded full validation run, not a smoke or modified model")
    lineage = report["lineage"]
    if (lineage["window_config"] != manifest["window_config"] or
            lineage["tokenizer_sha256"] != manifest["tokenizer_sha256"] or
            lineage["window_train_sha256"] != manifest["output_sha256"]["train"] or
            lineage["window_validation_sha256"] != manifest["output_sha256"]["validation"]):
        raise ValueError("Training artifact belongs to a different window manifest")
    verify_file(root / "data/cohorts/windowed/cohorts.manifest.json", lineage["cohort_manifest_sha256"])
    verify_file(root / "data/cohorts/windowed" / f"{condition}.jsonl", lineage["pair_index_sha256"])
    identity = {"experiment": experiment, "family": family, "condition": condition,
                "validation_report_sha256": file_sha256(report_path)}
    if family == "baseline":
        identity["model_sha256"] = verify_file(folder / "model.joblib", report["model_sha256"])
    else:
        identity["adapter_sha256"] = verify_file(folder / "adapter/adapter_model.safetensors", report["adapter_sha256"])
        config_path = folder / "adapter/adapter_config.json"
        config, lora, spec = read_json(config_path), report["lora_config"], report["config"]["checkpoint"]
        if (config["base_model_name_or_path"] != spec["model_id"] or config["revision"] != spec["revision"] or
                config["r"] != lora["rank"] or config["lora_alpha"] != lora["alpha"] or
                config["lora_dropout"] != lora["dropout"] or set(config["target_modules"]) != set(lora["target_modules"]) or
                not set(lora["modules_to_save"]).issubset(config["modules_to_save"])):
            raise ValueError("Adapter configuration does not match the training report")
        identity["adapter_config_sha256"] = file_sha256(config_path)
        identity["checkpoint"] = report["checkpoint"]
    verify_file(folder / "validation_predictions.jsonl", report["validation_predictions_sha256"])
    return folder, report, identity


def load_frozen_model(root: Path, folder: Path, report: dict):
    if report["model"] == "tfidf_logistic_regression":
        import joblib

        model = joblib.load(folder / "model.joblib")
        if model.classes_.tolist() != [0, 1]:
            raise ValueError("Unexpected baseline class order")
        return model

    from peft import PeftModel
    from scripts.pretrained_checkpoint import load_pretrained_base, verify_checkpoint
    from scripts.train_distilbert import seed_training

    spec = report["config"]["checkpoint"]
    directory = root / "artifacts/distilbert-base"
    if verify_checkpoint(directory, spec) != report["checkpoint"]:
        raise ValueError("Base checkpoint differs from the trained model")
    seed_training(report["lora_config"]["seed"], report["config"]["cpu_threads"])
    base, _ = load_pretrained_base(directory, spec, report["lora_config"]["seed"])
    model = PeftModel.from_pretrained(base, str(folder / "adapter"), is_trainable=False)
    return model.eval()


def score_rows(model, report: dict, rows: list[dict], progress: bool = False) -> np.ndarray:
    """Return uncalibrated generated-vs-human log-odds, preserving sample order."""
    if not rows:
        raise ValueError("Cannot score an empty partition")
    if report["model"] == "tfidf_logistic_regression":
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=report["config"]["threads"]):
            margins = np.asarray(model.decision_function([row["text"] for row in rows]), dtype=np.float64)
    else:
        import torch
        from scripts.train_distilbert import ordered_logits

        parts = []
        batch = report["batch_config"]
        chunk_size = 32 * batch["validation_batch_size"]
        for start in range(0, len(rows), chunk_size):
            logits = ordered_logits(model, rows[start:start + chunk_size], report["lineage"]["window_config"], batch, torch.device("cpu"))
            parts.append(logits[:, 1].astype(np.float64) - logits[:, 0].astype(np.float64))
            if progress and ((start // chunk_size + 1) % 4 == 0 or start + chunk_size >= len(rows)):
                print(f"  Scored {min(start + chunk_size, len(rows))}/{len(rows)} windows", flush=True)
        margins = np.concatenate(parts)
    if margins.shape != (len(rows),) or not np.isfinite(margins).all():
        raise ValueError("Expected one finite margin per input window")
    return margins


def verify_validation_replay(model, report: dict, folder: Path, validation: list[dict]) -> dict:
    saved = read_jsonl(folder / "validation_predictions.jsonl")
    ids = lambda rows: [(row["sample_id"], row["label"]) for row in rows]
    if ids(saved) != ids(validation):
        raise ValueError("Saved validation predictions are out of order or belong to different examples")
    n = report.get("batch_config", {}).get("validation_batch_size", 8)
    actual = score_rows(model, report, validation[:n])
    expected = np.asarray([row["probability_generated"] for row in saved[:n]], dtype=np.float64)
    probability_delta = float(np.max(np.abs(expit(actual) - expected)))
    if probability_delta > 1e-6:
        raise ValueError(f"Restored model probabilities differ from saved validation predictions: {probability_delta}")
    result = {"records": min(n, len(validation)), "max_probability_delta": probability_delta}
    if report["model"] == "pretrained_distilbert_lora":
        expected_margins = np.asarray([row["logits"][1] - row["logits"][0] for row in saved[:n]])
        margin_delta = float(np.max(np.abs(actual - expected_margins)))
        if margin_delta > 2e-5:
            raise ValueError(f"Restored adapter margins differ from saved logits: {margin_delta}")
        result["max_margin_delta"] = margin_delta
    return result


def run(root: Path, experiment: str, output: Path, smoke_records: int | None = None) -> dict:
    if output.exists():
        raise FileExistsError(f"Score output already exists: {output}; choose a different output directory")
    if smoke_records is not None and smoke_records < 2:
        raise ValueError("Smoke scoring requires at least two windows")
    manifest = locked_window_manifest(root)
    folder, training, identity = frozen_artifact(root, experiment, manifest)
    model = load_frozen_model(root, folder, training)
    replay = verify_validation_replay(model, training, folder, development_rows(root, manifest, "validation"))
    output.mkdir(parents=True, exist_ok=False)
    partitions = {}
    for partition in DEVELOPMENT:
        rows = development_rows(root, manifest, partition)
        total = len(rows)
        if smoke_records is not None:
            if smoke_records > total:
                raise ValueError("Smoke limit exceeds partition size")
            rows = rows[:smoke_records]
        print(f"{experiment}: {partition}, {len(rows)} windows", flush=True)
        start = time.perf_counter()
        margins = score_rows(model, training, rows, progress=True)
        elapsed = time.perf_counter() - start
        digest = write_jsonl(output / f"{partition}_scores.jsonl", [
            {"sample_id": row["sample_id"], "label": row["label"], "margin": float(margin),
             "probability_generated": float(probability)}
            for row, margin, probability in zip(rows, margins, expit(margins), strict=True)])
        partitions[partition] = {"records": len(rows), "full_partition_records": total,
                                 "input_sha256": manifest["output_sha256"][partition], "scores_sha256": digest,
                                 "score_seconds": elapsed, "labels": dict(Counter(str(row["label"]) for row in rows))}
    result = {"schema_version": 1, "model_identity": identity, "device": "cpu", "smoke_records": smoke_records,
              "window_manifest_sha256": file_sha256(root / "data/windows/split.manifest.json"),
              "validation_replay": replay, "partitions": partitions, "process_memory": peak_process_memory(),
              "note": "Raw development scores only. No calibration fitted, threshold selected or final test opened."}
    (output / "score_report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--smoke-records", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/development_scores"))
    args = parser.parse_args()
    output = args.output_dir / ("smoke" if args.smoke_records is not None else "full") / args.experiment
    result = run(Path.cwd(), args.experiment, output, args.smoke_records)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
