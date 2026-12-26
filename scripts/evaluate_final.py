"""Evaluate a frozen model once on the locked final test, without fitting or retuning."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from scripts.calibrate import (binary_operating_metrics, calibrated_probabilities, human_group_error,
                               probability_diagnostics, selective_decisions, selective_metrics)
from scripts.experiment_data import read_jsonl, verify_file
from scripts.prepare_wikipedia import file_sha256, fingerprint
from scripts.prepare_windows import summarize, token_fingerprint
from scripts.score_development import (EXPERIMENTS, development_rows, frozen_artifact, load_frozen_model,
                                       locked_window_manifest, read_json, score_rows, verify_validation_replay)
from scripts.split_documents import write_jsonl
from scripts.train_baseline import peak_process_memory


def load_frozen_operating_points(root: Path, manifest: dict) -> tuple[dict, str]:
    path = root / "reports/calibration/operating_points.json"
    freeze = read_json(path)
    if (freeze != read_json(root / "artifacts/calibration/operating_points.json") or
            freeze["window_manifest_sha256"] != file_sha256(root / "data/windows/split.manifest.json") or
            freeze["config_sha256"] != file_sha256(root / "configs/calibration.json") or
            freeze["config"] != read_json(root / "configs/calibration.json") or set(freeze["experiments"]) != set(EXPERIMENTS) or
            freeze["calibration_records"] != manifest["partitions"]["calibration"]["records"] or
            freeze["threshold_records"] != manifest["partitions"]["threshold"]["records"] or
            freeze["development_prediction_records"] != len(EXPERIMENTS) * (freeze["calibration_records"] + freeze["threshold_records"])):
        raise ValueError("Frozen operating points differ from the verified calibration run")
    return freeze, file_sha256(path)


def verify_test_rows(rows: list[dict], manifest: dict) -> None:
    config, window = manifest["config"], manifest["window_config"]
    seen = set()
    for row in rows:
        ids = row["input_ids"]
        expected_domain = "unseen" if row["domain"] in config["heldout_domains"] else "seen"
        expected_generator = ("human" if row["label"] == 0 else
                              "unseen" if row["generator_family"] in config["heldout_generator_families"] else "seen")
        if (row["sample_id"] in seen or row["partition"] != "test" or type(row["label"]) is not int or row["label"] not in (0, 1) or
                row["domain_status"] != expected_domain or row["generator_status"] != expected_generator or
                (row["generator_family"] == "human") != (row["label"] == 0) or
                not row["leakage_group_id"] or not row["source_group_id"]):
            raise ValueError("Unexpected duplicate, label or shift metadata in locked test")
        seen.add(row["sample_id"])
        if (not row["text"].strip() or not 3 <= len(ids) <= window["max_length"] or ids[0] != window["cls_id"] or
                ids[-1] != window["sep_id"] or any(type(i) is not int or not 0 <= i < window["vocab_size"] for i in ids) or
                token_fingerprint(ids) != row["input_ids_sha256"] or fingerprint(row["text"]) != row["window_fingerprint"]):
            raise ValueError("Invalid shared input window in locked test")
    if summarize(rows) != manifest["partitions"]["test"]:
        raise ValueError("Locked test counts differ from the audited window manifest")


def panel_indices(rows: list[dict]) -> dict[str, list[int]]:
    panels = {}
    for domain in ("seen", "unseen"):
        for generator in ("seen", "unseen"):
            idx = [i for i, row in enumerate(rows) if row["domain_status"] == domain and
                   (row["label"] == 0 or row["generator_status"] == generator)]
            if {rows[i]["label"] for i in idx} != {0, 1}:
                raise ValueError(f"Empty class in {domain} domain/{generator} generator test panel")
            panels[f"{domain}_domain_{generator}_generator"] = idx
    return panels


def load_locked_test(root: Path, manifest: dict) -> list[dict]:
    source_path = root / "data/splits/split.manifest.json"
    verify_file(source_path, manifest["source_split_manifest_sha256"])
    source = read_json(source_path)
    if (source != read_json(root / "reports/data/split_validation.json") or any(source["crossings"].values())):
        raise ValueError("Original split no longer matches the recorded grouping audit")
    path = root / "data/windows/test.jsonl"
    verify_file(path, manifest["output_sha256"]["test"])
    rows = read_jsonl(path)
    verify_test_rows(rows, manifest)
    for name, idx in panel_indices(rows).items():
        human = sum(rows[i]["label"] == 0 for i in idx)
        if {"human_records": human, "generated_records": len(idx) - human} != source["test_panels"][name]:
            raise ValueError(f"Held-out panel membership differs from the recorded split: {name}")
    return rows


def grouped_bootstrap(rows: list[dict], margins: np.ndarray, calibration: dict, cutoffs: dict, config: dict) -> dict:
    """Percentile intervals from resampling entire leakage groups, not individual variants."""
    n, confidence = config["bootstrap_replicates"], config["confidence_level"]
    if type(n) is not int or n < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap configuration")
    y = np.asarray([row["label"] for row in rows])
    groups, codes = np.unique([row["leakage_group_id"] for row in rows], return_inverse=True)
    if len(groups) < 2 or set(y.tolist()) != {0, 1}:
        raise ValueError("Grouped intervals require at least two groups and both classes")
    rng = np.random.default_rng(config["bootstrap_seed"])
    generated = margins > cutoffs["binary_generated_margin_cutoff"]
    default = calibrated_probabilities(margins, calibration) >= .5
    decisions = selective_decisions(margins, cutoffs)
    human = y == 0
    samples = {key: [] for key in ("margin_auroc", "calibrated_f1_at_0_5", "frozen_fpr", "frozen_recall", "selective_coverage", "selective_accuracy")}
    for _ in range(n):
        multiplicity = np.bincount(rng.integers(0, len(groups), size=len(groups)), minlength=len(groups))
        weights = multiplicity[codes]
        nh, na = weights[human].sum(), weights[~human].sum()
        if nh == 0 or na == 0:
            continue
        samples["margin_auroc"].append(float(roc_auc_score(y, margins, sample_weight=weights)))
        tp = weights[default & ~human].sum()
        fp, fn = weights[default & human].sum(), weights[~default & ~human].sum()
        samples["calibrated_f1_at_0_5"].append(float(2 * tp / (2 * tp + fp + fn)))
        samples["frozen_fpr"].append(float(weights[generated & human].sum() / nh))
        samples["frozen_recall"].append(float(weights[generated & ~human].sum() / na))
        covered = weights[decisions != -1].sum()
        samples["selective_coverage"].append(float(covered / weights.sum()))
        if covered:
            samples["selective_accuracy"].append(float(weights[decisions == y].sum() / covered))
    alpha = (1 - confidence) / 2
    intervals = {key: ({"lower": float(np.quantile(v, alpha)), "upper": float(np.quantile(v, 1 - alpha)),
                         "valid_replicates": len(v)} if v else None) for key, v in samples.items()}
    return {"method": "leakage_group_percentile_bootstrap", "groups": len(groups), "replicates_requested": n,
            "confidence_level": confidence, "seed": config["bootstrap_seed"], "intervals": intervals}


def metric_block(rows: list[dict], margins: np.ndarray, frozen: dict, bins: int, bootstrap: dict | None = None) -> dict:
    labels = [row["label"] for row in rows]
    calibration, cutoffs = frozen["calibration"], frozen["cutoffs"]
    if set(labels) != {0, 1} or len(labels) != len(margins):
        raise ValueError("Metric block requires both classes and matched margins")
    out = {"records": len(rows), "human_records": labels.count(0), "generated_records": labels.count(1),
           "leakage_groups": len({row["leakage_group_id"] for row in rows}),
           "margin_auroc": float(roc_auc_score(labels, margins)),
           "probability_diagnostics_at_0_5": probability_diagnostics(labels, margins, calibration, bins),
           "frozen_binary_operating_point": binary_operating_metrics(labels, margins, cutoffs["binary_generated_margin_cutoff"]),
           "selective_metrics": selective_metrics(labels, margins, cutoffs),
           "frozen_human_group_error": human_group_error(rows, margins > cutoffs["binary_generated_margin_cutoff"]),
           "selective_human_group_error": human_group_error(rows, selective_decisions(margins, cutoffs) == 1)}
    if bootstrap is not None:
        out["grouped_bootstrap"] = grouped_bootstrap(rows, margins, calibration, cutoffs, bootstrap)
    return out


def positive_breakdown(rows: list[dict], margins: np.ndarray, frozen: dict, field: str) -> dict:
    calibration, cutoffs = frozen["calibration"], frozen["cutoffs"]
    result = {}
    for group in sorted({row[field] for row in rows if row["label"] == 1}):
        idx = [i for i, row in enumerate(rows) if row["label"] == 1 and row[field] == group]
        scores = margins[idx]
        decisions = selective_decisions(scores, cutoffs)
        result[group] = {"generated_records": len(idx), "domains": sorted({rows[i]["domain"] for i in idx}),
                         "generator_status": sorted({rows[i]["generator_status"] for i in idx}),
                         "raw_recall_at_0_5": float(np.mean(scores >= 0)),
                         "calibrated_recall_at_0_5": float(np.mean(calibrated_probabilities(scores, calibration) >= .5)),
                         "frozen_recall": float(np.mean(scores > cutoffs["binary_generated_margin_cutoff"])),
                         "selective_detection_rate": float(np.mean(decisions == 1)), "abstention_rate": float(np.mean(decisions == -1)),
                         "false_human_rate": float(np.mean(decisions == 0))}
    return result


def evaluate(rows: list[dict], margins: np.ndarray, frozen: dict, bins: int, bootstrap: dict) -> dict:
    def block(indices, intervals=False):
        return metric_block([rows[i] for i in indices], margins[indices], frozen, bins, bootstrap if intervals else None)

    panels = {name: block(indices, True) for name, indices in panel_indices(rows).items()}
    domains = {domain: block([i for i, row in enumerate(rows) if row["domain"] == domain]) for domain in sorted({row["domain"] for row in rows})}
    return {"pooled": metric_block(rows, margins, frozen, bins, bootstrap), "shift_panels": panels, "domains": domains,
            "generators": positive_breakdown(rows, margins, frozen, "generator"),
            "generator_families": positive_breakdown(rows, margins, frozen, "generator_family"),
            "notes": {"panels": "Human windows are reused between seen/unseen generator panels of the same domain status; pooled results count each window once.",
                      "generators": "Generator breakdowns are positive-only; FPR is undefined for generator-only samples. See domain and pooled human FPR.",
                      "intervals": "Intervals resample leakage groups conditional on fixed models and cutoffs; they do not include training variability or future distribution shift.",
                      "language_background": "No verified writer language-background labels in these test windows; subgroup claims about non-native English are not supported."}}


def run(root: Path, experiment: str, output: Path, confirm_final: bool = False) -> dict:
    if not confirm_final:
        raise ValueError("Explicit final-test confirmation is required")
    if output.exists():
        raise FileExistsError(f"Final test output already exists: {output}")
    manifest = locked_window_manifest(root)
    freeze, frozen_hash = load_frozen_operating_points(root, manifest)
    folder, training, identity = frozen_artifact(root, experiment, manifest)
    frozen = freeze["experiments"][experiment]
    if frozen["model_identity"] != identity:
        raise ValueError("The frozen calibration belongs to another trained model")
    config_path = root / "configs/final_evaluation.json"
    config = read_json(config_path)
    model = load_frozen_model(root, folder, training)
    replay = verify_validation_replay(model, training, folder, development_rows(root, manifest, "validation"))
    rows = load_locked_test(root, manifest)
    output.mkdir(parents=True, exist_ok=False)
    print(f"{experiment}: locked final test, {len(rows)} windows", flush=True)
    start = time.perf_counter()
    margins = score_rows(model, training, rows, progress=True)
    score_seconds = time.perf_counter() - start
    calibrated = calibrated_probabilities(margins, frozen["calibration"])
    binary = margins > frozen["cutoffs"]["binary_generated_margin_cutoff"]
    decisions = selective_decisions(margins, frozen["cutoffs"])
    # Save only identifiers, labels and scores, never source text or tokens.
    predictions_hash = write_jsonl(output / "test_predictions.jsonl", [
        {"sample_id": row["sample_id"], "label": row["label"], "margin": float(margin), "probability_generated_raw": float(raw),
         "probability_generated_calibrated": float(probability), "frozen_binary_prediction": int(flag),
         "decision": {-1: "uncertain", 0: "human_like", 1: "generated_like"}[int(decision)]}
        for row, margin, raw, probability, flag, decision in zip(rows, margins, expit(margins), calibrated, binary, decisions, strict=True)])
    print(f"{experiment}: computing locked metrics and grouped confidence intervals", flush=True)
    metrics = evaluate(rows, margins, frozen, freeze["config"]["calibration_bins"], config)
    report = {"schema_version": 1, "experiment": experiment, "model_identity": identity,
              "evaluation_partition": "test", "test_input_sha256": manifest["output_sha256"]["test"],
              "frozen_operating_points_sha256": frozen_hash, "evaluation_config_sha256": file_sha256(config_path),
              "evaluation_config": config, "validation_replay": replay, "test_predictions_sha256": predictions_hash,
              "device": "cpu", "score_seconds": score_seconds, "score_windows_per_second": len(rows) / score_seconds,
              "process_memory": peak_process_memory(), "gpu_peak_memory_mib": None, "calibration": frozen["calibration"],
              "cutoffs": frozen["cutoffs"], "metrics": metrics,
              "note": "Final held-out evaluation with frozen calibration and decision rules. No model fitting, threshold selection or parameter tuning performed."}
    with (output / "test_report.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--confirm-final", action="store_true", help="Explicitly permit opening the locked final test")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/final_evaluation"))
    args = parser.parse_args()
    if not args.confirm_final:
        parser.error("--confirm-final is required; all model/threshold decisions must already be frozen")
    output = args.output_dir / args.experiment
    report = run(Path.cwd(), args.experiment, output, args.confirm_final)
    p = report["metrics"]["pooled"]
    print(json.dumps({"experiment": args.experiment, "records": p["records"], "auroc": p["margin_auroc"],
                      "frozen_binary_operating_point": p["frozen_binary_operating_point"], "selective_metrics": p["selective_metrics"],
                      "score_seconds": report["score_seconds"], "score_windows_per_second": report["score_windows_per_second"],
                      "report": str(output / "test_report.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
