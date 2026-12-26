"""Fit monotone sigmoid calibration and freeze operating points using development scores only."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from scripts.binary_metrics import binary_metrics
from scripts.experiment_data import read_jsonl, verify_file
from scripts.prepare_wikipedia import file_sha256
from scripts.score_development import DEVELOPMENT, EXPERIMENTS, development_rows, frozen_artifact, locked_window_manifest, read_json


def binary_inputs(labels, margins) -> tuple[np.ndarray, np.ndarray]:
    y, m = np.asarray(labels), np.asarray(margins, dtype=np.float64)
    if y.ndim != 1 or m.shape != y.shape or set(y.tolist()) != {0, 1} or not np.isfinite(m).all():
        raise ValueError("Both binary labels and one finite margin per sample are required")
    return y, m


def fit_sigmoid(labels, margins, minimum_slope: float = 1e-8) -> dict:
    y, m = binary_inputs(labels, margins)
    if not 0 < minimum_slope <= 1:
        raise ValueError("The minimum calibration slope must be positive and at most one")

    def objective(parameters):
        slope, intercept = parameters
        z = slope * m + intercept
        loss = np.mean(np.logaddexp(0.0, z) - y * z)
        residual = expit(z) - y
        return float(loss), np.array([np.mean(residual * m), np.mean(residual)])

    result = minimize(objective, [1.0, 0.0], jac=True, method="L-BFGS-B",
                      bounds=[(minimum_slope, None), (None, None)], options={"maxiter": 1000, "gtol": 1e-9})
    if not result.success or not np.isfinite(result.x).all() or not math.isfinite(result.fun):
        raise RuntimeError(f"Calibration optimization failed: {result.message}")
    slope, intercept = map(float, result.x)
    if slope < minimum_slope or result.fun > objective([1.0, 0.0])[0] + 1e-8:
        raise RuntimeError("Calibration violates monotonicity or increased the fitting loss")
    return {"method": "monotone_platt_sigmoid", "slope": slope, "intercept": intercept,
            "optimization_iterations": int(result.nit), "fitted_records": len(y)}


def calibrated_probabilities(margins, calibration: dict) -> np.ndarray:
    m = np.asarray(margins, dtype=np.float64)
    slope, intercept = calibration["slope"], calibration["intercept"]
    if (m.ndim != 1 or not np.isfinite(m).all() or not math.isfinite(slope) or slope <= 0 or not math.isfinite(intercept)):
        raise ValueError("Expected finite margins and a valid positive-slope calibration")
    return expit(slope * m + intercept)


def probability_diagnostics(labels, margins, calibration: dict, bins: int) -> dict:
    y, m = binary_inputs(labels, margins)
    result = {}
    for name, z in (("raw", m), ("calibrated", calibration["slope"] * m + calibration["intercept"])):
        metrics = binary_metrics(y, expit(z), 0.5, bins)
        metrics["negative_log_likelihood"] = float(np.mean(np.logaddexp(0.0, z) - y * z))
        result[name] = metrics
    return result


def error_budget(rate: float, count: int) -> int:
    if not 0 <= rate < 1 or count < 1:
        raise ValueError("An error rate in [0,1) and a nonempty reference class are required")
    return int(Decimal(str(rate)) * count)


def select_cutoffs(labels, margins, calibration: dict, generated_fpr: float, human_fnr: float) -> dict:
    y, m = binary_inputs(labels, margins)
    human, generated = np.sort(m[y == 0]), np.sort(m[y == 1])
    fp_budget = error_budget(generated_fpr, len(human))
    fn_budget = error_budget(human_fnr, len(generated))
    # Strict inequalities exclude ties at the first disallowed observation.
    binary_cutoff = float(human[-fp_budget - 1])
    human_cutoff = float(generated[fn_budget])
    midpoint = -calibration["intercept"] / calibration["slope"]
    lower, upper = min(human_cutoff, midpoint), max(binary_cutoff, midpoint)
    if not all(math.isfinite(v) for v in (binary_cutoff, midpoint, lower, upper)):
        raise ValueError("Nonfinite operating point")
    return {"binary_generated_margin_cutoff": binary_cutoff,
            "binary_generated_probability_cutoff": float(calibrated_probabilities([binary_cutoff], calibration)[0]),
            "human_margin_cutoff": lower, "generated_margin_cutoff": upper,
            "human_probability_cutoff": float(calibrated_probabilities([lower], calibration)[0]),
            "generated_probability_cutoff": float(calibrated_probabilities([upper], calibration)[0]),
            "target_generated_false_positive_rate": generated_fpr, "target_human_false_negative_rate": human_fnr,
            "human_reference_records": len(human), "generated_reference_records": len(generated),
            "generated_false_positive_budget": fp_budget, "human_false_negative_budget": fn_budget,
            "decision_rule": "human if margin < human_margin_cutoff; generated if margin > generated_margin_cutoff; otherwise uncertain",
            "binary_rule": "generated if margin > binary_generated_margin_cutoff; otherwise human"}


def binary_operating_metrics(labels, margins, cutoff: float) -> dict:
    y, m = binary_inputs(labels, margins)
    predicted = m > cutoff
    tp, fp = int(np.sum(predicted & (y == 1))), int(np.sum(predicted & (y == 0)))
    fn, tn = int(np.sum(~predicted & (y == 1))), int(np.sum(~predicted & (y == 0)))
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn)
    return {"records": len(y), "margin_cutoff": cutoff, "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "false_positive_rate": fp / (fp + tn)}


def selective_decisions(margins, cutoffs: dict) -> np.ndarray:
    m = np.asarray(margins, dtype=np.float64)
    lower, upper = cutoffs["human_margin_cutoff"], cutoffs["generated_margin_cutoff"]
    if m.ndim != 1 or not np.isfinite(m).all() or not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("Invalid margins or overlapping selective cutoffs")
    return np.where(m < lower, 0, np.where(m > upper, 1, -1))


def selective_metrics(labels, margins, cutoffs: dict) -> dict:
    y, m = binary_inputs(labels, margins)
    predicted = selective_decisions(m, cutoffs)
    human, generated = y == 0, y == 1
    covered = predicted != -1
    counts = {name: {"human": int(np.sum(mask & (predicted == 0))),
                    "uncertain": int(np.sum(mask & (predicted == -1))),
                    "generated": int(np.sum(mask & (predicted == 1)))}
              for name, mask in (("actual_human", human), ("actual_generated", generated))}
    return {"records": len(y), "decision_counts": counts, "coverage": float(np.mean(covered)),
            "abstention_rate": float(np.mean(~covered)),
            "selective_accuracy": float(np.mean(predicted[covered] == y[covered])) if covered.any() else None,
            "human_coverage": float(np.mean(covered[human])), "generated_coverage": float(np.mean(covered[generated])),
            "human_false_positive_rate": counts["actual_human"]["generated"] / int(human.sum()),
            "generated_false_human_rate": counts["actual_generated"]["human"] / int(generated.sum()),
            "generated_detection_rate": counts["actual_generated"]["generated"] / int(generated.sum())}


def human_group_error(rows: list[dict], flagged) -> dict:
    if len(rows) != len(flagged):
        raise ValueError("Group error flags must match rows")
    human_groups = {r["leakage_group_id"] for r in rows if r["label"] == 0}
    flagged_groups = {r["leakage_group_id"] for r, flag in zip(rows, flagged, strict=True) if r["label"] == 0 and flag}
    if not human_groups:
        raise ValueError("No human groups")
    return {"human_groups": len(human_groups), "groups_with_any_false_positive": len(flagged_groups),
            "group_false_positive_rate": len(flagged_groups) / len(human_groups)}


def read_verified_scores(folder: Path, score_report: dict, partition: str, rows: list[dict], manifest: dict) -> np.ndarray:
    if partition not in DEVELOPMENT or score_report["smoke_records"] is not None:
        raise ValueError("Only full calibration/threshold score files are permitted")
    info = score_report["partitions"][partition]
    if (info["records"] != len(rows) or info["full_partition_records"] != len(rows) or
            info["input_sha256"] != manifest["output_sha256"][partition] or
            info["labels"] != dict(Counter(str(r["label"]) for r in rows))):
        raise ValueError("Score report does not match the locked partition")
    path = folder / f"{partition}_scores.jsonl"
    verify_file(path, info["scores_sha256"])
    predictions = read_jsonl(path)
    if [(p["sample_id"], p["label"]) for p in predictions] != [(r["sample_id"], r["label"]) for r in rows]:
        raise ValueError("Score IDs or labels differ from the locked partition order")
    _, margins = binary_inputs([r["label"] for r in rows], [p["margin"] for p in predictions])
    probabilities = np.asarray([p["probability_generated"] for p in predictions], dtype=np.float64)
    if not np.allclose(probabilities, expit(margins), rtol=0.0, atol=1e-12):
        raise ValueError("Saved raw probabilities differ from sigmoid margins")
    return margins


def run(root: Path, scores_dir: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Calibration output already exists: {output}")
    manifest = locked_window_manifest(root)
    manifest_hash = file_sha256(root / "data/windows/split.manifest.json")
    config_path = root / "configs/calibration.json"
    config = read_json(config_path)
    if config["method"] != "monotone_platt_sigmoid":
        raise ValueError("Unknown calibration method")
    cal_rows, threshold_rows = (development_rows(root, manifest, p) for p in DEVELOPMENT)
    for key in ("sample_id", "source_group_id", "leakage_group_id", "window_fingerprint", "input_ids_sha256"):
        if {r[key] for r in cal_rows} & {r[key] for r in threshold_rows}:
            raise ValueError(f"Calibration/threshold leakage: {key}")
    cal_labels = [r["label"] for r in cal_rows]
    threshold_labels = [r["label"] for r in threshold_rows]
    minimum_groups = manifest["config"]["minimum_threshold_human_groups"]
    if human_group_error(threshold_rows, np.zeros(len(threshold_rows), dtype=bool))["human_groups"] < minimum_groups:
        raise ValueError("Insufficient independent human threshold groups")
    experiments = {}
    for experiment in EXPERIMENTS:
        _, _, identity = frozen_artifact(root, experiment, manifest)
        folder = scores_dir / experiment
        report_path = folder / "score_report.json"
        report = read_json(report_path)
        if (report["model_identity"] != identity or report["window_manifest_sha256"] != manifest_hash or
                set(report["partitions"]) != set(DEVELOPMENT) or report["smoke_records"] is not None):
            raise ValueError(f"Scores belong to a different model, window manifest or smoke run: {experiment}")
        cal_margins = read_verified_scores(folder, report, "calibration", cal_rows, manifest)
        threshold_margins = read_verified_scores(folder, report, "threshold", threshold_rows, manifest)
        calibration = fit_sigmoid(cal_labels, cal_margins, config["minimum_positive_slope"])
        cutoffs = select_cutoffs(threshold_labels, threshold_margins, calibration,
                                config["target_generated_false_positive_rate"], config["target_human_false_negative_rate"])
        binary = binary_operating_metrics(threshold_labels, threshold_margins, cutoffs["binary_generated_margin_cutoff"])
        selective = selective_metrics(threshold_labels, threshold_margins, cutoffs)
        if (binary["confusion_matrix"]["fp"] > cutoffs["generated_false_positive_budget"] or
                selective["decision_counts"]["actual_human"]["generated"] > cutoffs["generated_false_positive_budget"] or
                selective["decision_counts"]["actual_generated"]["human"] > cutoffs["human_false_negative_budget"]):
            raise RuntimeError("Selected cutoffs exceed the empirical error budgets")
        experiments[experiment] = {"model_identity": identity, "score_report_sha256": file_sha256(report_path),
                                   "development_scoring": report, "calibration": calibration, "cutoffs": cutoffs,
                                   "calibration_fit_diagnostics": probability_diagnostics(cal_labels, cal_margins, calibration, config["calibration_bins"]),
                                   "threshold_partition_diagnostics": probability_diagnostics(threshold_labels, threshold_margins, calibration, config["calibration_bins"]),
                                   "threshold_binary_operating_point": binary, "threshold_selective_metrics": selective,
                                   "threshold_human_group_error": human_group_error(threshold_rows, threshold_margins > cutoffs["binary_generated_margin_cutoff"]),
                                   "threshold_selective_human_group_error": human_group_error(threshold_rows, selective_decisions(threshold_margins, cutoffs) == 1)}
        print(f"{experiment}: target-FPR recall {binary['recall']:.4f}; FPR {binary['false_positive_rate']:.4f}; "
              f"selective coverage {selective['coverage']:.4f}", flush=True)
    result = {"schema_version": 1, "window_manifest_sha256": manifest_hash, "config_sha256": file_sha256(config_path),
              "config": config, "calibration_records": len(cal_rows), "threshold_records": len(threshold_rows),
              "development_prediction_records": len(EXPERIMENTS) * (len(cal_rows) + len(threshold_rows)),
              "experiments": experiments,
              "note": "Calibration fitted only on calibration windows. Cutoffs chosen only on threshold windows; their empirical rates are not guarantees on unseen text. The final test was not opened."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", type=Path, default=Path("artifacts/development_scores/full"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/calibration/operating_points.json"))
    args = parser.parse_args()
    run(Path.cwd(), args.scores_dir, args.output)
    print(f"Frozen operating points written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
