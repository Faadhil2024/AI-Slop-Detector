"""Train a CPU TF-IDF/logistic-regression detector and score validation only."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
import warnings
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from scripts.binary_metrics import binary_metrics
from scripts.experiment_data import CONDITIONS, load_experiment_data
from scripts.prepare_wikipedia import file_sha256
from scripts.split_documents import write_jsonl


def build_pipeline(config: dict) -> Pipeline:
    def vectorizer(name, analyzer):
        settings = dict(config[name])
        settings["ngram_range"] = tuple(settings["ngram_range"])
        return TfidfVectorizer(analyzer=analyzer, sublinear_tf=True, norm="l2", dtype=np.float32, **settings)

    features = FeatureUnion([("word", vectorizer("word_tfidf", "word")),
                             ("char", vectorizer("char_tfidf", "char"))], n_jobs=1)
    classifier = LogisticRegression(random_state=config["seed"], **config["logistic_regression"])
    return Pipeline([("tfidf", features), ("classifier", classifier)])


def peak_process_memory() -> dict | None:
    if platform.system() == "Windows":
        try:
            import psutil
            return {"peak_working_set_mib": psutil.Process().memory_info().peak_wset / 1024**2,
                    "scope": "whole Python process lifetime, including imports and data loading"}
        except (ImportError, AttributeError, OSError):
            return None
    try:
        import resource
        scale = 1024**2 if platform.system() == "Darwin" else 1024
        return {"peak_working_set_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale,
                "scope": "whole Python process lifetime, including imports and data loading"}
    except ImportError:
        return None


def validation_breakdown(rows: list[dict], scores: np.ndarray, threshold: float, bins: int) -> dict:
    out = {"domains": {}, "generators": {}}
    for domain in sorted({r["domain"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["domain"] == domain]
        labels = [rows[i]["label"] for i in idx]
        if set(labels) == {0, 1}:
            out["domains"][domain] = binary_metrics(labels, scores[idx], threshold, bins)
    for generator in sorted({r["generator"] for r in rows if r["label"] == 1}):
        idx = [i for i, r in enumerate(rows) if r["label"] == 1 and r["generator"] == generator]
        out["generators"][generator] = {"generated_records": len(idx), "recall": float(np.mean(scores[idx] >= threshold))}
    return out


def run_training(config_path: Path, window_dir: Path, cohort_dir: Path, output_dir: Path,
                 condition: str, smoke_pairs: int | None = None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["threads"] < 1:
        raise ValueError("Thread count must be positive")
    train, validation, lineage = load_experiment_data(window_dir, cohort_dir, condition, smoke_pairs, config["seed"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_dir).free < 256 * 1024**2:
        raise OSError("At least 256 MiB free space is required for baseline artifacts")
    train_texts, train_labels = [r["text"] for r in train], [r["label"] for r in train]
    val_texts, val_labels = [r["text"] for r in validation], [r["label"] for r in validation]
    pipeline = build_pipeline(config)
    with threadpool_limits(limits=config["threads"]):
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(train_texts, train_labels)
        fit_seconds = time.perf_counter() - start
        if pipeline.classes_.tolist() != [0, 1]:
            raise ValueError("Expected probability column 1 to represent generated text")
        start = time.perf_counter()
        scores = pipeline.predict_proba(val_texts)[:, 1]
        predict_seconds = time.perf_counter() - start
        threshold, bins = config["validation_threshold"], config["calibration_bins"]
        metrics = binary_metrics(val_labels, scores, threshold, bins)
        features = {name: len(vectorizer.vocabulary_) for name, vectorizer in pipeline.named_steps["tfidf"].transformer_list}
        model_path = output_dir / "model.joblib"
        with NamedTemporaryFile(dir=output_dir, suffix=".joblib", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            joblib.dump(pipeline, temporary, compress=3)
            restored = joblib.load(temporary)
            restored_scores = restored.predict_proba(val_texts)[:, 1]
            delta = float(np.max(np.abs(restored_scores - scores)))
            if delta > 1e-12:
                raise ValueError("Saved model predictions differ from the trained model")
            temporary.replace(model_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    predictions_hash = write_jsonl(output_dir / "validation_predictions.jsonl", [
        {"sample_id": r["sample_id"], "label": r["label"], "probability_generated": float(score)}
        for r, score in zip(validation, scores, strict=True)
    ])
    report = {
        "schema_version": 1, "experiment": "E1" if condition == "wiki_only" else "E3", "condition": condition,
        "model": "tfidf_logistic_regression", "smoke_pairs": smoke_pairs, "evaluation_partition": "validation",
        "config": config, "lineage": lineage,
        "training_records": len(train), "training_labels": dict(sorted(Counter(str(v) for v in train_labels).items())),
        "validation_metrics": metrics, "validation_breakdown": validation_breakdown(validation, scores, threshold, bins),
        "feature_counts": features, "solver_iterations": int(pipeline.named_steps["classifier"].n_iter_[0]),
        "model_sha256": file_sha256(model_path), "model_size_bytes": model_path.stat().st_size,
        "validation_predictions_sha256": predictions_hash, "reload_max_probability_delta": delta,
        "timing": {"fit_seconds": fit_seconds, "validation_batch_seconds": predict_seconds},
        "process_memory": peak_process_memory(), "device": "cpu", "gpu_peak_memory_mib": None,
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        **{p: version(p) for p in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")}},
        "note": "Uncalibrated validation metrics at a fixed 0.5 threshold. No threshold selection, final test or GPU benchmark was run.",
    }
    (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--window-dir", type=Path, default=Path("data/windows"))
    parser.add_argument("--cohort-dir", type=Path, default=Path("data/cohorts/windowed"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--smoke-pairs", type=int)
    args = parser.parse_args()
    target = args.output_dir / ("smoke" if args.smoke_pairs is not None else "full") / args.condition
    report = run_training(args.config, args.window_dir, args.cohort_dir, target, args.condition, args.smoke_pairs)
    # The complete aggregate report is saved locally; terminal output is intentionally compact.
    metrics = {k: v for k, v in report["validation_metrics"].items() if k != "reliability_bins"}
    print(json.dumps({"experiment": report["experiment"], "training_records": report["training_records"],
                      "validation_metrics": metrics, "feature_counts": report["feature_counts"],
                      "timing": report["timing"], "process_memory": report["process_memory"],
                      "reload_max_probability_delta": report["reload_max_probability_delta"],
                      "report": str(target / "validation_report.json")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
