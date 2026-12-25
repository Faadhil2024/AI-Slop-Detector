"""Shared binary classification and probability diagnostics."""

import numpy as np
from sklearn.metrics import roc_auc_score


def binary_metrics(labels, probabilities, threshold: float = 0.5, bins: int = 10) -> dict:
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or set(y.tolist()) != {0, 1} or
            not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Metrics require finite probabilities and both binary labels")
    if not 0 <= threshold <= 1 or type(bins) is not int or bins < 1:
        raise ValueError("Invalid decision threshold or bin count")
    predicted = p >= threshold
    tp, fp = int(np.sum(predicted & (y == 1))), int(np.sum(predicted & (y == 0)))
    fn, tn = int(np.sum(~predicted & (y == 1))), int(np.sum(~predicted & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    bin_ids = np.minimum((p * bins).astype(int), bins - 1)
    reliability, ece = [], 0.0
    for i in range(bins):
        mask = bin_ids == i
        n = int(mask.sum())
        mean_probability = float(p[mask].mean()) if n else None
        positive_fraction = float(y[mask].mean()) if n else None
        if n:
            ece += n / len(y) * abs(mean_probability - positive_fraction)
        reliability.append({"lower": i / bins, "upper": (i + 1) / bins, "count": n,
                            "mean_probability": mean_probability, "positive_fraction": positive_fraction})
    return {"records": len(y), "threshold": threshold,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "auroc": float(roc_auc_score(y, p)), "false_positive_rate": fp / (fp + tn),
            "brier_score": float(np.mean((p - y) ** 2)), "ece": ece, "reliability_bins": reliability}
