from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def top_k_predictions(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    n = scores.shape[0]
    k = max(0, min(int(k), n))
    predictions = np.zeros(n, dtype=int)
    if k == 0:
        return predictions
    top_idx = np.argpartition(scores, -k)[-k:]
    predictions[top_idx] = 1
    return predictions


def top_fraction_predictions(scores: np.ndarray, fraction: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    n = scores.shape[0]
    k = max(1, int(round(n * fraction)))
    return top_k_predictions(scores, k)


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true, dtype=int)
    predictions = top_k_predictions(scores, k)
    positives = int(y_true.sum())
    if positives == 0:
        return 0.0
    true_positives = int(((predictions == 1) & (y_true == 1)).sum())
    return true_positives / positives


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true, dtype=int)
    predictions = top_k_predictions(scores, k)
    predicted_positives = int(predictions.sum())
    if predicted_positives == 0:
        return 0.0
    true_positives = int(((predictions == 1) & (y_true == 1)).sum())
    return true_positives / predicted_positives


def grouped_reconstruction_scores(
    squared_errors: np.ndarray,
    attribute_dims: Iterable[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    errors = np.asarray(squared_errors, dtype=float)
    if not attribute_dims:
        node_scores = errors.mean(axis=1)
        return node_scores, errors

    dims = tuple(int(value) for value in attribute_dims)
    if sum(dims) != errors.shape[1]:
        raise ValueError(
            f"Grouped score dimensions sum to {sum(dims)}, expected {errors.shape[1]}."
        )

    grouped_scores = []
    start = 0
    for width in dims:
        stop = start + width
        grouped_scores.append(errors[:, start:stop].mean(axis=1))
        start = stop
    grouped_matrix = np.stack(grouped_scores, axis=1)
    node_scores = grouped_matrix.mean(axis=1)
    return node_scores, grouped_matrix


def evaluate_binary_detection(
    *,
    binary_labels: np.ndarray,
    original_labels: np.ndarray,
    scores: np.ndarray,
    contamination: float,
    top_k: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    y_true = np.asarray(binary_labels, dtype=int)
    original = np.asarray(original_labels, dtype=int)
    scores = np.asarray(scores, dtype=float)

    threshold_predictions = top_fraction_predictions(scores, contamination)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "f1_at_contamination": float(f1_score(y_true, threshold_predictions, zero_division=0)),
        "precision_at_k": float(precision_at_k(y_true, scores, top_k)),
        "recall_at_k": float(recall_at_k(y_true, scores, top_k)),
        "predicted_positive_rate": float(threshold_predictions.mean()),
        "anomaly_rate": float(y_true.mean()),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
    }

    hit_rates = {}
    topk_coverage = {}
    topk_predictions = top_k_predictions(scores, top_k)
    correctness = ((threshold_predictions == 1) & (y_true == 1)) | ((threshold_predictions == 0) & (y_true == 0))
    for cls in sorted(np.unique(original)):
        cls_mask = original == cls
        cls_name = f"type_{int(cls)}"
        hit_rates[cls_name] = float(correctness[cls_mask].mean())
        topk_coverage[cls_name] = float(topk_predictions[cls_mask].mean())

    return metrics, hit_rates, topk_coverage
