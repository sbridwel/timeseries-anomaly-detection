"""Evaluation metrics for anomaly detectors."""

import numpy as np
from typing import Dict, List


def evaluate_detector(
    predicted_anomalies: List[int],
    true_anomalies: List[int],
    total_points: int,
    tolerance_window: int = 1,
) -> Dict[str, float]:
    """Evaluate anomaly detection performance with tolerance window.

    Args:
        predicted_anomalies: indices flagged as anomalies
        true_anomalies: indices of actual anomalies
        total_points: total number of data points
        tolerance_window: allow predictions within N points of true anomaly

    Returns:
        dict with precision, recall, f1, false_positive_rate
    """
    pred_set = set(predicted_anomalies)
    true_set = set(true_anomalies)

    # Expand true anomalies by tolerance window
    expanded_true = set()
    for t in true_set:
        for offset in range(-tolerance_window, tolerance_window + 1):
            expanded_true.add(t + offset)

    tp = len(pred_set & expanded_true)
    fp = len(pred_set - expanded_true)
    fn = len(true_set - {t for t in true_set if any(abs(t - p) <= tolerance_window for p in pred_set)})
    tn = total_points - tp - fp - fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def threshold_sweep(
    scores: np.ndarray,
    true_anomalies: List[int],
    sigma_range: np.ndarray = None,
) -> List[Dict]:
    """Sweep thresholds and compute metrics at each level."""
    if sigma_range is None:
        sigma_range = np.arange(1.5, 4.1, 0.25)

    results = []
    for sigma in sigma_range:
        predicted = [i for i, s in enumerate(scores) if s > sigma]
        metrics = evaluate_detector(predicted, true_anomalies, len(scores))
        metrics["threshold_sigma"] = float(sigma)
        metrics["n_predicted"] = len(predicted)
        results.append(metrics)
    return results
