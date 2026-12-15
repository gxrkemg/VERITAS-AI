import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, adaptive: bool = True
) -> float:
    """
    Computes Expected Calibration Error (ECE).
    When adaptive=True, uses equal-mass (quantile) binning, which is more stable
    than fixed-width binning under skewed probability distributions.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(y_prob, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
    else:
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n_total = len(y_true)

    for i in range(n_bins):
        if i == 0:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob > bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        count = np.sum(mask)
        if count > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (count / n_total) * abs(bin_conf - bin_acc)

    return float(ece)


def compute_selective_prediction(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    coverages: tuple[float, ...] = (0.5, 0.7, 0.9),
) -> dict[str, float]:
    """
    Computes selective prediction (abstention) metrics:
    Measures decision accuracy when the system answers only the top-c% most confident claims.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    preds = (y_prob >= 0.5).astype(np.int64)
    confidences = np.maximum(y_prob, 1.0 - y_prob)
    correct = (preds == y_true).astype(np.float64)

    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    n = len(y_true)

    results: dict[str, float] = {}
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        results[f"acc@cov_{int(cov * 100)}"] = float(np.mean(sorted_correct[:k]))

    # AUARC: Area Under the Accuracy-Rejection Curve
    cumulative_acc = np.cumsum(sorted_correct) / np.arange(1, n + 1)
    results["auarc"] = float(np.mean(cumulative_acc))
    return results


def evaluate_reliability_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Produces a complete 3-axis evaluation report for VERITAS-AI."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics = {
        # 1. Discrimination
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        # 2. Calibration
        "ece_adaptive": compute_ece(y_true, y_prob, n_bins=10, adaptive=True),
        "ece_uniform": compute_ece(y_true, y_prob, n_bins=10, adaptive=False),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }
    # 3. Selective Prediction
    metrics.update(compute_selective_prediction(y_true, y_prob))
    return metrics


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    true_probs = rng.uniform(0.1, 0.9, size=400)
    y_true_demo = rng.binomial(1, true_probs)

    well_calibrated = true_probs
    overconfident = np.clip(0.5 + (true_probs - 0.5) * 1.8, 0.01, 0.99)

    print("=== Well-Calibrated Predictions ===")
    for k, v in evaluate_reliability_predictions(y_true_demo, well_calibrated).items():
        print(f"  {k:<15}: {v:.4f}")

    print("\n=== Overconfident Predictions ===")
    for k, v in evaluate_reliability_predictions(y_true_demo, overconfident).items():
        print(f"  {k:<15}: {v:.4f}")
