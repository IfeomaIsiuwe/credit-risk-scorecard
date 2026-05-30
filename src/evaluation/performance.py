import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from typing import Dict


def gini_coefficient(y_true, y_pred_proba) -> float:
    return 2 * roc_auc_score(y_true, y_pred_proba) - 1


def ks_statistic(y_true, y_pred_proba) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    return float(np.max(tpr - fpr))


def population_stability_index(
    baseline_scores: np.ndarray,
    current_scores: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    PSI measures distribution shift between training and production score distributions.
    PSI < 0.10 → stable, 0.10-0.25 → slight shift, > 0.25 → major shift.
    """
    bins = np.percentile(baseline_scores, np.linspace(0, 100, n_bins + 1))
    bins[0] = -np.inf
    bins[-1] = np.inf

    baseline_pct = np.histogram(baseline_scores, bins=bins)[0] / len(baseline_scores)
    current_pct = np.histogram(current_scores, bins=bins)[0] / len(current_scores)

    # Add small epsilon to avoid log(0)
    baseline_pct = np.where(baseline_pct == 0, 1e-4, baseline_pct)
    current_pct = np.where(current_pct == 0, 1e-4, current_pct)

    psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    return float(round(psi, 4))


def score_distribution_by_band(scores: np.ndarray) -> pd.DataFrame:
    bands = pd.cut(
        scores,
        bins=[300, 500, 550, 600, 650, 700, 750, 850],
        labels=["<500", "500-549", "550-599", "600-649", "650-699", "700-749", "750+"],
    )
    counts = bands.value_counts().sort_index()
    pcts = counts / counts.sum()
    return pd.DataFrame({"count": counts, "pct": pcts.round(4)})


def comprehensive_performance(
    y_true, y_pred_proba, scores: np.ndarray = None, baseline_scores: np.ndarray = None
) -> Dict:
    auc = roc_auc_score(y_true, y_pred_proba)
    metrics = {
        "auc_roc": round(auc, 4),
        "gini": round(gini_coefficient(y_true, y_pred_proba), 4),
        "ks_statistic": round(ks_statistic(y_true, y_pred_proba), 4),
        "brier_score": round(brier_score_loss(y_true, y_pred_proba), 4),
    }
    if scores is not None and baseline_scores is not None:
        metrics["psi"] = population_stability_index(baseline_scores, scores)
    return metrics
