import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .performance import population_stability_index


PSI_THRESHOLDS = {"stable": 0.10, "warning": 0.25}


class ModelMonitor:
    """
    Monitor score distributions and fairness metrics over time to detect model drift.
    In production this would read from the database; here it tracks an in-memory log.
    """

    def __init__(self, baseline_scores: np.ndarray, baseline_default_rate: float):
        self.baseline_scores = baseline_scores
        self.baseline_default_rate = baseline_default_rate
        self._log: List[Dict] = []

    def record_period(
        self,
        period_label: str,
        scores: np.ndarray,
        default_rate: float,
        approval_rate: float,
        fairness_summary: Optional[Dict] = None,
    ):
        psi = population_stability_index(self.baseline_scores, scores)
        psi_status = (
            "stable" if psi < PSI_THRESHOLDS["stable"]
            else "warning" if psi < PSI_THRESHOLDS["warning"]
            else "alert"
        )
        default_drift = default_rate - self.baseline_default_rate

        record = {
            "period": period_label,
            "psi": psi,
            "psi_status": psi_status,
            "approval_rate": round(approval_rate, 4),
            "default_rate": round(default_rate, 4),
            "default_rate_drift": round(default_drift, 4),
        }
        if fairness_summary:
            record.update(fairness_summary)

        self._log.append(record)
        return record

    def drift_report(self) -> pd.DataFrame:
        if not self._log:
            return pd.DataFrame()
        return pd.DataFrame(self._log)

    def alerts(self) -> List[str]:
        alerts = []
        for entry in self._log:
            if entry["psi_status"] == "alert":
                alerts.append(
                    f"[{entry['period']}] PSI={entry['psi']:.3f}: major score distribution shift"
                )
            if abs(entry.get("default_rate_drift", 0)) > 0.05:
                alerts.append(
                    f"[{entry['period']}] Default rate drift: {entry['default_rate_drift']:+.2%}"
                )
        return alerts
