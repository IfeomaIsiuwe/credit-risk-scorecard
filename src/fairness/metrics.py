import numpy as np
import pandas as pd
from typing import Dict


class FairnessMetrics:
    """
    Calculate fairness metrics for credit risk models per FCA guidance.
    Covers demographic parity, equalized odds, disparate impact, and calibration.
    """

    @staticmethod
    def demographic_parity(y_pred, sensitive_attribute) -> Dict:
        df = pd.DataFrame({"prediction": y_pred, "group": sensitive_attribute})
        approval_rates = df.groupby("group")["prediction"].mean()
        diff = float(approval_rates.max() - approval_rates.min())
        return {
            "approval_rates": approval_rates.to_dict(),
            "max_difference": diff,
            "metric_value": diff,
        }

    @staticmethod
    def equalized_odds(y_true, y_pred, sensitive_attribute) -> Dict:
        df = pd.DataFrame({
            "y_true": y_true,
            "y_pred": y_pred,
            "group": sensitive_attribute,
        })
        results = {}
        for group in df["group"].unique():
            g = df[df["group"] == group]
            positives = (g["y_true"] == 1).sum()
            negatives = (g["y_true"] == 0).sum()
            tpr = ((g["y_true"] == 1) & (g["y_pred"] == 1)).sum() / max(positives, 1)
            fpr = ((g["y_true"] == 0) & (g["y_pred"] == 1)).sum() / max(negatives, 1)
            tnr = ((g["y_true"] == 0) & (g["y_pred"] == 0)).sum() / max(negatives, 1)
            results[group] = {"tpr": float(tpr), "fpr": float(fpr), "tnr": float(tnr)}

        tpr_vals = [v["tpr"] for v in results.values()]
        fpr_vals = [v["fpr"] for v in results.values()]
        tpr_diff = max(tpr_vals) - min(tpr_vals)
        fpr_diff = max(fpr_vals) - min(fpr_vals)

        return {
            "group_metrics": results,
            "tpr_difference": round(tpr_diff, 4),
            "fpr_difference": round(fpr_diff, 4),
            "metric_value": round(max(tpr_diff, fpr_diff), 4),
        }

    @staticmethod
    def disparate_impact(y_pred, sensitive_attribute, protected_group, reference_group) -> Dict:
        df = pd.DataFrame({"prediction": y_pred, "group": sensitive_attribute})
        rates = df.groupby("group")["prediction"].mean()
        protected_rate = float(rates.get(protected_group, 0))
        reference_rate = float(rates.get(reference_group, 1))
        ratio = protected_rate / reference_rate if reference_rate > 0 else 0.0
        return {
            "protected_group": protected_group,
            "reference_group": reference_group,
            "protected_approval_rate": round(protected_rate, 4),
            "reference_approval_rate": round(reference_rate, 4),
            "ratio": round(ratio, 4),
            "passes_80_percent_rule": ratio >= 0.8,
        }

    @staticmethod
    def calibration_by_group(y_true, y_pred_proba, sensitive_attribute, n_bins: int = 10) -> Dict:
        df = pd.DataFrame({
            "y_true": y_true,
            "y_pred_proba": y_pred_proba,
            "group": sensitive_attribute,
        })
        results = {}
        for group in df["group"].unique():
            g = df[df["group"] == group].copy()
            g["prob_bin"] = pd.qcut(g["y_pred_proba"], q=n_bins, duplicates="drop")
            cal = g.groupby("prob_bin").agg(
                mean_pred=("y_pred_proba", "mean"),
                actual_rate=("y_true", "mean"),
            )
            ece = float(np.abs(cal["mean_pred"] - cal["actual_rate"]).mean())
            results[group] = {"expected_calibration_error": ece}
        return results

    @staticmethod
    def comprehensive_audit(
        y_true, y_pred, y_pred_proba, sensitive_attributes_dict: Dict
    ) -> Dict:
        audit = {}
        for attr_name, attr_values in sensitive_attributes_dict.items():
            audit[attr_name] = {
                "demographic_parity": FairnessMetrics.demographic_parity(y_pred, attr_values),
                "equalized_odds": FairnessMetrics.equalized_odds(y_true, y_pred, attr_values),
                "calibration": FairnessMetrics.calibration_by_group(y_true, y_pred_proba, attr_values),
            }
            unique_groups = pd.Series(attr_values).dropna().unique()
            if len(unique_groups) == 2:
                audit[attr_name]["disparate_impact"] = FairnessMetrics.disparate_impact(
                    y_pred, attr_values,
                    protected_group=unique_groups[0],
                    reference_group=unique_groups[1],
                )
        return audit
