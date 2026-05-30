import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score


class BiasMitigation:
    """Techniques to reduce bias in credit risk models while maintaining performance."""

    @staticmethod
    def reweighting(X, y, sensitive_attribute) -> np.ndarray:
        """Give more importance to underrepresented (group, outcome) combinations."""
        df = pd.DataFrame({"y": y, "group": sensitive_attribute})
        group_outcome_counts = df.groupby(["group", "y"]).size()
        total_by_outcome = df.groupby("y").size()
        n_groups = df["group"].nunique()

        weights = []
        for _, row in df.iterrows():
            expected = total_by_outcome[row["y"]] / n_groups
            actual = group_outcome_counts[(row["group"], row["y"])]
            weights.append(expected / max(actual, 1))

        w = np.array(weights)
        return w * len(w) / w.sum()

    @staticmethod
    def _get_tpr_fpr(data: pd.DataFrame, threshold: float):
        preds = (data["y_pred_proba"] >= threshold).astype(int)
        positives = (data["y_true"] == 1).sum()
        negatives = (data["y_true"] == 0).sum()
        tpr = ((data["y_true"] == 1) & (preds == 1)).sum() / max(positives, 1)
        fpr = ((data["y_true"] == 0) & (preds == 1)).sum() / max(negatives, 1)
        return float(tpr), float(fpr)

    @staticmethod
    def equalized_odds_postprocessing(
        y_true, y_pred_proba, sensitive_attribute, protected_group, reference_group
    ):
        df = pd.DataFrame({
            "y_true": y_true,
            "y_pred_proba": y_pred_proba,
            "group": sensitive_attribute,
        })
        ref_data = df[df["group"] == reference_group]
        prot_data = df[df["group"] == protected_group]

        result_ref = minimize_scalar(
            lambda t: -BiasMitigation._get_tpr_fpr(ref_data, t)[0]
            + BiasMitigation._get_tpr_fpr(ref_data, t)[1],
            bounds=(0.1, 0.9), method="bounded",
        )
        ref_threshold = float(result_ref.x)
        ref_tpr, ref_fpr = BiasMitigation._get_tpr_fpr(ref_data, ref_threshold)

        result_prot = minimize_scalar(
            lambda t: (BiasMitigation._get_tpr_fpr(prot_data, t)[0] - ref_tpr) ** 2
            + (BiasMitigation._get_tpr_fpr(prot_data, t)[1] - ref_fpr) ** 2,
            bounds=(0.1, 0.9), method="bounded",
        )
        prot_threshold = float(result_prot.x)

        thresholds = {reference_group: ref_threshold, protected_group: prot_threshold}
        adjusted = np.zeros(len(df))
        for group, thresh in thresholds.items():
            mask = df["group"] == group
            adjusted[mask.values] = (df.loc[mask, "y_pred_proba"] >= thresh).astype(int)

        return thresholds, adjusted

    @staticmethod
    def demographic_parity_postprocessing(
        y_pred_proba, sensitive_attribute, target_approval_rate=None
    ):
        df = pd.DataFrame({"y_pred_proba": y_pred_proba, "group": sensitive_attribute})

        if target_approval_rate is None:
            default_rates = df.groupby("group").apply(
                lambda x: (x["y_pred_proba"] >= 0.5).mean()
            )
            target_approval_rate = float(default_rates.median())

        thresholds = {}
        adjusted = np.zeros(len(df))

        for group in df["group"].unique():
            probs = df[df["group"] == group]["y_pred_proba"].values
            sorted_probs = np.sort(probs)[::-1]
            idx = min(int(len(sorted_probs) * target_approval_rate), len(sorted_probs) - 1)
            thresh = sorted_probs[idx]
            thresholds[group] = thresh
            mask = df["group"] == group
            adjusted[mask.values] = (df.loc[mask, "y_pred_proba"] >= thresh).astype(int)

        return thresholds, adjusted

    @staticmethod
    def fairness_performance_tradeoff_analysis(
        y_true, y_pred_proba, sensitive_attribute, protected_group, reference_group
    ) -> pd.DataFrame:
        results = []

        def _group_rates(preds, attr):
            d = pd.DataFrame({"pred": preds, "group": attr})
            rates = d.groupby("group")["pred"].mean()
            return (
                float(rates.get(protected_group, 0)),
                float(rates.get(reference_group, 0)),
            )

        # Baseline
        baseline = (y_pred_proba >= 0.5).astype(int)
        pr, rr = _group_rates(baseline, sensitive_attribute)
        results.append({
            "scenario": "Baseline (0.5 threshold)",
            "total_approvals": int(baseline.sum()),
            "approval_rate": round(float(baseline.mean()), 4),
            "auc_roc": round(roc_auc_score(y_true, y_pred_proba), 4),
            "f1": round(f1_score(y_true, baseline), 4),
            "approval_rate_protected": round(pr, 4),
            "approval_rate_reference": round(rr, 4),
            "demographic_parity_diff": round(abs(pr - rr), 4),
        })

        # Demographic parity
        _, dp_preds = BiasMitigation.demographic_parity_postprocessing(
            y_pred_proba, sensitive_attribute
        )
        pr, rr = _group_rates(dp_preds, sensitive_attribute)
        results.append({
            "scenario": "Demographic Parity",
            "total_approvals": int(dp_preds.sum()),
            "approval_rate": round(float(dp_preds.mean()), 4),
            "auc_roc": round(roc_auc_score(y_true, y_pred_proba), 4),
            "f1": round(f1_score(y_true, dp_preds), 4),
            "approval_rate_protected": round(pr, 4),
            "approval_rate_reference": round(rr, 4),
            "demographic_parity_diff": round(abs(pr - rr), 4),
        })

        # Equalized odds
        _, eo_preds = BiasMitigation.equalized_odds_postprocessing(
            y_true, y_pred_proba, sensitive_attribute, protected_group, reference_group
        )
        pr, rr = _group_rates(eo_preds, sensitive_attribute)
        results.append({
            "scenario": "Equalized Odds",
            "total_approvals": int(eo_preds.sum()),
            "approval_rate": round(float(eo_preds.mean()), 4),
            "auc_roc": round(roc_auc_score(y_true, y_pred_proba), 4),
            "f1": round(f1_score(y_true, eo_preds), 4),
            "approval_rate_protected": round(pr, 4),
            "approval_rate_reference": round(rr, 4),
            "demographic_parity_diff": round(abs(pr - rr), 4),
        })

        df = pd.DataFrame(results)
        df["estimated_profit"] = (
            df["total_approvals"] * 500
            - df["total_approvals"] * (1 - df["f1"]) * 2000
        ).round(0)
        return df
