import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.scorecard import CreditScorecard
from fairness.metrics import FairnessMetrics
from fairness.bias_mitigation import BiasMitigation


def calculate_performance_metrics(y_true, y_pred, y_pred_proba) -> dict:
    auc = roc_auc_score(y_true, y_pred_proba)
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    ks = float(np.max(tpr - fpr))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "auc_roc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks_statistic": round(ks, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def train_credit_scorecard(
    X_train, X_test, y_train, y_test,
    metadata_train: dict, metadata_test: dict,
    save_model: bool = True,
    model_output_path: str = "models/production/",
):
    print("=" * 60)
    print("TRAINING CREDIT RISK SCORECARD")
    print("=" * 60)

    scorecard = CreditScorecard(base_score=600, base_odds=50, pdo=20, max_bins=5, min_bin_size=0.05)
    scorecard.fit(X_train, y_train)

    train_scores = scorecard.predict_score(X_train)
    test_scores = scorecard.predict_score(X_test)
    train_proba = scorecard.predict_proba(X_train)
    test_proba = scorecard.predict_proba(X_test)

    threshold = 620
    train_pred = (train_scores >= threshold).astype(int)
    test_pred = (test_scores >= threshold).astype(int)

    print("\nMODEL PERFORMANCE")
    train_metrics = calculate_performance_metrics(y_train, train_pred, train_proba)
    test_metrics = calculate_performance_metrics(y_test, test_pred, test_proba)

    for label, m in [("TRAINING", train_metrics), ("TEST", test_metrics)]:
        print(f"\n{label} SET:")
        print(f"  AUC-ROC:      {m['auc_roc']:.4f}")
        print(f"  Gini:         {m['gini']:.4f}")
        print(f"  KS Statistic: {m['ks_statistic']:.4f}")
        print(f"  Precision:    {m['precision']:.4f}")
        print(f"  Recall:       {m['recall']:.4f}")
        print(f"  F1-Score:     {m['f1_score']:.4f}")

    scorecard_table = scorecard.get_scorecard_table()
    print("\nSCORECARD POINTS TABLE")
    print(scorecard_table.to_string(index=False))

    print("\nFAIRNESS AUDIT")
    sensitive_attributes = {
        attr: metadata_test[attr]
        for attr in ("gender", "ethnicity", "age_group")
        if attr in metadata_test and metadata_test[attr] is not None
    }
    fairness_results = FairnessMetrics.comprehensive_audit(
        y_test, test_pred, test_proba, sensitive_attributes
    )

    for attribute, results in fairness_results.items():
        print(f"\n{attribute.upper()}:")
        dp = results["demographic_parity"]
        print("  Demographic Parity:")
        for group, rate in dp["approval_rates"].items():
            print(f"    {group}: {rate:.2%}")
        print(f"    Max difference: {dp['max_difference']:.2%}")

        eo = results["equalized_odds"]
        print("  Equalized Odds:")
        for group, m in eo["group_metrics"].items():
            print(f"    {group}: TPR={m['tpr']:.4f}, FPR={m['fpr']:.4f}")
        print(f"    TPR diff: {eo['tpr_difference']:.4f} | FPR diff: {eo['fpr_difference']:.4f}")

        if "disparate_impact" in results:
            di = results["disparate_impact"]
            status = "PASS" if di["passes_80_percent_rule"] else "FAIL"
            print(f"  Disparate Impact: ratio={di['ratio']:.3f} [{status}]")

    print("\nBIAS MITIGATION ANALYSIS")
    if "gender" in metadata_test and metadata_test["gender"] is not None:
        tradeoff = BiasMitigation.fairness_performance_tradeoff_analysis(
            y_test, test_proba, metadata_test["gender"],
            protected_group="Female", reference_group="Male",
        )
        print(tradeoff.to_string(index=False))
    else:
        tradeoff = None

    if save_model:
        os.makedirs(model_output_path, exist_ok=True)
        joblib.dump(scorecard, os.path.join(model_output_path, "scorecard_v1.joblib"))
        scorecard_table.to_csv(os.path.join(model_output_path, "scorecard_points_table.csv"), index=False)
        pd.DataFrame([
            {"dataset": "train", **train_metrics},
            {"dataset": "test", **test_metrics},
        ]).to_csv(os.path.join(model_output_path, "performance_metrics.csv"), index=False)
        print(f"\nModel artefacts saved to {model_output_path}")

    return scorecard, fairness_results, tradeoff


if __name__ == "__main__":
    X = pd.read_csv("../../data/processed/X_train.csv")
    y = pd.read_csv("../../data/processed/y_train.csv")["default_flag"]
    # BUG FIX: use .values[] for numpy-safe integer indexing across the DataFrame
    metadata_df = pd.read_csv("../../data/processed/metadata.csv")

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(X)), test_size=0.3, random_state=42, stratify=y
    )

    metadata_train = {k: v.values[idx_train] for k, v in metadata_df.items()}
    metadata_test = {k: v.values[idx_test] for k, v in metadata_df.items()}

    train_credit_scorecard(
        X_train, X_test, y_train, y_test,
        metadata_train, metadata_test,
        save_model=True,
        model_output_path="../../models/production/",
    )
