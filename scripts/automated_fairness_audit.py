"""
Automated fairness audit for CI/CD pipeline.
Generates synthetic test data if no trained model/processed data exists,
so the fairness code can be validated in CI without the full Lending Club dataset.
Run: python scripts/automated_fairness_audit.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fairness.metrics import FairnessMetrics
from fairness.audit_report import FairnessAuditReport


def generate_synthetic_audit_data(n: int = 5000, seed: int = 42):
    """Generate realistic synthetic scored data for fairness testing."""
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n, p=[0.52, 0.48])
    ethnicity = rng.choice(
        ["White", "Black", "Asian", "Hispanic", "Other"],
        size=n, p=[0.60, 0.13, 0.06, 0.18, 0.03],
    )
    age_group = rng.choice(["18-25", "26-35", "36-50", "50+"], size=n, p=[0.12, 0.35, 0.35, 0.18])

    # Simulate credit scores with slight group-level variation
    base_score = rng.normal(640, 60, size=n)
    base_score[gender == "Female"] += rng.normal(-5, 2, size=(gender == "Female").sum())
    base_score[ethnicity == "Black"] += rng.normal(-8, 3, size=(ethnicity == "Black").sum())
    scores = np.clip(base_score, 300, 850).astype(int)

    y_pred = (scores >= 620).astype(int)
    default_proba = 1 / (1 + np.exp((scores - 600) / 50))
    y_true = rng.binomial(1, default_proba)

    return pd.DataFrame({
        "score": scores,
        "y_pred": y_pred,
        "y_true": y_true,
        "default_proba": default_proba,
        "gender": gender,
        "ethnicity": ethnicity,
        "age_group": age_group,
    })


def run_audit(df: pd.DataFrame, output_dir: str = "models/production") -> dict:
    sensitive_attributes = {
        "gender": df["gender"].values,
        "ethnicity": df["ethnicity"].values,
        "age_group": df["age_group"].values,
    }

    results = FairnessMetrics.comprehensive_audit(
        df["y_true"].values,
        df["y_pred"].values,
        df["default_proba"].values,
        sensitive_attributes,
    )

    report = FairnessAuditReport(results, model_version="ci-test")
    print(report.to_text())

    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "ci_fairness_audit.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nAudit results saved to {results_path}")

    return results


def main():
    print("Running automated fairness audit...")

    # Use production data if available, otherwise synthetic
    pred_path = "models/production/ci_predictions.csv"
    if os.path.exists(pred_path):
        df = pd.read_csv(pred_path)
        print(f"Using production predictions: {len(df):,} records")
    else:
        print("No production data found — generating synthetic test data")
        df = generate_synthetic_audit_data(n=5000)

    run_audit(df)
    print("\nAutomated fairness audit complete")


if __name__ == "__main__":
    main()
