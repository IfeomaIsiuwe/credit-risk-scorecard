"""
Complete pipeline: Data loading -> Preprocessing -> Training -> Fairness Audit
Run from project root: python scripts/run_full_pipeline.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_pipeline.data_loader import preprocess_lending_club_data
from models.train_scorecard import train_credit_scorecard
from fairness.audit_report import FairnessAuditReport


def main():
    print("=" * 70)
    print("CREDIT RISK SCORECARD WITH FAIRNESS AUDITING")
    print("End-to-End Pipeline")
    print("=" * 70)

    data_path = "data/raw/lending_club_loan_data.csv"
    if not os.path.exists(data_path):
        print(f"\nERROR: Data file not found at {data_path}")
        print("Download from Kaggle and place the CSV at that path.")
        sys.exit(1)

    print("\nSTEP 1: DATA PREPROCESSING")
    print("-" * 70)
    X, y, metadata = preprocess_lending_club_data(
        filepath=data_path,
        introduce_bias=True,
        save_processed=True,
        output_dir="data/processed/",
    )

    print("\nSTEP 2: TRAIN/TEST SPLIT")
    print("-" * 70)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(X)), test_size=0.3, random_state=42, stratify=y
    )
    # BUG FIX: use .values[] for safe integer-array indexing on numpy arrays
    metadata_train = {
        k: v[idx_train] for k, v in metadata.items() if v is not None
    }
    metadata_test = {
        k: v[idx_test] for k, v in metadata.items() if v is not None
    }
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    print("\nSTEP 3: SCORECARD TRAINING & FAIRNESS AUDIT")
    print("-" * 70)
    scorecard, fairness_results, tradeoff = train_credit_scorecard(
        X_train, X_test, y_train, y_test,
        metadata_train, metadata_test,
        save_model=True,
        model_output_path="models/production/",
    )

    print("\nSTEP 4: SAVING FAIRNESS AUDIT REPORT")
    print("-" * 70)
    report = FairnessAuditReport(fairness_results, model_version="v1.0")
    print(report.to_text())
    report.save(output_dir="models/production/")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print("\nOutputs:")
    print("  data/processed/  -> X_train.csv, y_train.csv, metadata.csv")
    print("  models/production/ -> scorecard_v1.joblib, scorecard_points_table.csv")
    print("                        performance_metrics.csv, fairness_audit_*.csv")
    print("\nNext steps:")
    print("  uvicorn src.api.app:app --reload --port 8000")
    print("  psql credit_scorecard -f sql/schema/01_create_database.sql")
    print("  python scripts/load_to_postgres.py")


if __name__ == "__main__":
    main()
