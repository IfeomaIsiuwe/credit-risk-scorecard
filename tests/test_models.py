import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models.scorecard import CreditScorecard


@pytest.fixture
def synthetic_data():
    np.random.seed(42)
    n = 500
    X = pd.DataFrame({
        "loan_amnt": np.random.uniform(1000, 40000, n),
        "annual_inc": np.random.uniform(20000, 150000, n),
        "dti": np.random.uniform(0, 40, n),
        "revol_util": np.random.uniform(0, 100, n),
        "delinq_2yrs": np.random.randint(0, 5, n).astype(float),
        "inq_last_6mths": np.random.randint(0, 6, n).astype(float),
        "open_acc": np.random.randint(1, 20, n).astype(float),
        "pub_rec": np.random.randint(0, 3, n).astype(float),
        "total_acc": np.random.randint(5, 40, n).astype(float),
        "credit_history_years": np.random.uniform(1, 30, n),
        "emp_length_numeric": np.random.uniform(0, 10, n),
        "term_numeric": np.random.choice([36, 60], n).astype(float),
        "int_rate": np.random.uniform(5, 25, n),
        "loan_to_income": np.random.uniform(0.01, 0.5, n),
        "installment_to_income": np.random.uniform(0.01, 0.2, n),
        "has_delinquencies": np.random.randint(0, 2, n).astype(float),
        "has_public_records": np.random.randint(0, 2, n).astype(float),
        "multiple_inquiries": np.random.randint(0, 2, n).astype(float),
        "high_utilization": np.random.randint(0, 2, n).astype(float),
    })
    # Higher DTI and utilisation -> higher default prob
    default_prob = 0.05 + 0.3 * (X["dti"] / 40) + 0.2 * (X["revol_util"] / 100)
    y = pd.Series((np.random.uniform(size=n) < default_prob).astype(int))
    return X, y


class TestCreditScorecard:
    def test_fit_returns_self(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        result = sc.fit(X, y)
        assert result is sc

    def test_predict_score_range(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        scores = sc.predict_score(X)
        assert scores.min() >= 300
        assert scores.max() <= 850

    def test_predict_score_length(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        assert len(sc.predict_score(X)) == len(X)

    def test_predict_proba_range(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        proba = sc.predict_proba(X)
        assert proba.min() >= 0
        assert proba.max() <= 1

    def test_scorecard_table_columns(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        table = sc.get_scorecard_table()
        for col in ("Feature", "Bin", "WoE", "Points"):
            assert col in table.columns

    def test_woe_bins_populated(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        assert len(sc.woe_bins) == len(X.columns)
        for feature in X.columns:
            assert "woe_mapping" in sc.woe_bins[feature]
            assert "iv" in sc.woe_bins[feature]

    def test_base_points_set(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        assert "_base_points" in sc.scorecard_points

    def test_auc_above_chance(self, synthetic_data):
        from sklearn.metrics import roc_auc_score
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        proba = sc.predict_proba(X)
        auc = roc_auc_score(y, proba)
        assert auc > 0.55, f"AUC {auc:.3f} not better than chance"

    def test_feature_names_stored(self, synthetic_data):
        X, y = synthetic_data
        sc = CreditScorecard(max_bins=3)
        sc.fit(X, y)
        assert sc.feature_names == X.columns.tolist()
