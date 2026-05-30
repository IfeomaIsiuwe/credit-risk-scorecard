import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fairness.metrics import FairnessMetrics
from fairness.bias_mitigation import BiasMitigation
from fairness.audit_report import FairnessAuditReport


@pytest.fixture
def binary_group_data():
    np.random.seed(0)
    n = 1000
    group = np.where(np.arange(n) < 500, "GroupA", "GroupB")
    y_pred_proba = np.random.beta(2, 5, n)
    # GroupA gets slight approval boost
    y_pred_proba[group == "GroupA"] *= 1.1
    y_pred_proba = np.clip(y_pred_proba, 0, 1)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    y_true = (np.random.uniform(size=n) < y_pred_proba).astype(int)
    return y_true, y_pred, y_pred_proba, group


class TestDemographicParity:
    def test_returns_approval_rates(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.demographic_parity(y_pred, group)
        assert "approval_rates" in result
        assert set(result["approval_rates"].keys()) == {"GroupA", "GroupB"}

    def test_max_difference_non_negative(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.demographic_parity(y_pred, group)
        assert result["max_difference"] >= 0

    def test_perfect_parity_gives_zero_diff(self):
        group = np.array(["A"] * 100 + ["B"] * 100)
        y_pred = np.ones(200, dtype=int)  # Everyone approved
        result = FairnessMetrics.demographic_parity(y_pred, group)
        assert result["max_difference"] == pytest.approx(0.0, abs=1e-9)


class TestEqualizedOdds:
    def test_returns_group_metrics(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.equalized_odds(y_true, y_pred, group)
        assert "group_metrics" in result
        for g in ("GroupA", "GroupB"):
            assert g in result["group_metrics"]
            assert "tpr" in result["group_metrics"][g]
            assert "fpr" in result["group_metrics"][g]

    def test_differences_non_negative(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.equalized_odds(y_true, y_pred, group)
        assert result["tpr_difference"] >= 0
        assert result["fpr_difference"] >= 0

    def test_tpr_fpr_in_unit_interval(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.equalized_odds(y_true, y_pred, group)
        for g, m in result["group_metrics"].items():
            assert 0 <= m["tpr"] <= 1
            assert 0 <= m["fpr"] <= 1


class TestDisparateImpact:
    def test_80_rule_pass(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.disparate_impact(
            y_pred, group, protected_group="GroupA", reference_group="GroupB"
        )
        assert "ratio" in result
        assert "passes_80_percent_rule" in result
        assert isinstance(result["passes_80_percent_rule"], bool)

    def test_ratio_positive(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.disparate_impact(
            y_pred, group, protected_group="GroupA", reference_group="GroupB"
        )
        assert result["ratio"] >= 0


class TestComprehensiveAudit:
    def test_audit_covers_all_attributes(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        attrs = {"gender": group, "ethnicity": group}
        result = FairnessMetrics.comprehensive_audit(y_true, y_pred, y_pred_proba, attrs)
        assert set(result.keys()) == {"gender", "ethnicity"}

    def test_audit_includes_all_metrics(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        result = FairnessMetrics.comprehensive_audit(
            y_true, y_pred, y_pred_proba, {"gender": group}
        )
        assert "demographic_parity" in result["gender"]
        assert "equalized_odds" in result["gender"]
        assert "calibration" in result["gender"]
        assert "disparate_impact" in result["gender"]


class TestBiasMitigation:
    def test_reweighting_returns_array(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        weights = BiasMitigation.reweighting(None, y_true, group)
        assert len(weights) == len(y_true)
        assert weights.min() > 0

    def test_reweighting_sums_to_n(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        weights = BiasMitigation.reweighting(None, y_true, group)
        assert abs(weights.sum() - len(y_true)) < 1.0

    def test_demographic_parity_postprocessing(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        thresholds, adjusted = BiasMitigation.demographic_parity_postprocessing(
            y_pred_proba, group
        )
        assert set(thresholds.keys()) == {"GroupA", "GroupB"}
        assert len(adjusted) == len(y_pred_proba)
        assert set(np.unique(adjusted)).issubset({0, 1})

    def test_equalized_odds_postprocessing(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        thresholds, adjusted = BiasMitigation.equalized_odds_postprocessing(
            y_true, y_pred_proba, group, "GroupA", "GroupB"
        )
        assert "GroupA" in thresholds and "GroupB" in thresholds
        assert all(0 <= t <= 1 for t in thresholds.values())

    def test_tradeoff_report_has_three_scenarios(self, binary_group_data):
        y_true, y_pred, y_pred_proba, group = binary_group_data
        report = BiasMitigation.fairness_performance_tradeoff_analysis(
            y_true, y_pred_proba, group, "GroupA", "GroupB"
        )
        assert len(report) == 3
        assert "scenario" in report.columns


class TestFairnessAuditReport:
    def test_overall_pass_with_small_diff(self):
        # Construct results that should pass all thresholds
        results = {
            "gender": {
                "demographic_parity": {"approval_rates": {"M": 0.68, "F": 0.67}, "max_difference": 0.01},
                "equalized_odds": {"group_metrics": {}, "tpr_difference": 0.01, "fpr_difference": 0.01, "metric_value": 0.01},
                "disparate_impact": {"ratio": 0.98, "passes_80_percent_rule": True, "protected_group": "F", "reference_group": "M", "protected_approval_rate": 0.67, "reference_approval_rate": 0.68},
                "calibration": {},
            }
        }
        report = FairnessAuditReport(results)
        assert report.overall_pass() is True

    def test_to_text_contains_attribute(self):
        results = {
            "gender": {
                "demographic_parity": {"approval_rates": {"M": 0.70, "F": 0.60}, "max_difference": 0.10},
                "equalized_odds": {"group_metrics": {}, "tpr_difference": 0.05, "fpr_difference": 0.05, "metric_value": 0.05},
                "calibration": {},
            }
        }
        report = FairnessAuditReport(results)
        text = report.to_text()
        assert "GENDER" in text

    def test_to_dataframe_shape(self):
        results = {
            "gender": {
                "demographic_parity": {"approval_rates": {"M": 0.70, "F": 0.68}, "max_difference": 0.02},
                "equalized_odds": {"group_metrics": {}, "tpr_difference": 0.02, "fpr_difference": 0.02, "metric_value": 0.02},
                "calibration": {},
            }
        }
        report = FairnessAuditReport(results)
        df = report.to_dataframe()
        assert len(df) == 1
        assert "attribute" in df.columns
