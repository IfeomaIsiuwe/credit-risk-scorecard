import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_pipeline.data_validator import DataValidator
from data_pipeline.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "loan_amnt": [10000, 5000, 20000],
        "annual_inc": [50000, 35000, 80000],
        "dti": [15.0, 25.0, 10.0],
        "revol_util": [30.0, 60.0, 15.0],
        "delinq_2yrs": [0, 1, 0],
        "inq_last_6mths": [1, 2, 0],
        "open_acc": [5, 8, 12],
        "pub_rec": [0, 0, 0],
        "total_acc": [10, 15, 20],
        "int_rate": [10.5, 15.2, 8.0],
        "default_flag": [0, 1, 0],
    })


class TestDataValidator:
    def test_valid_dataframe_passes(self, sample_df):
        is_valid, issues = DataValidator.validate(sample_df)
        assert is_valid, f"Expected valid, got issues: {issues}"

    def test_empty_dataframe_fails(self):
        is_valid, issues = DataValidator.validate(pd.DataFrame())
        assert not is_valid
        assert any("empty" in i.lower() for i in issues)

    def test_missing_required_column_fails(self, sample_df):
        df = sample_df.drop(columns=["loan_amnt"])
        is_valid, issues = DataValidator.validate(df)
        assert not is_valid
        assert any("loan_amnt" in i for i in issues)

    def test_out_of_range_dti_flagged(self, sample_df):
        df = sample_df.copy()
        df["dti"] = 150.0  # Way above 100
        is_valid, issues = DataValidator.validate(df)
        assert not is_valid
        assert any("dti" in i for i in issues)

    def test_high_missing_rate_flagged(self, sample_df):
        df = sample_df.copy()
        df["loan_amnt"] = np.nan
        _, issues = DataValidator.validate(df)
        assert any("loan_amnt" in i for i in issues)

    def test_report_returns_dataframe(self, sample_df):
        report = DataValidator.report(sample_df)
        assert isinstance(report, pd.DataFrame)
        assert "column" in report.columns
        assert len(report) == len(sample_df.columns)


class TestFeatureEngineer:
    def test_credit_history_years_created(self):
        df = pd.DataFrame({
            "earliest_cr_line": ["Jan-2005", "Mar-2010", "Jun-2000"],
        })
        fe = FeatureEngineer(reference_date="2015-01-01")
        result = fe.transform(df)
        assert "credit_history_years" in result.columns
        assert (result["credit_history_years"] >= 0).all()
        assert (result["credit_history_years"] <= 50).all()

    def test_loan_to_income_created(self):
        df = pd.DataFrame({"loan_amnt": [10000.0], "annual_inc": [50000.0]})
        result = FeatureEngineer().transform(df)
        assert "loan_to_income" in result.columns
        assert abs(result["loan_to_income"].iloc[0] - 10000 / 50001) < 1e-6

    def test_high_utilization_flag(self):
        df = pd.DataFrame({"revol_util": [80.0, 50.0, 90.0]})
        result = FeatureEngineer().transform(df)
        assert "high_utilization" in result.columns
        assert result["high_utilization"].tolist() == [1, 0, 1]

    def test_emp_length_mapping(self):
        df = pd.DataFrame({"emp_length": ["5 years", "10+ years", "Unknown", "< 1 year"]})
        result = FeatureEngineer().transform(df)
        assert "emp_length_numeric" in result.columns
        assert result["emp_length_numeric"].iloc[0] == 5.0
        assert result["emp_length_numeric"].iloc[1] == 10.0
        assert result["emp_length_numeric"].iloc[2] == 5.0  # Unknown -> default 5

    def test_int_rate_string_cleaned(self):
        df = pd.DataFrame({"int_rate": ["12.5%", "8.0%", "15.3%"]})
        result = FeatureEngineer().transform(df)
        assert result["int_rate"].dtype == float

    def test_transform_does_not_modify_original(self):
        df = pd.DataFrame({"loan_amnt": [5000.0], "annual_inc": [40000.0]})
        original_cols = df.columns.tolist()
        FeatureEngineer().transform(df)
        assert df.columns.tolist() == original_cols
