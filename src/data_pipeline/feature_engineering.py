import pandas as pd
import numpy as np


class FeatureEngineer:
    """
    Standalone feature engineering transformer.
    Mirrors the inline logic in LendingClubDataLoader but as a reusable class
    so it can be applied consistently to train and inference data.
    """

    EMP_LENGTH_MAP = {
        "< 1 year": 0.5, "1 year": 1, "2 years": 2, "3 years": 3,
        "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7,
        "8 years": 8, "9 years": 9, "10+ years": 10, "Unknown": 5,
    }

    def __init__(self, reference_date: str = "2015-01-01"):
        self.reference_date = pd.to_datetime(reference_date)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if "earliest_cr_line" in df.columns:
            dates = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
            df["credit_history_years"] = (
                (self.reference_date - dates).dt.days / 365.25
            ).clip(lower=0, upper=50)

        if "loan_amnt" in df.columns and "annual_inc" in df.columns:
            df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1)

        if "installment" in df.columns and "annual_inc" in df.columns:
            monthly_inc = df["annual_inc"] / 12
            df["installment_to_income"] = df["installment"] / (monthly_inc + 1)

        if "revol_util" in df.columns:
            df["high_utilization"] = (df["revol_util"] > 75).astype(int)

        if "inq_last_6mths" in df.columns:
            df["multiple_inquiries"] = (df["inq_last_6mths"] >= 3).astype(int)

        if "delinq_2yrs" in df.columns:
            df["has_delinquencies"] = (df["delinq_2yrs"] > 0).astype(int)

        if "pub_rec" in df.columns:
            df["has_public_records"] = (df["pub_rec"] > 0).astype(int)

        if "emp_length" in df.columns:
            df["emp_length_numeric"] = (
                df["emp_length"].map(self.EMP_LENGTH_MAP)
                .fillna(df["emp_length"].map(self.EMP_LENGTH_MAP).median())
            )

        if "term" in df.columns:
            df["term_numeric"] = df["term"].str.extract(r"(\d+)").astype(float)

        if "int_rate" in df.columns and df["int_rate"].dtype == object:
            df["int_rate"] = df["int_rate"].str.rstrip("%").astype(float)

        if "revol_util" in df.columns and df["revol_util"].dtype == object:
            df["revol_util"] = df["revol_util"].str.rstrip("%").astype(float)

        return df
