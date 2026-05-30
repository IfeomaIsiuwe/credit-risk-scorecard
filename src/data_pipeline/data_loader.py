import pandas as pd
import numpy as np
import os
from typing import Tuple, Dict
import warnings
warnings.filterwarnings("ignore")


class LendingClubDataLoader:
    """Load and preprocess Lending Club loan data for credit scorecard development."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.df = None

    def load_raw_data(self):
        print("Loading Lending Club data...")
        self.df = pd.read_csv(self.filepath, low_memory=False)
        print(f"Loaded {len(self.df):,} records with {len(self.df.columns)} columns")
        return self

    def create_target_variable(self):
        print("\nCreating target variable...")
        status_mapping = {
            "Fully Paid": 0,
            "Current": 0,
            "Charged Off": 1,
            "Default": 1,
            "Late (31-120 days)": 1,
            "Late (16-30 days)": 1,
            "In Grace Period": 0,
            "Does not meet the credit policy. Status:Fully Paid": 0,
            "Does not meet the credit policy. Status:Charged Off": 1,
        }
        self.df["default_flag"] = self.df["loan_status"].map(status_mapping)
        self.df = self.df[self.df["default_flag"].notna()].copy()
        rate = self.df["default_flag"].mean()
        print(f"Default rate: {rate:.2%}")
        print(f"Good loans: {(self.df['default_flag'] == 0).sum():,}")
        print(f"Bad loans:  {(self.df['default_flag'] == 1).sum():,}")
        return self

    def select_features(self):
        print("\nSelecting features...")
        desired = [
            "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
            "purpose", "emp_length", "annual_inc", "verification_status", "dti",
            "delinq_2yrs", "earliest_cr_line", "inq_last_6mths", "open_acc",
            "pub_rec", "revol_bal", "revol_util", "total_acc", "addr_state",
            "zip_code", "home_ownership", "application_type",
        ]
        available = [c for c in desired if c in self.df.columns]
        self.df = self.df[available + ["default_flag", "loan_status"]].copy()
        print(f"Selected {len(available)} features")
        return self

    def handle_missing_values(self):
        print("\nHandling missing values...")

        if "emp_length" in self.df.columns:
            self.df["emp_length"] = self.df["emp_length"].fillna("Unknown")

        for col in ("revol_util", "annual_inc", "dti"):
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna(self.df[col].median())

        for col in ("delinq_2yrs", "inq_last_6mths", "pub_rec"):
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna(0)

        critical = [c for c in ("loan_amnt", "int_rate", "annual_inc", "dti")
                    if c in self.df.columns]
        self.df = self.df.dropna(subset=critical)

        print(f"Records after imputation: {len(self.df):,}")
        return self

    def engineer_features(self):
        print("\nEngineering features...")

        if "earliest_cr_line" in self.df.columns:
            dates = pd.to_datetime(
                self.df["earliest_cr_line"], format="%b-%Y", errors="coerce"
            )
            ref = pd.to_datetime("2015-01-01")
            self.df["credit_history_years"] = (
                (ref - dates).dt.days / 365.25
            ).clip(lower=0, upper=50)

        if "loan_amnt" in self.df.columns and "annual_inc" in self.df.columns:
            self.df["loan_to_income"] = self.df["loan_amnt"] / (self.df["annual_inc"] + 1)

        if "installment" in self.df.columns and "annual_inc" in self.df.columns:
            monthly_inc = self.df["annual_inc"] / 12
            self.df["installment_to_income"] = self.df["installment"] / (monthly_inc + 1)

        if "revol_util" in self.df.columns:
            if self.df["revol_util"].dtype == object:
                self.df["revol_util"] = (
                    self.df["revol_util"].str.rstrip("%").astype(float)
                )
            self.df["high_utilization"] = (self.df["revol_util"] > 75).astype(int)

        if "inq_last_6mths" in self.df.columns:
            self.df["multiple_inquiries"] = (self.df["inq_last_6mths"] >= 3).astype(int)

        if "delinq_2yrs" in self.df.columns:
            self.df["has_delinquencies"] = (self.df["delinq_2yrs"] > 0).astype(int)

        if "pub_rec" in self.df.columns:
            self.df["has_public_records"] = (self.df["pub_rec"] > 0).astype(int)

        if "emp_length" in self.df.columns:
            # BUG FIX: use a numeric default (5), not the string mode of emp_length
            emp_map = {
                "< 1 year": 0.5, "1 year": 1, "2 years": 2, "3 years": 3,
                "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7,
                "8 years": 8, "9 years": 9, "10+ years": 10, "Unknown": 5,
            }
            self.df["emp_length_numeric"] = (
                self.df["emp_length"].map(emp_map)
                .fillna(self.df["emp_length"].map(emp_map).median())
            )

        if "term" in self.df.columns:
            self.df["term_numeric"] = (
                self.df["term"].str.extract(r"(\d+)").astype(float)
            )

        if "int_rate" in self.df.columns and self.df["int_rate"].dtype == object:
            self.df["int_rate"] = self.df["int_rate"].str.rstrip("%").astype(float)

        return self

    def generate_protected_attributes(self, introduce_bias: bool = True):
        print("\nGenerating synthetic protected attributes...")
        np.random.seed(42)

        self.df["gender"] = np.random.choice(
            ["Male", "Female"], size=len(self.df), p=[0.52, 0.48]
        )
        self.df["ethnicity"] = np.random.choice(
            ["White", "Black", "Asian", "Hispanic", "Other"],
            size=len(self.df),
            p=[0.60, 0.13, 0.06, 0.18, 0.03],
        )

        if "credit_history_years" in self.df.columns:
            self.df["estimated_age"] = (
                self.df["credit_history_years"].fillna(10) + np.random.randint(18, 26, size=len(self.df))
            ).astype(int)
        else:
            self.df["estimated_age"] = np.random.randint(22, 70, size=len(self.df))

        self.df["age_group"] = pd.cut(
            self.df["estimated_age"],
            bins=[0, 25, 35, 50, 100],
            labels=["18-25", "26-35", "36-50", "50+"],
        ).astype(str)

        if introduce_bias:
            print("\nWARNING: Injecting controlled bias for demonstration purposes...")
            female_mask = self.df["gender"] == "Female"
            self.df.loc[female_mask, "int_rate"] *= 1.03

            minority_mask = self.df["ethnicity"].isin(["Black", "Hispanic"])
            self.df.loc[minority_mask, "dti"] *= 1.05

            young_mask = self.df["age_group"] == "18-25"
            self.df.loc[young_mask, "delinq_2yrs"] += np.random.binomial(
                1, 0.15, size=young_mask.sum()
            )

        print(f"Gender:\n{self.df['gender'].value_counts()}\n")
        print(f"Ethnicity:\n{self.df['ethnicity'].value_counts()}\n")
        print(f"Age Group:\n{self.df['age_group'].value_counts()}\n")
        return self

    def filter_extreme_outliers(self):
        print("\nFiltering extreme outliers...")
        initial = len(self.df)

        if "annual_inc" in self.df.columns:
            lo = self.df["annual_inc"].quantile(0.01)
            hi = self.df["annual_inc"].quantile(0.99)
            self.df = self.df[self.df["annual_inc"].between(lo, hi)]

        if "dti" in self.df.columns:
            self.df = self.df[self.df["dti"] <= 45]

        if "revol_util" in self.df.columns:
            self.df = self.df[self.df["revol_util"].between(0, 100)]

        removed = initial - len(self.df)
        print(f"Removed {removed:,} outliers ({removed / initial * 100:.1f}%)")
        print(f"Final dataset: {len(self.df):,} records")
        return self

    def prepare_modeling_dataset(self) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        print("\nPreparing modeling dataset...")
        scorecard_features = [
            "loan_amnt", "annual_inc", "dti", "revol_util", "delinq_2yrs",
            "inq_last_6mths", "open_acc", "pub_rec", "total_acc",
            "credit_history_years", "emp_length_numeric", "term_numeric", "int_rate",
            "loan_to_income", "installment_to_income", "has_delinquencies",
            "has_public_records", "multiple_inquiries", "high_utilization",
        ]
        available = [f for f in scorecard_features if f in self.df.columns]
        X = self.df[available].copy()
        y = self.df["default_flag"].copy()
        metadata = {
            "gender": self.df["gender"].values,
            "ethnicity": self.df["ethnicity"].values,
            "age_group": self.df["age_group"].values,
            "estimated_age": self.df["estimated_age"].values,
            "loan_status": self.df["loan_status"].values,
            "purpose": self.df["purpose"].values if "purpose" in self.df.columns else None,
        }
        print(f"Features: {len(available)} | Records: {len(X):,} | Default rate: {y.mean():.2%}")
        return X, y, metadata

    def get_data_quality_report(self) -> pd.DataFrame:
        rows = []
        for col in self.df.columns:
            rows.append({
                "Feature": col,
                "Type": str(self.df[col].dtype),
                "Missing": self.df[col].isnull().sum(),
                "Missing %": round(self.df[col].isnull().mean() * 100, 2),
                "Unique Values": self.df[col].nunique(),
            })
        return pd.DataFrame(rows).sort_values("Missing %", ascending=False)


def preprocess_lending_club_data(
    filepath: str,
    introduce_bias: bool = True,
    save_processed: bool = True,
    output_dir: str = "data/processed/",
) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """Complete preprocessing pipeline for Lending Club data."""
    loader = LendingClubDataLoader(filepath)
    (loader
     .load_raw_data()
     .create_target_variable()
     .select_features()
     .handle_missing_values()
     .engineer_features()
     .generate_protected_attributes(introduce_bias=introduce_bias)
     .filter_extreme_outliers())

    X, y, metadata = loader.prepare_modeling_dataset()

    if save_processed:
        os.makedirs(output_dir, exist_ok=True)
        X.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
        y.to_csv(os.path.join(output_dir, "y_train.csv"), index=False, header=["default_flag"])
        pd.DataFrame({k: v for k, v in metadata.items() if v is not None}).to_csv(
            os.path.join(output_dir, "metadata.csv"), index=False
        )
        loader.get_data_quality_report().to_csv(
            os.path.join(output_dir, "data_quality_report.csv"), index=False
        )
        print(f"\nProcessed data saved to {output_dir}")

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  {len(X):,} records | {len(X.columns)} features | {y.mean():.2%} default rate")

    return X, y, metadata
