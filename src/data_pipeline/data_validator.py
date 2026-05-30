import pandas as pd
import numpy as np
from typing import List, Tuple


class DataValidator:
    """Validate data quality before model training."""

    REQUIRED_COLUMNS = [
        "loan_amnt", "annual_inc", "dti", "revol_util",
        "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "total_acc",
    ]

    NUMERIC_BOUNDS = {
        "dti": (0, 100),
        "revol_util": (0, 100),
        "annual_inc": (1_000, 10_000_000),
        "loan_amnt": (500, 1_000_000),
        "int_rate": (0, 100),
    }

    @classmethod
    def validate(cls, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        issues: List[str] = []

        if len(df) == 0:
            issues.append("DataFrame is empty")
            return False, issues

        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")

        for col, (lo, hi) in cls.NUMERIC_BOUNDS.items():
            if col in df.columns:
                n_out = ((df[col] < lo) | (df[col] > hi)).sum()
                if n_out > 0:
                    pct = n_out / len(df) * 100
                    issues.append(
                        f"{col}: {n_out} values outside [{lo}, {hi}] ({pct:.1f}%)"
                    )

        for col in df.columns:
            miss_rate = df[col].isnull().mean()
            if miss_rate > 0.5:
                issues.append(f"{col}: {miss_rate:.1%} missing (>50%)")

        if "default_flag" in df.columns:
            if df["default_flag"].nunique() < 2:
                issues.append("Target variable has only one class")
            rate = df["default_flag"].mean()
            if rate < 0.01 or rate > 0.99:
                issues.append(f"Extreme default rate: {rate:.2%}")

        return len(issues) == 0, issues

    @classmethod
    def report(cls, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for col in df.columns:
            is_numeric = pd.api.types.is_numeric_dtype(df[col])
            rows.append({
                "column": col,
                "dtype": str(df[col].dtype),
                "null_count": df[col].isnull().sum(),
                "null_pct": round(df[col].isnull().mean() * 100, 2),
                "unique": df[col].nunique(),
                "min": df[col].min() if is_numeric else None,
                "max": df[col].max() if is_numeric else None,
                "mean": round(df[col].mean(), 4) if is_numeric else None,
            })
        return pd.DataFrame(rows).sort_values("null_pct", ascending=False)
