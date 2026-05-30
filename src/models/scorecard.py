import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import KBinsDiscretizer
import warnings


class CreditScorecard:
    """
    Logistic regression-based credit scorecard with Weight of Evidence (WoE) binning.
    Industry-standard approach for interpretable credit risk models.
    """

    def __init__(self, base_score=600, base_odds=50, pdo=20, max_bins=5, min_bin_size=0.05):
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo
        self.max_bins = max_bins
        self.min_bin_size = min_bin_size

        self.woe_bins = {}
        self.scorecard_points = {}
        self.model = None
        self.feature_names = None

    def _calculate_woe_iv(self, X, y, feature):
        """Calculate Weight of Evidence and Information Value for a feature."""
        df = pd.DataFrame({"feature": X[feature], "target": y})

        if df["feature"].dtype in ["int64", "float64"]:
            # Fill NaNs with median before binning — KBinsDiscretizer rejects NaN
            median_val = df["feature"].median()
            df["feature"] = df["feature"].fillna(median_val)
            n_bins = min(self.max_bins, df["feature"].nunique())
            discretizer = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df["bin"] = discretizer.fit_transform(df[["feature"]]).ravel()
            bin_edges = discretizer.bin_edges_[0]
        else:
            df["feature"] = df["feature"].fillna("Unknown")
            df["bin"] = df["feature"].astype("category").cat.codes
            bin_edges = None

        woe_df = df.groupby("bin").agg(
            total=("target", "count"), defaults=("target", "sum")
        )
        woe_df["non_defaults"] = woe_df["total"] - woe_df["defaults"]

        min_size = len(df) * self.min_bin_size
        woe_df = woe_df[woe_df["total"] >= min_size]

        total_defaults = max(woe_df["defaults"].sum(), 1)
        total_non_defaults = max(woe_df["non_defaults"].sum(), 1)

        woe_df["dist_defaults"] = woe_df["defaults"] / total_defaults
        woe_df["dist_non_defaults"] = woe_df["non_defaults"] / total_non_defaults
        woe_df["woe"] = np.log(
            (woe_df["dist_non_defaults"] + 0.0001) / (woe_df["dist_defaults"] + 0.0001)
        )
        woe_df["iv"] = (woe_df["dist_non_defaults"] - woe_df["dist_defaults"]) * woe_df["woe"]

        return woe_df, woe_df["iv"].sum(), bin_edges

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names = X.columns.tolist()
        X_woe = pd.DataFrame(index=X.index)

        print("Calculating Weight of Evidence...")
        for feature in self.feature_names:
            woe_df, iv, bin_edges = self._calculate_woe_iv(X, y, feature)
            print(f"  {feature}: IV = {iv:.4f}")
            self.woe_bins[feature] = {
                "woe_mapping": woe_df["woe"].to_dict(),
                "bin_edges": bin_edges,
                "iv": iv,
            }
            X_woe[feature] = self._transform_to_woe(X[feature], feature)

        self.model = LogisticRegression(
            penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=42
        )
        self.model.fit(X_woe, y)
        self._calculate_points()
        return self

    def _transform_to_woe(self, feature_values: pd.Series, feature_name: str) -> pd.Series:
        woe_mapping = self.woe_bins[feature_name]["woe_mapping"]
        bin_edges = self.woe_bins[feature_name]["bin_edges"]

        if bin_edges is not None:
            bins = np.digitize(feature_values, bin_edges[1:-1])
            return pd.Series(bins, index=feature_values.index).map(woe_mapping).fillna(0)
        else:
            codes = feature_values.astype("category").cat.codes
            return codes.map(woe_mapping).fillna(0)

    def _calculate_points(self):
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        self.scorecard_points["_base_points"] = round(offset - factor * self.model.intercept_[0])

        for i, feature in enumerate(self.feature_names):
            coef = self.model.coef_[0][i]
            woe_mapping = self.woe_bins[feature]["woe_mapping"]
            self.scorecard_points[feature] = {
                bin_id: round(-factor * coef * woe)
                for bin_id, woe in woe_mapping.items()
            }

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        total = np.full(len(X), self.scorecard_points["_base_points"], dtype=float)

        for feature in self.feature_names:
            bin_edges = self.woe_bins[feature]["bin_edges"]
            if bin_edges is not None:
                bins = np.digitize(X[feature].values, bin_edges[1:-1])
            else:
                bins = X[feature].astype("category").cat.codes.values

            pts = pd.Series(bins).map(self.scorecard_points[feature]).fillna(0).values
            total += pts

        return np.clip(total, 300, 850).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_woe = pd.DataFrame(index=X.index)
        for feature in self.feature_names:
            X_woe[feature] = self._transform_to_woe(X[feature], feature)
        return self.model.predict_proba(X_woe)[:, 1]

    def get_scorecard_table(self) -> pd.DataFrame:
        rows = []
        for feature in self.feature_names:
            bin_edges = self.woe_bins[feature]["bin_edges"]
            points_mapping = self.scorecard_points[feature]
            woe_mapping = self.woe_bins[feature]["woe_mapping"]

            for bin_id, points in points_mapping.items():
                if bin_edges is not None:
                    idx = int(bin_id)
                    lo = bin_edges[idx] if idx < len(bin_edges) else bin_edges[-2]
                    hi = bin_edges[idx + 1] if idx + 1 < len(bin_edges) else bin_edges[-1]
                    bin_label = f"{lo:.2f} - {hi:.2f}"
                else:
                    bin_label = f"Category {bin_id}"

                rows.append({
                    "Feature": feature,
                    "Bin": bin_label,
                    "WoE": round(woe_mapping[bin_id], 4),
                    "Points": points,
                })
        return pd.DataFrame(rows)
