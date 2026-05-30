import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import warnings

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    _XGBOOST_AVAILABLE = False
    warnings.warn(
        "xgboost not installed; falling back to sklearn GradientBoostingClassifier. "
        "Install with: pip install xgboost",
        ImportWarning,
    )


class ChallengerModel:
    """
    XGBoost (or GradientBoosting) challenger model for comparison against the WoE scorecard.
    Higher accuracy but less interpretable — the scorecard is preferred for regulatory use.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        random_state: int = 42,
    ):
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_state,
        )
        self.model = None
        self.feature_names = None

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None):
        self.feature_names = X.columns.tolist()

        if _XGBOOST_AVAILABLE:
            self.model = XGBClassifier(
                eval_metric="logloss",
                use_label_encoder=False,
                **self.params,
            )
        else:
            self.model = GradientBoostingClassifier(**self.params)

        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model has not been trained yet")

        if _XGBOOST_AVAILABLE:
            importances = self.model.feature_importances_
        else:
            importances = self.model.feature_importances_

        return (
            pd.DataFrame({"feature": self.feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def compare_with_scorecard(
        self, scorecard, X: pd.DataFrame, y: pd.Series
    ) -> pd.DataFrame:
        """Return a side-by-side AUC comparison of this model vs the scorecard."""
        challenger_proba = self.predict_proba(X)
        scorecard_proba = scorecard.predict_proba(X)

        return pd.DataFrame([
            {"model": "Scorecard (WoE + LogReg)", "auc_roc": roc_auc_score(y, scorecard_proba)},
            {"model": "Challenger (XGBoost)", "auc_roc": roc_auc_score(y, challenger_proba)},
        ])
