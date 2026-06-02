"""
ridge_fit.py — Ridge Regression with TimeSeriesSplit CV Alpha Selection
========================================================================
Ported from fed-inflation-forecast, adapted to use TimeSeriesSplit
for proper time-series cross-validation (no future data leakage).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class RidgeFitResult:
    alpha: float
    intercept: float
    coefs: pd.Series          # index = feature name
    fitted_values: pd.Series  # index = X.index
    residuals: pd.Series
    cv_scores: dict           # {alpha: mean MSE}
    _model: Ridge = field(default=None, repr=False)  # stored for predict()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using the fitted ridge model."""
        return self._model.predict(X.values)


def fit_ridge_with_cv(X: pd.DataFrame, y: pd.Series,
                      alpha_grid: list, n_splits: int = 5) -> RidgeFitResult:
    """Fit ridge with alpha chosen by TimeSeriesSplit CV on training data."""
    assert len(X) == len(y), "X and y must align"
    assert len(X) >= n_splits * 2, "Not enough data for CV"

    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_scores = {}
    for alpha in alpha_grid:
        fold_mses = []
        for train_idx, val_idx in tscv.split(X):
            m = Ridge(alpha=alpha)
            m.fit(X.iloc[train_idx].values, y.iloc[train_idx].values)
            pred = m.predict(X.iloc[val_idx].values)
            fold_mses.append(float(np.mean((y.iloc[val_idx].values - pred) ** 2)))
        cv_scores[alpha] = float(np.mean(fold_mses))

    best_alpha = min(cv_scores, key=cv_scores.get)
    final = Ridge(alpha=best_alpha)
    final.fit(X.values, y.values)
    fitted = pd.Series(final.predict(X.values), index=X.index, name="fitted")
    resid = (y - fitted).rename("residual")
    coefs = pd.Series(final.coef_, index=X.columns, name="coef")

    return RidgeFitResult(
        alpha=best_alpha,
        intercept=float(final.intercept_),
        coefs=coefs,
        fitted_values=fitted,
        residuals=resid,
        cv_scores=cv_scores,
        _model=final,
    )
