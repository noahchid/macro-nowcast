"""
factor_model.py — Dynamic Factor Model for GDP Nowcasting
==========================================================
Extracts latent factors from a panel of monthly indicators via PCA,
then maps factors to GDP growth via second-stage OLS.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class FactorModel:
    """
    Two-stage factor model:
      Stage 1: PCA on standardized indicator panel → extract N factors
      Stage 2: OLS maps factors → GDP growth (QoQ SAAR)
    """

    def __init__(self, n_factors: int = 3, exclude_quarters: list[str] = None,
                 bootstrap_excludes_covid: bool = False):
        self.n_factors = n_factors
        self._bootstrap_excludes_covid = bootstrap_excludes_covid
        self.n_factors_used: int = 0
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_factors)
        self.second_stage = None
        self.residuals: pd.Series = pd.Series(dtype=float)
        self.residuals_clean: pd.Series = pd.Series(dtype=float)
        self._indicator_cols: list[str] = []
        self._exclude_quarters = [pd.Timestamp(q) for q in (exclude_quarters or [])]

    def fit(
        self,
        indicator_panel: pd.DataFrame,
        gdp_growth: pd.Series,
    ) -> bool:
        """
        Fit the two-stage factor model.

        Args:
            indicator_panel: Quarterly-frequency indicators (columns = different series)
            gdp_growth: Quarterly GDP growth (QoQ SAAR)
        """
        # Align and drop NaN
        common_idx = indicator_panel.index.intersection(gdp_growth.index)
        X = indicator_panel.loc[common_idx].dropna(axis=1, how="any")
        y = gdp_growth.loc[common_idx]

        # Drop rows with any NaN
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X[valid_mask]
        y = y[valid_mask]

        if len(X) < self.n_factors + 5:
            return False

        self._indicator_cols = list(X.columns)

        # Stage 1: PCA
        n_components = min(self.n_factors, len(self._indicator_cols), len(X) - 1)
        self.pca = PCA(n_components=n_components)
        X_scaled = self.scaler.fit_transform(X.values)
        factors = self.pca.fit_transform(X_scaled)
        self.n_factors_used = n_components

        # Stage 2: OLS with HAC
        factor_df = pd.DataFrame(
            factors, index=X.index,
            columns=[f"factor_{i}" for i in range(n_components)],
        )
        X_ols = sm.add_constant(factor_df)
        try:
            self.second_stage = sm.OLS(y, X_ols).fit(
                cov_type="HAC", cov_kwds={"maxlags": 4}
            )
        except Exception:
            return False

        # Store residuals — full set for bootstrap, clean set for MSE
        fitted = self.second_stage.predict(X_ols)
        self.residuals = y - fitted
        if self._exclude_quarters:
            mask = ~self.residuals.index.isin(self._exclude_quarters)
            self.residuals_clean = self.residuals[mask]
        else:
            self.residuals_clean = self.residuals.copy()

        return True

    def predict(self, indicator_row: pd.DataFrame) -> float:
        """
        Predict GDP growth from a single quarter's indicators.

        Args:
            indicator_row: DataFrame with 1 row, columns matching training panel.
        """
        if self.second_stage is None:
            return np.nan

        # Select only the columns used in training
        available = [c for c in self._indicator_cols if c in indicator_row.columns]
        if len(available) < len(self._indicator_cols) * 0.5:
            return np.nan  # Too many missing indicators

        # Fill missing with 0 (mean after standardization)
        row = indicator_row[self._indicator_cols].fillna(
            pd.Series(self.scaler.mean_, index=self._indicator_cols)
        )

        try:
            X_scaled = self.scaler.transform(row.values.reshape(1, -1))
            factors = self.pca.transform(X_scaled)
            factor_df = pd.DataFrame(
                factors, columns=[f"factor_{i}" for i in range(self.n_factors_used)],
            )
            X_ols = sm.add_constant(factor_df, has_constant="add")
            return float(self.second_stage.predict(X_ols)[0])
        except Exception:
            return np.nan

    def bootstrap_samples(
        self, point_forecast: float, n_boot: int = 2000,
        rng: np.random.Generator = None,
    ) -> np.ndarray:
        """Return array of bootstrap forecast draws."""
        if self.residuals is None or len(self.residuals) < 5 or np.isnan(point_forecast):
            return np.full(n_boot, point_forecast)
        # COVID treatment (F3): default keeps COVID residuals; flag swaps to clean set.
        # getattr default keeps models pickled before this flag existed loadable.
        source = (self.residuals_clean
                  if getattr(self, "_bootstrap_excludes_covid", False)
                  and len(self.residuals_clean) >= 5
                  else self.residuals)
        resid_vals = source.dropna().values
        if rng is not None:
            indices = rng.integers(0, len(resid_vals), size=n_boot)
        else:
            indices = np.random.randint(0, len(resid_vals), size=n_boot)
        return point_forecast + resid_vals[indices]

    def summary(self) -> dict:
        info = {
            "n_factors_used": self.n_factors_used,
            "n_indicators": len(self._indicator_cols),
            "n_residuals": len(self.residuals),
        }
        if self.pca is not None and hasattr(self.pca, "explained_variance_ratio_"):
            info["variance_explained"] = float(sum(self.pca.explained_variance_ratio_))
        if self.second_stage is not None:
            info["r2"] = self.second_stage.rsquared
        return info
