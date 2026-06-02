import numpy as np
import pandas as pd
from shared.ridge_fit import fit_ridge_with_cv

def test_fit_ridge_with_cv_picks_alpha_from_grid():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.normal(size=n),
    }, index=pd.date_range("2014-01-01", periods=n, freq="MS"))
    y = 1.5 * X["a"] - 0.5 * X["b"] + rng.normal(scale=0.2, size=n)
    result = fit_ridge_with_cv(X, y, alpha_grid=[0.01, 0.1, 1.0, 10.0], n_splits=5)
    assert result.alpha in [0.01, 0.1, 1.0, 10.0]
    # Coefficient sign sanity
    assert result.coefs.loc["a"] > 0.5
    assert result.coefs.loc["b"] < -0.1
    assert result.fitted_values.shape == (n,)
