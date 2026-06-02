"""Tests for ridge regression with TimeSeriesSplit CV."""
import numpy as np
import pandas as pd
import pytest
from shared.ridge_fit import fit_ridge_with_cv, RidgeFitResult


@pytest.fixture
def linear_data():
    """Synthetic data where y = 2*x1 + 3*x2 + noise."""
    rng = np.random.default_rng(42)
    n = 100
    X = pd.DataFrame({
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(0, 1, n),
    })
    y = pd.Series(2 * X["x1"] + 3 * X["x2"] + rng.normal(0, 0.5, n), name="y")
    return X, y


class TestRidgeFit:
    def test_returns_result_type(self, linear_data):
        X, y = linear_data
        result = fit_ridge_with_cv(X, y, alpha_grid=[0.01, 0.1, 1.0, 10.0])
        assert isinstance(result, RidgeFitResult)

    def test_best_alpha_in_grid(self, linear_data):
        X, y = linear_data
        grid = [0.01, 0.1, 1.0, 10.0]
        result = fit_ridge_with_cv(X, y, alpha_grid=grid)
        assert result.alpha in grid

    def test_coefs_close_to_true(self, linear_data):
        X, y = linear_data
        result = fit_ridge_with_cv(X, y, alpha_grid=[0.01, 0.1, 1.0])
        assert abs(result.coefs["x1"] - 2.0) < 0.5
        assert abs(result.coefs["x2"] - 3.0) < 0.5

    def test_fitted_values_shape(self, linear_data):
        X, y = linear_data
        result = fit_ridge_with_cv(X, y, alpha_grid=[0.1, 1.0])
        assert len(result.fitted_values) == len(X)
        assert result.fitted_values.index.equals(X.index)

    def test_residuals_shape(self, linear_data):
        X, y = linear_data
        result = fit_ridge_with_cv(X, y, alpha_grid=[0.1, 1.0])
        assert len(result.residuals) == len(y)

    def test_cv_scores_has_all_alphas(self, linear_data):
        X, y = linear_data
        grid = [0.01, 0.1, 1.0, 10.0, 100.0]
        result = fit_ridge_with_cv(X, y, alpha_grid=grid)
        assert set(result.cv_scores.keys()) == set(grid)

    def test_too_few_samples_raises(self):
        X = pd.DataFrame({"x1": [1, 2, 3]})
        y = pd.Series([1, 2, 3])
        with pytest.raises(AssertionError):
            fit_ridge_with_cv(X, y, alpha_grid=[0.1])

    def test_predict_method(self, linear_data):
        X, y = linear_data
        result = fit_ridge_with_cv(X, y, alpha_grid=[0.1, 1.0])
        new_X = pd.DataFrame({"x1": [1.0], "x2": [1.0]})
        pred = result.predict(new_X)
        assert abs(pred[0] - 5.0) < 1.0  # 2*1 + 3*1 = 5
