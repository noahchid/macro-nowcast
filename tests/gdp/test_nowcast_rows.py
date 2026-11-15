import numpy as np
import pandas as pd
import pytest

from gdp.nowcast_hf.config import InputSpec, RowSpec
from gdp.nowcast_hf.rows import CARRIED_KEY, fit_row, predict_row


def _spec(alpha=0.0, cap=None, names=("a", "b"), key="inventories"):
    ins = [InputSpec(n, "bridge", n, "monthly", "level", "bridge_monthly", n) for n in names]
    return RowSpec(key, key, ins, 1, alpha, cap)


def _panel(n=40, seed=1, noise=0.1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2012-01-01", periods=n, freq="QS")
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 + 2.0 * a[t] - 1.0 * b[t] + 0.3 * y[t - 1] + rng.normal(scale=noise)
    return pd.DataFrame({"a": a, "b": b, "inventories_growth": y}, index=idx)


TRAIN_END = pd.Timestamp("2021-10-01")


def test_row_is_linear_value_equals_const_plus_coef_dot_features():
    p = _panel()
    fit = fit_row(p, _spec(), TRAIN_END, ())
    assert fit.kind == "main" and fit.feature_cols == ["a", "b"] and fit.dropped_features == []
    assert fit.coefs["a"] == pytest.approx(2.0, abs=0.15)
    q = p.index[-1]
    v, used = predict_row(fit, p, q)
    manual = fit.coefs["const"] + fit.coefs["a"] * p.at[q, "a"] + fit.coefs["b"] * p.at[q, "b"] \
        + fit.coefs["_ar1"] * p["inventories_growth"].iloc[-2]
    assert v == pytest.approx(manual, abs=1e-12)
    assert used["a"] == p.at[q, "a"] and used["_ar1"] == p["inventories_growth"].iloc[-2]
    assert used[CARRIED_KEY] == []


def test_ridge_shrinks_and_cap_clips_inventories():
    p = _panel(noise=0.3)
    ols = fit_row(p, _spec(), TRAIN_END, ())
    ridge = fit_row(p, _spec(alpha=50.0), TRAIN_END, ())
    assert abs(ridge.coefs["a"]) < abs(ols.coefs["a"])
    capped = fit_row(p, _spec(cap=0.5), TRAIN_END, ())
    assert abs(capped.coefs["a"]) == 0.5 and abs(capped.coefs["b"]) <= 0.5
    # constant re-centred: residuals still average zero
    assert capped.resid.mean() == pytest.approx(0.0, abs=1e-9)


def test_insufficient_history_falls_back_to_ar_only():
    p = _panel(n=40)
    p.loc[p.index[:30], "a"] = np.nan  # only 10 quarters of feature a
    fit = fit_row(p, _spec(), TRAIN_END, ())
    assert fit.dropped_features == ["a"] and fit.feature_cols == ["b"] and fit.kind == "main"
    short = fit_row(p.iloc[:14], _spec(), TRAIN_END, ())
    assert short.kind == "ar_only" and set(short.coefs) == {"const", "_ar1"} and short.feature_cols == []
    v, used = predict_row(short, p, p.index[-1])
    assert v == pytest.approx(short.coefs["const"] + short.coefs["_ar1"] * p["inventories_growth"].iloc[-2])


def test_covid_quarters_excluded_and_train_end_respected():
    p = _panel()
    p.loc["2020-04-01", "inventories_growth"] = 500.0
    clean = fit_row(p, _spec(), TRAIN_END)  # default COVID exclusion
    dirty = fit_row(p, _spec(), TRAIN_END, ())
    assert pd.Timestamp("2020-04-01") not in clean.resid.index
    assert abs(clean.coefs["a"] - 2.0) < abs(dirty.coefs["a"] - 2.0)
    assert fit_row(p, _spec(), TRAIN_END).resid.index.max() <= TRAIN_END


def test_one_quarter_carry_then_nan():
    p = _panel()
    fit = fit_row(p, _spec(), TRAIN_END, ())
    q = p.index[-1]
    p.loc[q, "a"] = np.nan
    v, used = predict_row(fit, p, q)
    assert used[CARRIED_KEY] == ["a"] and used["a"] == p.at[p.index[-2], "a"] and np.isfinite(v)
    p.loc[p.index[-2], "a"] = np.nan
    v2, _ = predict_row(fit, p, q)
    assert np.isnan(v2)


def test_current_quarter_ar_carried_when_last_target_unpublished():
    p = _panel()
    fit = fit_row(p, _spec(), TRAIN_END, ())
    p.loc[p.index[-1], "inventories_growth"] = np.nan
    new_q = p.index[-1] + pd.offsets.QuarterBegin(startingMonth=1)
    p.loc[new_q] = np.nan
    v, used = predict_row(fit, p, new_q)  # features all missing -> carried from last quarter
    assert np.isfinite(v) and "_ar1" in used[CARRIED_KEY]
