import numpy as np
import pandas as pd
import pytest
from gdp.backtest.gdpnow_benchmark import score_cached_benchmarks


def frames():
    current = pd.DataFrame({'quarter': ['2025-Q1'], 'ref_date': pd.to_datetime(['2025-04-01']), 'actual_advance': [2.], 'nowcast': [3.], 'bridge': [4.]})
    stale = current.assign(bridge=np.nan, nowcast=9., gdpnow=2.5, ar1=1.5, err_ours=7.)
    return current, stale


def test_refresh_preserves_new_forecasts_only_reuses_benchmarks():
    current, stale = frames()
    scored = score_cached_benchmarks(current, stale)
    assert scored.bridge.iloc[0] == 4.
    assert scored.nowcast.iloc[0] == 3.
    assert scored.err_ours.iloc[0] == 1.
    assert scored.gdpnow.iloc[0] == 2.5


def test_refresh_rejects_duplicate_missing_or_changed_outcome():
    current, stale = frames()
    for bad in (pd.concat([stale, stale]), stale.iloc[:0], stale.assign(actual_advance=42.)):
        with pytest.raises(ValueError):
            score_cached_benchmarks(current, bad)


def test_explicit_partial_benchmark_refresh_keeps_new_forecast_dates():
    current, stale = frames()
    scored = score_cached_benchmarks(current, stale.iloc[:0], allow_missing=True)
    assert len(scored) == 1 and scored.bridge.iloc[0] == 4.
    assert scored.gdpnow.isna().all() and scored.err_gdpnow.isna().all()
