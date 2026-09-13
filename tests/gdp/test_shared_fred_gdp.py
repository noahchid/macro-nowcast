"""Aggregation-semantics reproduction check (GDP integration spec,
Phase 4 criterion #5 guard).

The shared FRED batch (shared/fred.py) must hand GDP a monthly frame that is
column-for-column identical to what gdp.data.fred_fetcher.fetch_all would
have produced from the same raw FRED series — so that GDP's own
resample("QS").mean() re-aggregation yields identical quarterly predictors.
Offline: raw series are synthetic, no API calls.
"""
import numpy as np
import pandas as pd

from shared.fred import SeriesSpec, _frame_for_system, _gdp_specs, _gdp_post
from gdp.data.fred_fetcher import _load_config, _collect_fred_series, prepare_gdp_inputs
from gdp.data.transforms import compute_all_transforms


def _synthetic_raw(specs, seed=0):
    """A raw daily-ish series per unique FRED id (mimics fredapi output)."""
    rng = np.random.default_rng(seed)
    raw = {}
    for sp in specs:
        if sp.fred_id in raw:
            continue
        idx = pd.date_range("2005-01-03", "2026-06-01", freq="7D")
        raw[sp.fred_id] = pd.Series(
            100 + np.cumsum(rng.normal(0, 1, len(idx))), index=idx)
    return raw


def test_gdp_specs_match_standalone_collector():
    """The shared batch requests exactly the standalone fetcher's series,
    with GDP's conventions (monthly .last(), config observation_start)."""
    config = _load_config()
    expected = _collect_fred_series(config)
    obs = config.get("meta", {}).get("observation_start", "2005-01-01")
    specs = _gdp_specs()
    assert {sp.name: sp.fred_id for sp in specs} == expected
    assert all(sp.how == "last" for sp in specs)
    assert all(sp.observation_start == obs for sp in specs)


def test_gdp_monthly_frame_reproduces_standalone_fetcher():
    """shared/fred routing + _gdp_post == fetch_all's resample/transform path."""
    specs = _gdp_specs()
    raw = _synthetic_raw(specs)

    # shared path
    shared_frame = _gdp_post(_frame_for_system(specs, raw))

    # standalone path (gdp.data.fred_fetcher.fetch_all body, offline)
    data = {}
    for sp in specs:
        s = raw[sp.fred_id]
        s = s[s.index >= pd.Timestamp(sp.observation_start)]
        data[sp.name] = s.resample("MS").last()
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    standalone_frame = prepare_gdp_inputs(df.dropna(how="all"))

    pd.testing.assert_frame_equal(shared_frame, standalone_frame)

    # and therefore GDP's quarterly re-aggregation is identical too
    pd.testing.assert_frame_equal(
        shared_frame.resample("QS").mean(),
        standalone_frame.resample("QS").mean(),
    )
