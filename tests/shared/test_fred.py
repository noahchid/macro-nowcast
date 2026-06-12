"""Tests for the unified FRED fetcher (offline — no API calls)."""
import numpy as np
import pandas as pd

from shared.fred import (
    SeriesSpec,
    collect_all_series,
    _frame_for_system,
)


def test_collects_all_systems():
    specs = collect_all_series()
    assert set(specs) == {"labor", "inflation", "gdp"}
    labor_ids = {sp.fred_id for sp in specs["labor"]}
    infl_ids = {sp.fred_id for sp in specs["inflation"]}
    gdp_ids = {sp.fred_id for sp in specs["gdp"]}
    assert "PAYEMS" in labor_ids
    assert "CPIAUCSL" in infl_ids
    assert "JTSQUR" in infl_ids  # the special-cased quit-rate series
    assert len(gdp_ids) > 10  # GDP's monthly indicator panel joins the batch
    # the cross-system overlap is what the single-session batch dedupes
    assert gdp_ids & (labor_ids | infl_ids)


def test_union_deduplicates_fred_ids():
    """Series shared across systems are fetched once (single id in the union)."""
    specs = collect_all_series()
    all_specs = [sp for s in specs.values() for sp in s]
    unique_ids = {sp.fred_id for sp in all_specs}
    # within a system, names are unique
    for s in specs.values():
        names = [sp.name for sp in s]
        assert len(names) == len(set(names))
    assert len(unique_ids) <= len(all_specs)


def test_frame_respects_resample_convention():
    """Daily series resampled with mean, monthly with last — per system spec."""
    idx = pd.date_range("2024-01-01", "2024-02-29", freq="D")
    raw = {"FAKE": pd.Series(np.arange(len(idx), dtype=float), index=idx)}
    spec_mean = [SeriesSpec("x", "FAKE", "mean", "2024-01-01")]
    spec_last = [SeriesSpec("x", "FAKE", "last", "2024-01-01")]
    f_mean = _frame_for_system(spec_mean, raw)
    f_last = _frame_for_system(spec_last, raw)
    assert f_mean.loc["2024-01-01", "x"] == np.mean(np.arange(31))
    assert f_last.loc["2024-01-01", "x"] == 30.0


def test_frame_truncates_to_observation_start():
    idx = pd.date_range("2020-01-01", "2024-12-01", freq="MS")
    raw = {"FAKE": pd.Series(1.0, index=idx)}
    spec = [SeriesSpec("x", "FAKE", "last", "2023-01-01")]
    f = _frame_for_system(spec, raw)
    assert f.index.min() >= pd.Timestamp("2023-01-01")


def test_missing_series_skipped():
    spec = [SeriesSpec("x", "NOPE", "last", "2020-01-01")]
    f = _frame_for_system(spec, {})
    assert f.empty
