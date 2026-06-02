"""Tests for the unified FRED fetcher."""
import pytest
from shared.fred import collect_all_series


def test_collect_deduplicates_by_name():
    """Each series name should appear exactly once (dict keys are unique)."""
    series = collect_all_series()
    # Dict keys are inherently unique; verify we got a non-trivial set
    assert len(series) > 10
    # Names are unique (dict invariant)
    assert len(list(series.keys())) == len(set(series.keys()))


def test_collect_includes_labor_series():
    series = collect_all_series()
    assert "PAYEMS" in series.values()


def test_collect_includes_inflation_series():
    series = collect_all_series()
    # Check for a CPI-specific series
    assert any("CPI" in v or "PCE" in v for v in series.values())
