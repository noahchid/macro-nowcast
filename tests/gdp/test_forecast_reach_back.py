"""Forecast reach-back: the unchanged forecast replayed on the extended weekly grid.

Runs the real forecast on the first two quarters (about 10 s per replay), shared through
module fixtures so the suite pays for each replay once.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from gdp.backtest import forecast_reach_back as rb

QUARTERS = 2
pytestmark = pytest.mark.skipif(
    not (rb.GRID_PATH.exists() and rb.DAILY_PATH.exists() and rb.ADVANCE_PATH.exists()
         and any(rb.INPUT_CACHE.glob("*.csv"))),
    reason="forecast replay caches not present")


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    """Extended grid, one quarter per chunk (the second chunk needs a warm-up date)."""
    out = tmp_path_factory.mktemp("pilot")
    return out, rb.run_forecast_reach_back(out, max_quarters=QUARTERS, chunk_quarters=1)


def _original_grid():
    raw = pd.read_csv(rb.GRID_PATH)
    first = sorted(raw.quarter.unique())[:QUARTERS]
    return raw.loc[raw.quarter.isin(first), ["quarter", "ref_date", "days_to_release", "actual_advance"]]


def test_reach_back_matches_original_grid_on_shared_dates(pilot, tmp_path):
    _, extended = pilot
    original = rb.run_forecast_reach_back(tmp_path, max_quarters=QUARTERS, chunk_quarters=QUARTERS,
                                          grid=_original_grid())
    assert len(extended) > len(original) > 0  # the extension adds month-1/2 dates
    assert extended.replay_status.eq("emitted").all() and original.replay_status.eq("emitted").all()
    shared = original.merge(extended, on=rb.KEYS, suffixes=("_orig", "_ext"), validate="one_to_one")
    assert len(shared) == len(original)  # every original date is on the extended grid
    assert list(extended.columns) == list(original.columns)
    for col in rb.VALUE_COLUMNS + ["error", "days_to_release", "actual_advance",
                                   "bridge_weight", "factor_weight", "kalman_weight"]:
        assert np.allclose(shared[f"{col}_orig"], shared[f"{col}_ext"], atol=1e-9, rtol=0, equal_nan=True), col
    for col in ["fit_receipt", "component_forecasts", "training_last_released_quarter"]:
        assert (shared[f"{col}_orig"] == shared[f"{col}_ext"]).all(), col


def test_chunk_cache_resume(pilot, tmp_path, monkeypatch):
    out, chunked = pilot
    sig = json.loads(sorted((out / "chunks").glob("*.json"))[-1].read_text())
    assert len(sig["warmup"]) == 1  # the second chunk replays the first quarter's last date

    # One chunk per quarter equals one chunk for both: the warm-up carries the ensemble state.
    single = rb.run_forecast_reach_back(tmp_path / "single", max_quarters=QUARTERS, chunk_quarters=QUARTERS)
    pd.testing.assert_frame_equal(chunked, single, check_exact=False, atol=1e-9, rtol=0)

    # Resume: nothing is replayed and the frame is identical.
    calls = []
    real_run = rb._Forecast.run
    monkeypatch.setattr(rb._Forecast, "run", lambda self, grid: calls.append(grid) or real_run(self, grid))
    resumed = rb.run_forecast_reach_back(out, max_quarters=QUARTERS, chunk_quarters=1)
    assert calls == []
    pd.testing.assert_frame_equal(resumed, chunked)
    manifest = json.loads((out / "manifest.json").read_text())
    assert all(c["cached"] for c in manifest["chunks"])
    assert manifest["sha256"]["src/gdp/config/gdp_components.yaml"]

    # A changed input invalidates the cached chunks.
    stale = tmp_path / "stale"
    shutil.copytree(out, stale)
    hashes = rb.input_hashes()
    monkeypatch.setattr(rb, "input_hashes", lambda: {**hashes, "src/gdp/config/gdp_components.yaml": "changed"})

    class Recomputed(Exception):
        pass

    def refuse(self, grid):
        raise Recomputed

    monkeypatch.setattr(rb._Forecast, "run", refuse)
    with pytest.raises(Recomputed):
        rb.run_forecast_reach_back(stale, max_quarters=QUARTERS, chunk_quarters=1)
