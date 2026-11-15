from datetime import date

import pandas as pd
import pytest

from gdp.nowcast_hf.sources import fred_inputs as fi
from gdp.nowcast_hf.sources.census_advance import advance_or_full_asof
from gdp.nowcast_hf.store import SeriesStore


def rel(rows):
    return pd.DataFrame(rows, columns=["date", "realtime_start", "value"])


class FakeFred:
    def __init__(self, frames, fail=()):
        self.frames, self.fail, self.last_audit = frames, set(fail), {"pagination_complete": True,
                                                                     "observation_start": fi.OBSERVATION_START}

    def get_series_all_releases(self, sid):
        if sid in self.fail:
            raise RuntimeError("ALFRED connection failure")
        return self.frames[sid]


def frames():
    return {
        "CEFDFSA066MSFRBPHI": rel([("2026-08-01", "2026-08-20", 10.0), ("2026-08-01", "2026-09-17", 12.0),
                                   ("2026-09-01", "2026-09-17", 8.0)]),
        "CEFDISA066MSFRBNY": rel([("2026-09-01", "2026-09-15", 5.0)]),
        "MORTGAGE30US": rel([("2026-09-10", "2026-09-10", 6.5), ("2026-09-17", "2026-09-17", 6.4)]),
        "BOPGTB": rel([("2026-07-01", "2026-09-04", -78000.0)]),
        "WHLSLRIMSA": rel([("2026-07-01", "2026-09-10", 900000.0)]),
        "RETAILIMSA": rel([("2026-07-01", "2026-09-15", 800000.0)]),
    }


def test_vintage_snapshot_uses_realtime_start(tmp_path):
    src = fi.VintageSource(tmp_path, frames=frames())
    snap = src.snapshot("2026-09-17")  # same-day vintages excluded
    assert snap.loc["2026-08-01", "philly_capex"] == 10.0
    assert pd.isna(snap.get("philly_capex").get(pd.Timestamp("2026-09-01")))
    assert snap.loc["2026-09-10", "mortgage_30y"] == 6.5
    assert pd.Timestamp("2026-09-17") not in snap.index
    later = src.snapshot("2026-09-18")
    assert later.loc["2026-08-01", "philly_capex"] == 12.0
    assert later.loc["2026-09-17", "mortgage_30y"] == 6.4


def test_capex_surveys_monthly_alignment(tmp_path):
    snap = fi.VintageSource(tmp_path, frames=frames()).snapshot("2026-10-01")
    assert list(snap.columns) == list(fi.NEW_FRED)
    assert snap["philly_capex"].dropna().index.tolist() == [pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-01")]
    assert snap["empire_capex"].dropna().index.tolist() == [pd.Timestamp("2026-09-01")]
    assert all(d.day == 1 for d in snap["philly_capex"].dropna().index)


def test_full_report_frame_feeds_advance_or_full(tmp_path):
    snap = fi.VintageSource(tmp_path, frames=frames()).snapshot("2026-10-01")
    full = fi.full_report_frame(snap)
    assert list(full.columns) == ["trade_balance", "wholesale_inventories", "retail_inventories"]
    assert full.loc["2026-07-01", "trade_balance"] == -78000.0
    out = advance_or_full_asof(SeriesStore(tmp_path / "s"), full, date(2026, 10, 1))
    assert out.loc["2026-07-01", "retail_inventories"] == 800000.0
    # before the full report is published nothing is known
    assert fi.full_report_frame(fi.VintageSource(tmp_path, frames=frames()).snapshot("2026-09-04")).dropna(how="all").empty


def test_cache_roundtrip_verified(tmp_path):
    src = fi.VintageSource(tmp_path)
    assert src.fetch(fred=FakeFred(frames())) == {}
    again = fi.VintageSource(tmp_path)
    assert not again.errors and again.snapshot("2026-10-01").loc["2026-08-01", "philly_capex"] == 12.0


def test_refresh_writes_store_with_realtime_start(tmp_path):
    store = SeriesStore(tmp_path / "s")
    assert fi.refresh_fred_inputs(store, date(2026, 9, 20), fred=FakeFred(frames()), cache_dir=tmp_path / "c") is None
    old = store.asof(date(2026, 9, 17), "philly_capex")
    assert old["value"].tolist() == [10.0]
    new = store.asof(date(2026, 9, 18), "philly_capex")
    assert sorted(new["value"].tolist()) == [8.0, 12.0]
    assert store.asof(date(2026, 9, 17), "mortgage_30y")["value"].tolist() == [6.5]


def test_refresh_never_raises(tmp_path):
    store = SeriesStore(tmp_path / "s")
    assert fi.refresh_fred_inputs(store, date(2026, 9, 20), fetch=False) is None
    msg = fi.refresh_fred_inputs(store, date(2026, 9, 20), fred=FakeFred(frames(), fail={"MORTGAGE30US"}),
                                 cache_dir=tmp_path / "c")
    assert "MORTGAGE30US" in msg and "RuntimeError" in msg
    assert len(store.asof(date(2027, 1, 1), "philly_capex")) == 2  # other series still written
    class Boom:
        def get_series_all_releases(self, sid):
            raise ValueError("https://x?api_key=SECRET")
    msg = fi.refresh_fred_inputs(store, date(2026, 9, 21), fred=Boom(), cache_dir=tmp_path / "c2")
    assert "SECRET" not in msg
    assert fi.refresh_fred_inputs(None, date(2026, 9, 21), fred=FakeFred(frames()), cache_dir=tmp_path / "c3") is not None
