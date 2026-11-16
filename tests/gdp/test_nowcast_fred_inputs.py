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


def down(url):
    raise ConnectionError("https://x?api_key=SECRET")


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
                                 cache_dir=tmp_path / "c", get=down)
    # With a key, an API failure is the series' error: no keyless retry (``get`` is never used).
    assert msg == "MORTGAGE30US: RuntimeError"
    assert len(store.asof(date(2027, 1, 1), "philly_capex")) == 2  # other series still written
    class Boom:
        def get_series_all_releases(self, sid):
            raise ValueError("https://x?api_key=SECRET")
    msg = fi.refresh_fred_inputs(store, date(2026, 9, 21), fred=Boom(), cache_dir=tmp_path / "c2", get=down)
    assert "SECRET" not in msg
    assert fi.refresh_fred_inputs(None, date(2026, 9, 21), fred=FakeFred(frames()), cache_dir=tmp_path / "c3") is not None


class NoKey:
    api_key = None
    last_audit = {}

    def get_series_all_releases(self, sid):
        raise AssertionError("must not call the API without a key")


def fake_get(all_frames):
    """Serve ALFRED's series page and graph CSV from release frames."""
    by_id = {sid: normalize(f) for sid, f in all_frames.items()}

    def get(url):
        if "downloaddata" in url:
            sid = url.split("seid=")[1]
            vs = sorted(by_id[sid]["realtime_start"].dt.strftime("%Y-%m-%d").unique())
            opts = "".join(f'<option value="{v}">{v}</option>' for v in vs)
            return f'<select id="form_selected_vintage_dates">{opts}</select>'.encode()
        ids = url.split("id=")[1].split("&")[0].split(",")
        vints = url.split("vintage_date=")[1].split(",")
        f = by_id[ids[0]]
        dates = sorted(f["date"].dt.strftime("%Y-%m-%d").unique())
        head = ["observation_date"] + [f"{ids[0]}_{v.replace('-', '')}" for v in vints]
        lines = [",".join(head)]
        for d in dates:
            cells = []
            for v in vints:
                k = f[(f["date"] == d) & (f["realtime_start"] <= v)]
                cells.append("." if k.empty or pd.isna(k.iloc[-1]["value"]) else repr(float(k.iloc[-1]["value"])))
            lines.append(",".join([d] + cells))
        return "\n".join(lines).encode()
    return get


def normalize(f):
    f = f.copy()
    f["date"] = pd.to_datetime(f["date"])
    f["realtime_start"] = pd.to_datetime(f["realtime_start"])
    return f.sort_values(["date", "realtime_start"])


def test_keyless_fallback_when_no_key(tmp_path):
    fr = frames()
    api = fi.VintageSource(tmp_path / "api")
    api.fetch(fred=FakeFred(fr))
    keyless = fi.VintageSource(tmp_path / "kl")
    assert keyless.fetch(fred=NoKey(), get=fake_get(fr), delay=0) == {}
    for cutoff in ("2026-09-17", "2026-09-18", "2026-10-01"):
        pd.testing.assert_frame_equal(api.snapshot(cutoff), keyless.snapshot(cutoff), check_freq=False)
    import json
    m = json.loads((tmp_path / "kl" / "MORTGAGE30US.manifest.json").read_text())
    assert m["fetch_path"] == "keyless" and m["pagination_complete"] and m["missing_values_preserved"] and m["sha256"]
    assert json.loads((tmp_path / "api" / "BOPGTB.manifest.json").read_text())["fetch_path"] == "api"
    assert not fi.VintageSource(tmp_path / "kl").errors  # verified cache reloads


def test_refresh_drops_nan_vintages(tmp_path):
    fr = frames()
    fr["MORTGAGE30US"] = rel([("2026-09-10", "2026-09-10", 6.5), ("2026-09-10", "2026-09-24", float("nan"))])
    store = SeriesStore(tmp_path / "s")
    assert fi.refresh_fred_inputs(store, date(2026, 9, 30), fred=FakeFred(fr), cache_dir=tmp_path / "c") is None
    assert store.asof(date(2027, 1, 1), "mortgage_30y")["value"].tolist() == [6.5]
    snap = fi.VintageSource(tmp_path / "c").snapshot("2027-01-01")
    assert pd.isna(snap.loc["2026-09-10", "mortgage_30y"])  # cache keeps the withdrawal
    assert fi.full_report_frame(snap.assign(full_goods_balance=float("nan"))).index.is_monotonic_increasing


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_refreshing_same_multivintage_history_appends_nothing(tmp_path):
    store = SeriesStore(tmp_path / "s")
    path = tmp_path / "s" / "series" / "fred_inputs.csv"
    assert fi.refresh_fred_inputs(store, date(2026, 9, 20), fred=FakeFred(frames()), cache_dir=tmp_path / "c") is None
    rows = len(pd.read_csv(path))
    assert rows == 9  # philly has two vintages of 2026-08
    for day in (21, 22):
        assert fi.refresh_fred_inputs(store, date(2026, 9, day), fred=FakeFred(frames()),
                                      cache_dir=tmp_path / "c") is None
        assert len(pd.read_csv(path)) == rows
    # A genuinely new vintage is still written, once.
    fr = frames()
    fr["CEFDFSA066MSFRBPHI"] = rel([("2026-08-01", "2026-08-20", 10.0), ("2026-08-01", "2026-09-17", 12.0),
                                    ("2026-09-01", "2026-09-17", 8.0), ("2026-09-01", "2026-10-15", 9.0)])
    for day in (16, 17):
        assert fi.refresh_fred_inputs(store, date(2026, 10, day), fred=FakeFred(fr), cache_dir=tmp_path / "c") is None
    assert len(pd.read_csv(path)) == rows + 1
    assert store.asof(date(2026, 10, 18), "philly_capex")["value"].tolist() == [12.0, 9.0]


def test_new_vintages_filter_drops_older_vintages(tmp_path):
    store = SeriesStore(tmp_path)
    store.upsert(fi.SOURCE, pd.DataFrame({"series": ["a"], "date": ["2026-08-01"], "value": [2.0],
                                          "available_from": ["2026-09-10"], "first_seen": ["2026-09-10"]}))
    frame = pd.DataFrame({"series": ["a", "a", "a", "b"],
                          "date": pd.to_datetime(["2026-08-01"] * 3 + ["2026-08-01"]),
                          "value": [1.0, 2.0, 3.0, 4.0],
                          "available_from": pd.to_datetime(["2026-08-20", "2026-09-10", "2026-10-01", "2026-08-20"])})
    assert fi._new_vintages(store, frame)["value"].tolist() == [2.0, 3.0, 4.0]


class KeyedDown:
    api_key = "present"
    last_audit = {}

    def get_series_all_releases(self, sid):
        raise RuntimeError("ALFRED connection failure")


def test_api_failure_with_key_never_falls_back_to_keyless(tmp_path):
    def get(url):
        raise AssertionError("keyless path used although an API key is present")
    src = fi.VintageSource(tmp_path)
    errors = src.fetch(fred=KeyedDown(), get=get, delay=0)
    assert errors == {sid: "RuntimeError" for sid in fi.NEW_FRED.values()}


def test_keyless_fetch_has_a_hard_request_cap(tmp_path, monkeypatch):
    calls = []
    inner = fake_get(frames())

    def get(url):
        calls.append(url)
        return inner(url)
    monkeypatch.setattr(fi, "KEYLESS_MAX_REQUESTS", 5)
    errors = fi.VintageSource(tmp_path).fetch(fred=NoKey(), get=get, delay=0)
    assert len(calls) == 5  # two requests per series here: two series, then one page of the third
    assert set(errors) == set(list(fi.NEW_FRED.values())[2:])
    assert set(errors.values()) == {"RequestCapReached"}


def test_fetch_stops_at_the_deadline(tmp_path):
    clock = Clock()

    class Slow(FakeFred):
        def get_series_all_releases(self, sid):
            clock.t += 50.0
            return super().get_series_all_releases(sid)
    store = SeriesStore(tmp_path / "s")
    msg = fi.refresh_fred_inputs(store, date(2026, 9, 20), fred=Slow(frames()), cache_dir=tmp_path / "c",
                                 budget_s=120.0, clock=clock)
    later = list(fi.NEW_FRED.values())[3:]
    assert msg == "; ".join(f"{sid}: BudgetExceeded" for sid in later)
    assert clock.t == 150.0  # three series fetched, then the budget was spent
    assert len(store.asof(date(2027, 1, 1), "philly_capex")) == 2  # fetched series still written


def test_legacy_cache_is_migrated(tmp_path):
    legacy, new = tmp_path / "legacy", tmp_path / "new"
    fi.VintageSource(legacy).fetch(fred=FakeFred(frames()))
    assert sorted(fi.migrate_legacy_cache(new, legacy)) == sorted(fi.NEW_FRED.values())
    assert not fi.VintageSource(new).errors
    assert fi.VintageSource(new).snapshot("2026-10-01").equals(fi.VintageSource(legacy).snapshot("2026-10-01"))
    assert fi.migrate_legacy_cache(new, legacy) == []  # present: never re-copied
    assert fi.CACHE_DIR == fi.DATA_DIR / "input_cache"
