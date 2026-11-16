from datetime import date
from pathlib import Path

import pandas as pd

from gdp.nowcast_hf.config import enabled_inputs, load_nowcast_config
from gdp.nowcast_hf.sources import eia, tsa
from gdp.nowcast_hf.store import SeriesStore

FIX = Path(__file__).parent / "fixtures" / "nowcast"


def _fake_get(url: str) -> bytes:
    if url.endswith("WGFUPUS2w.xls"):
        return (FIX / "WGFUPUS2w.xls").read_bytes()
    if url.endswith("WCESTUS1w.xls"):
        return (FIX / "WCESTUS1w.xls").read_bytes()
    if "tsa.gov" in url:
        return (FIX / "tsa_2024.html").read_bytes()
    raise OSError("unexpected url " + url)


def test_eia_xls_parses_weekly_history():
    df = eia.fetch_eia("WGFUPUS2", get=_fake_get)
    assert set(df["series"]) == {"eia_gasoline_supplied"}
    assert list(df.columns) == ["series", "date", "value", "available_from"]
    assert df["date"].iloc[0] == date(1991, 2, 8)
    assert len(df) > 1500 and df["value"].notna().all()
    assert all(pd.Timestamp(d).weekday() == 4 for d in df["date"])  # week-ending Fridays
    assert (pd.to_datetime(df["available_from"]) - pd.to_datetime(df["date"])).dt.days.eq(7).all()


def test_eia_availability_is_conservative_on_holiday_week():
    # Thanksgiving 2025: week ending Fri 11-21 releases Wed 11-26 (or Thu 11-27 if delayed).
    we = date(2025, 11, 21)
    assert eia.available_from(we) == date(2025, 11, 28)
    assert eia.available_from(we) > date(2025, 11, 27)
    # the following week (ending 11-28) can slip to Thursday 12-04 at the latest
    assert eia.available_from(date(2025, 11, 28)) == date(2025, 12, 5)
    assert "+ 7" in eia.available_from.__doc__


def test_tsa_page_parses_all_days():
    df = tsa.fetch_tsa_year(2024, get=_fake_get)
    assert len(df) == 366  # 2024 is a leap year
    assert set(df["series"]) == {"tsa_throughput"}
    assert df["date"].iloc[0] == date(2024, 1, 1) and df["date"].iloc[-1] == date(2024, 12, 31)
    assert (pd.to_datetime(df["available_from"]) - pd.to_datetime(df["date"])).dt.days.eq(2).all()
    assert df["value"].min() > 1e5


def test_refresh_never_raises_on_http_error(tmp_path):
    def boom(url):
        raise OSError("HTTP 404")

    store = SeriesStore(root=tmp_path)
    err = eia.refresh_eia(store, date(2026, 11, 15), get=boom)
    assert err and "404" in err
    err = tsa.refresh_tsa(store, date(2026, 11, 15), get=boom)
    assert err and "404" in err
    assert store.asof(date(2030, 1, 1)).empty
    assert eia.refresh_eia(store, date(2026, 11, 15), fetch=False) is None


def test_refresh_writes_store_and_snapshots(tmp_path):
    store = SeriesStore(root=tmp_path)

    def get(url):  # WTTSTUS1 has no fixture: partial failure must not block the rest
        return _fake_get(url)

    err = eia.refresh_eia(store, date(2026, 11, 15), get=get)
    assert err and "eia_total_stocks" in err
    assert not store.asof(date(2030, 1, 1), "eia_crude_stocks").empty
    assert list((tmp_path / "snapshots" / "eia").glob("*.xls"))
    tsa.refresh_tsa(store, date(2026, 11, 15), get=get)
    assert not store.asof(date(2030, 1, 1), "tsa_throughput").empty


def test_tsa_never_reaches_row_features():
    inputs = enabled_inputs(load_nowcast_config())
    assert not [k for k, s in inputs if s.source == "tsa" or s.group == "tsa_archive"]


def test_eia_revision_not_backdated(tmp_path):
    import xlrd  # noqa: F401

    store = SeriesStore(root=tmp_path)
    raw = (FIX / "WGFUPUS2w.xls").read_bytes()
    get = lambda url: raw if url.endswith("WGFUPUS2w.xls") else (_ for _ in ()).throw(OSError("x"))
    eia.refresh_eia(store, date(2025, 12, 1), get=get)
    base = eia.fetch_eia("WGFUPUS2", get=get)
    wk = date(2025, 6, 6)
    # simulate a revised value for an already-stored week arriving on a later run
    revised = base.copy()
    revised.loc[revised["date"] == wk, "value"] += 5.0
    store.upsert("eia", revised.assign(first_seen="2026-03-01"))
    cutoff_before = date(2026, 2, 1)
    cutoff_after = date(2026, 3, 2)
    old = store.asof(cutoff_before, "eia_gasoline_supplied").query("date == @wk.isoformat()")["value"].iloc[0]
    new = store.asof(cutoff_after, "eia_gasoline_supplied").query("date == @wk.isoformat()")["value"].iloc[0]
    assert new == old + 5.0


GARBAGE = b"<html>Service moved; this is not the file you wanted</html>"


def test_garbage_payload_is_snapshotted_and_reported(tmp_path):
    store = SeriesStore(root=tmp_path)
    err = eia.refresh_eia(store, date(2026, 11, 15), get=lambda url: GARBAGE)
    assert err and all(name in err for name in eia.EIA_SERIES)
    snaps = sorted(p.name for p in (tmp_path / "snapshots" / "eia").iterdir())
    assert snaps == sorted(f"2026-11-15.{sid}.xls" for sid in eia.EIA_SERIES.values())
    assert (tmp_path / "snapshots" / "eia" / "2026-11-15.WGFUPUS2.xls").read_bytes() == GARBAGE
    err = tsa.refresh_tsa(store, date(2026, 11, 15), get=lambda url: GARBAGE)
    assert err and "no rows parsed" in err
    assert (tmp_path / "snapshots" / "tsa" / "2026-11-15.current.html").read_bytes() == GARBAGE
    assert store.asof(date(2030, 1, 1)).empty


def _tsa_store(tmp_path, last_day):
    store = SeriesStore(root=tmp_path)
    days = pd.date_range("2019-01-01", last_day, freq="D").date
    store.upsert(tsa.SOURCE, pd.DataFrame({"series": tsa.SERIES, "date": days, "value": 1e6,
                                           "available_from": [tsa.available_from(d) for d in days],
                                           "first_seen": "2026-11-15"}))
    return store


def test_tsa_refetches_previous_year_in_january_or_without_dec_31(tmp_path):
    asked = []

    def get(url):
        asked.append(url.rsplit("/", 1)[1])
        return (FIX / "tsa_2024.html").read_bytes()
    # Full through 2024-12-31, run in January 2025: the previous year is refetched anyway.
    store = _tsa_store(tmp_path / "a", "2024-12-31")
    assert tsa._target_years(store, date(2025, 1, 6)) == [None, 2024]
    assert tsa._target_years(store, date(2025, 2, 6)) == [None]  # February, Dec 31 stored
    # The store stops at 2024-12-29: refetched even after January.
    late = _tsa_store(tmp_path / "b", "2024-12-29")
    assert tsa._target_years(late, date(2025, 3, 1)) == [None, 2024]
    tsa.refresh_tsa(late, date(2025, 3, 1), get=get)
    assert asked == ["passenger-volumes", "2024"]
    assert "2024-12-31" in set(late.asof(date(2030, 1, 1), tsa.SERIES)["date"])
    # Years with no rows are still backfilled, the previous one once.
    empty = SeriesStore(root=tmp_path / "c")
    assert tsa._target_years(empty, date(2021, 1, 10)) == [None, 2019, 2020]
