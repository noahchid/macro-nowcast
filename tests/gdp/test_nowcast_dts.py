"""Daily Treasury Statement source: aliases, availability, refresh, backfill coverage."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from gdp.nowcast_hf.sources import dts
from gdp.nowcast_hf.sources.dts import (
    SERIES, available_from, backfill_dts, category_coverage, classify, fetch_dts, refresh_dts,
)
from gdp.nowcast_hf.store import SeriesStore

FIX = Path(__file__).parent / "fixtures" / "nowcast"


def _fixture_get(name, extra=()):
    payload = json.loads((FIX / name).read_text())
    payload["data"] = payload["data"] + list(extra)
    return lambda url, params: payload


def test_category_aliases_match_old_and_new_taxonomy():
    new = fetch_dts(date(2026, 11, 12), date(2026, 11, 12), get=_fixture_get("dts_2026-11-12.json"))
    old = fetch_dts(date(2010, 3, 15), date(2010, 3, 15), get=_fixture_get("dts_2010-03-15.json"))
    assert dict(zip(new["series"], new["value"])) == {
        "dts_federal_salaries": 890.0, "dts_military_pay": 11.0, "dts_defense": 2719.0,
        "dts_medicaid": 3140.0, "dts_withheld_taxes": 14430.0,
    }
    assert dict(zip(old["series"], old["value"])) == {
        "dts_federal_salaries": 192.0, "dts_defense": 1768.0, "dts_medicaid": 756.0,
    }
    # Same-named deposit rows and look-alikes must not match.
    assert classify("Deposits", "Dept of Defense (DoD) - misc") is None
    assert classify("Withdrawals", "Medicare") is None
    assert classify("Withdrawals", "DoD - Health") is None


def test_several_old_categories_for_one_series_are_summed():
    extra = [
        {"record_date": "2010-03-15", "transaction_type": "Withdrawals",
         "transaction_catg": "Defense Vendor Payments (EFT)", "transaction_today_amt": "10"},
        {"record_date": "2010-03-15", "transaction_type": "Withdrawals",
         "transaction_catg": "Other Withdrawals", "transaction_today_amt": "99"},
    ]
    df = fetch_dts(date(2010, 3, 15), date(2010, 3, 15), get=_fixture_get("dts_2010-03-15.json", extra))
    assert df.set_index("series").loc["dts_defense", "value"] == 1778.0


def test_dts_next_business_day_rule_skips_holiday():
    assert available_from(date(2026, 11, 25)) == date(2026, 11, 27)  # D+1 is Thanksgiving 11-26
    assert available_from(date(2026, 11, 12)) == date(2026, 11, 13)
    assert available_from(date(2026, 11, 13)) == date(2026, 11, 16)  # Friday -> Monday


def test_fetch_pages_and_shrinks_page_size_on_failure():
    calls = []

    def get(url, params):
        calls.append(params["page[size]"])
        if params["page[size]"] > 1000:
            raise TimeoutError("slow")
        return json.loads((FIX / "dts_2026-11-12.json").read_text())

    df = fetch_dts(date(2026, 11, 12), date(2026, 11, 12), get=get)
    assert calls[0] == 10000 and calls[-1] <= 1000 and len(df) == 5


def test_refresh_never_raises_on_http_error(tmp_path):
    def boom(url, params):
        raise ConnectionError("503")

    store = SeriesStore(tmp_path)
    err = refresh_dts(store, date(2026, 11, 13), get=boom)
    assert err and "503" in err
    assert refresh_dts(store, date(2026, 11, 13), fetch=False, get=boom) is None


def test_refresh_writes_vintages_snapshot_and_is_free_of_lookahead(tmp_path):
    store = SeriesStore(tmp_path)
    assert refresh_dts(store, date(2026, 11, 13), get=_fixture_get("dts_2026-11-12.json")) is None
    snap = tmp_path / "snapshots" / "dts" / "2026-11-13.json"
    assert snap.exists() and isinstance(json.loads(snap.read_bytes()), list)
    # Published 11-13, so not usable on 11-13 but usable on 11-14.
    assert store.asof(date(2026, 11, 13)).empty
    assert len(store.asof(date(2026, 11, 14))) == 5
    # Re-running with identical data adds nothing.
    assert refresh_dts(store, date(2026, 11, 14), get=_fixture_get("dts_2026-11-12.json")) is None
    assert len(store._read(store._path("dts"))) == 5


def test_backfill_coverage_report_shape(tmp_path):
    days = pd.bdate_range("2006-01-02", "2007-12-31")

    def get(url, params):
        lo = pd.Timestamp(params["filter"].split("gte:")[1][:10])
        hi = pd.Timestamp(params["filter"].split("lte:")[1][:10])
        rows = [
            {"record_date": f"{d:%Y-%m-%d}", "transaction_type": t, "transaction_catg": c,
             "transaction_today_amt": "5"}
            for d in days if lo <= d <= hi
            for t, c in (("Withdrawals", "Federal Salaries (EFT)"), ("Withdrawals", "Medicaid"),
                         ("Deposits", "Taxes - Withheld Individual/FICA"))
        ]
        return {"data": rows, "meta": {"total-pages": 1}}

    store = SeriesStore(tmp_path)
    assert backfill_dts(store, date(2006, 1, 1), end=date(2007, 12, 31), get=get) > 0
    cov = category_coverage(store)
    assert list(cov.columns) == SERIES and list(cov.index) == [2006, 2007]
    assert cov.loc[2006, "dts_federal_salaries"] == pytest.approx(1.0)
    assert cov.loc[2006, "dts_defense"] == 0.0
    # History is not lagged to the fetch date: usable shortly after publication.
    assert len(store.asof(date(2006, 1, 5), "dts_medicaid")) == 2  # Jan 2 and Jan 3


def test_refresh_gives_up_within_budget(tmp_path):
    now = [0.0]
    calls = []

    def get(url, params):
        calls.append(params["page[size]"])
        now[0] += 30  # each attempt burns its full timeout
        raise TimeoutError("timeout")

    store = SeriesStore(tmp_path)
    err = refresh_dts(store, date(2026, 11, 13), get=get, clock=lambda: now[0],
                      sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert err and "budget" in err
    assert now[0] <= 90 + 30 and len(calls) <= 4
    assert not (tmp_path / "snapshots" / "dts").exists()


def test_duplicate_row_across_page_boundary_is_not_double_counted():
    payload = json.loads((FIX / "dts_2026-11-12.json").read_text())
    rows = payload["data"]
    dup = next(r for r in rows if r["transaction_catg"].startswith("Federal Salaries"))
    pages = {1: rows[:3] + [dup], 2: [dup] + rows[3:]}  # same row ends p1 and starts p2
    seen = []

    def get(url, params):
        seen.append(params["sort"])
        return {"data": pages[params["page[number]"]], "meta": {"total-pages": 2}}

    df = fetch_dts(date(2026, 11, 12), date(2026, 11, 12), get=get)
    assert df.set_index("series").loc["dts_federal_salaries", "value"] == 890.0
    assert seen[0] == "record_date,transaction_type,transaction_catg"


def test_unparseable_rows_are_snapshotted_and_reported(tmp_path):
    store = SeriesStore(tmp_path)
    payload = {"data": [{"record_date": "2026-11-12", "unexpected": "shape"}], "meta": {"total-pages": 1}}
    err = refresh_dts(store, date(2026, 11, 13), get=lambda url, params: payload)
    assert err and "KeyError" in err
    snap = tmp_path / "snapshots" / "dts" / "2026-11-13.json"
    assert json.loads(snap.read_bytes()) == payload["data"]
    assert store.asof(date(2030, 1, 1)).empty
