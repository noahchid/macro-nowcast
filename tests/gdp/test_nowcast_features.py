from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from gdp.data.fred_fetcher import prepare_gdp_inputs
from gdp.data.transforms import build_bridge_quarterly
from gdp.models.bridge_model import BridgeModel
from gdp.nowcast_hf.config import BRIDGE_ROWS, REPLACED_BRIDGE_PREDICTORS, load_nowcast_config
from gdp.nowcast_hf.features import (
    DTS_DEFENSE_BREAK, TARGET_COLUMNS, YOY_BREAKS, build_panel, feature_sources, qtd_yoy,
)

COMPONENTS = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "src/gdp/config/gdp_components.yaml").read_text()
)["components"]
ASOF = date(2026, 11, 15)
CURRENT = pd.Timestamp("2026-10-01")
MONTHLY_LEVELS = (
    "retail_sales", "auto_sales", "consumer_confidence", "personal_income", "nonfarm_payrolls",
    "unemployment_rate", "avg_hourly_earnings", "durable_goods_orders", "cap_goods_shipments",
    "housing_starts", "building_permits", "mfg_inventories", "gov_employment",
    "federal_expenditures", "trade_balance", "usd_broad", "real_pce_monthly",
    "wholesale_inventories", "retail_inventories",
)
HF_COLUMNS = ("financial_conditions", "credit_spread", "oil_wti", "usd_broad", "yield_curve", "icsa")


# --------------------------------------------------------------------------- qtd_yoy


def test_qtd_yoy_uses_same_calendar_span():
    s = pd.Series(1000.0, pd.date_range("2025-01-01", "2026-12-31", freq="D"))
    s["2025-10-01":"2025-11-14"] = 100.0  # the same span one year earlier
    s["2026-10-01":"2026-11-14"] = 110.0  # quarter-to-date, last date before asof
    # the rest of 2025-Q4 (1000) and every value on/after asof (1000) must not count
    assert qtd_yoy(s, pd.Period("2026Q4"), ASOF) == pytest.approx(10.0)
    # weekly observations: same rule
    w = s[s.index.dayofweek == 4]
    assert qtd_yoy(w, pd.Period("2026Q4"), ASOF) == pytest.approx(10.0)
    # a past quarter is the full-quarter y/y on the same span
    s["2026-07-01":"2026-09-30"] = 1100.0
    assert qtd_yoy(s, pd.Period("2026Q3"), ASOF) == pytest.approx(10.0)
    # fewer than 2 current observations
    assert np.isnan(qtd_yoy(s, pd.Period("2026Q4"), date(2026, 10, 2)))
    assert np.isnan(qtd_yoy(s.loc[:"2026-09-30"], pd.Period("2026Q4"), ASOF))
    # no observations one year earlier
    assert np.isnan(qtd_yoy(s.loc["2026-01-01":], pd.Period("2026Q4"), ASOF))


def test_qtd_yoy_leap_day():
    s = pd.Series(100.0, pd.date_range("2023-01-01", "2025-03-31", freq="D"))
    s["2024-01-01":"2024-12-31"] = 105.0
    s["2025-01-01":] = 110.25
    s["2024-02-29"] = 1e6  # dropped from both spans
    # current span ends on the leap day: it is dropped, the span is Jan 1 - Feb 28
    assert qtd_yoy(s, pd.Period("2024Q1"), date(2024, 3, 1)) == pytest.approx(5.0)
    # one year after a leap year: the earlier span (Jan 1 - Mar 1, 2024) drops Feb 29
    assert qtd_yoy(s, pd.Period("2025Q1"), date(2025, 3, 2)) == pytest.approx(5.0)


def test_qtd_yoy_is_nan_when_its_spans_cross_a_definition_break():
    brk = pd.Timestamp("2023-10-02")
    s = pd.Series(100.0, pd.bdate_range("2021-01-01", "2025-12-31"))  # 2023-10-01 is a Sunday
    s[brk:] = 120.0  # a 20% level step at the break
    far = date(2099, 1, 1)
    # year-ago span before the break, current span after it: two definitions
    for q in ("2023Q4", "2024Q1", "2024Q2", "2024Q3"):
        assert np.isnan(qtd_yoy(s, pd.Period(q), far, break_date=brk)), q
        assert qtd_yoy(s, pd.Period(q), far) == pytest.approx(20.0), q  # without the rule
    # both spans on one side of the break
    assert qtd_yoy(s, pd.Period("2023Q3"), far, break_date=brk) == pytest.approx(0.0)
    assert qtd_yoy(s, pd.Period("2024Q4"), far, break_date=brk) == pytest.approx(0.0)
    # a current span that itself crosses a mid-quarter break
    mid = pd.Timestamp("2023-11-15")
    s2 = pd.Series(100.0, s.index)
    s2[mid:] = 120.0
    assert np.isnan(qtd_yoy(s2, pd.Period("2023Q4"), far, break_date=mid))
    # quarter-to-date: both spans still end before the break, so they do not cross yet
    assert qtd_yoy(s2, pd.Period("2023Q4"), date(2023, 11, 1), break_date=mid) == pytest.approx(0.0)


def test_dts_defense_yoy_spanning_the_2023_taxonomy_change_is_nan():
    assert YOY_BREAKS == {"dts_defense": DTS_DEFENSE_BREAK}
    assert DTS_DEFENSE_BREAK == pd.Timestamp("2023-10-02")
    cfg = load_nowcast_config()
    store = _published(_world_store())
    panel = build_panel(cfg, _monthly(), _quarterly(), store, _hf(), ASOF)
    crossing = [pd.Period(q).start_time for q in ("2023Q4", "2024Q1", "2024Q2", "2024Q3")]
    assert panel.loc[crossing, "dts_defense"].isna().all()
    neighbours = [pd.Period(q).start_time for q in ("2023Q3", "2024Q4", "2026Q4")]
    assert panel.loc[neighbours, "dts_defense"].notna().all()
    # other DTS series carry no break
    for col in ("dts_federal_salaries", "dts_medicaid"):
        assert panel.loc[crossing, col].notna().all(), col


# --------------------------------------------------------------------------- panel fixtures


def _monthly(end="2026-10-01", seed=0) -> pd.DataFrame:
    idx = pd.date_range("2005-01-01", end, freq="MS")
    rng = np.random.default_rng(seed)
    levels = pd.DataFrame(
        {c: 100.0 + np.cumsum(rng.normal(0.2, 1.0, len(idx))) for c in MONTHLY_LEVELS}, index=idx
    )
    levels["trade_balance"] = -1.0  # forecast's BOP goods+services: must be overlaid away
    levels.index.name = "date"
    return prepare_gdp_inputs(levels)


def _quarterly() -> pd.DataFrame:
    idx = pd.date_range("2005-01-01", "2026-07-01", freq="QS")
    rng = np.random.default_rng(1)
    q = pd.DataFrame({c: rng.normal(2.0, 1.0, len(idx)) for c in TARGET_COLUMNS.values()}, index=idx)
    q["gdp_growth"] = 2.0
    q.index.name = "date"
    return q


def _rows(series, dates, values, lag_days) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame({
        "series": series,
        "date": dates.strftime("%Y-%m-%d"),
        "value": np.asarray(values, dtype=float),
        "available_from": (dates + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%d"),
        "first_seen": (dates + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%d"),
    })


def _world_store(end="2027-01-31") -> pd.DataFrame:
    """Every source's history through `end`, with conservative publication dates;
    values published on/after ASOF are included (the caller filters)."""
    rng = np.random.default_rng(2)
    fridays = pd.date_range("2015-01-02", end, freq="W-FRI")
    thursdays = pd.date_range("2015-01-01", end, freq="W-THU")
    bdays = pd.bdate_range("2015-01-01", end)
    months = pd.date_range("2015-01-01", end, freq="MS")
    walk = lambda n, base: base + np.cumsum(rng.normal(0, 1, n))  # noqa: E731
    parts = [_rows(f"eia_{s}", fridays, walk(len(fridays), 9000), 7)
             for s in ("gasoline_supplied", "crude_stocks", "total_stocks")]
    parts += [_rows(f"dts_{s}", bdays, rng.uniform(50, 150, len(bdays)), 1)
              for s in ("federal_salaries", "military_pay", "defense", "medicaid")]
    parts += [_rows(s, months, rng.normal(20, 5, len(months)), 17) for s in ("philly_capex", "empire_capex")]
    parts.append(_rows("mortgage_30y", thursdays, walk(len(thursdays), 6.0) / 10, 0))
    parts.append(_rows("full_goods_balance", months, walk(len(months), -90000), 66))
    parts.append(_rows("full_wholesale_inventories", months, walk(len(months), 900000), 40))
    parts.append(_rows("full_retail_inventories", months, walk(len(months), 700000), 40))
    for s, base in (("advance_goods_balance", -95000), ("advance_wholesale_inventories", 899000),
                    ("advance_retail_inventories", 699000), ("advance_exports", 170000),
                    ("advance_imports", 265000)):
        parts.append(_rows(s, months, walk(len(months), base), 27))
    return pd.concat(parts, ignore_index=True)


def _hf(end="2027-01-31") -> pd.DataFrame:
    idx = pd.date_range("2004-01-01", end, freq="D", name="date")
    rng = np.random.default_rng(3)
    return pd.DataFrame({c: 50 + np.cumsum(rng.normal(0, 0.1, len(idx))) for c in HF_COLUMNS}, index=idx)


def _published(store: pd.DataFrame, cutoff=ASOF) -> pd.DataFrame:
    """What SeriesStore.asof(cutoff) would return for this history."""
    out = store[store["available_from"] < pd.Timestamp(cutoff).strftime("%Y-%m-%d")]
    return out.sort_values("available_from").drop_duplicates(["series", "date"], keep="last")


# --------------------------------------------------------------------------- panel


def test_panel_never_uses_values_at_or_after_asof():
    cfg = load_nowcast_config()
    world, hf, monthly, quarterly = _world_store(), _hf(), _monthly(), _quarterly()
    clean = build_panel(cfg, monthly, quarterly, _published(world), hf[hf.index < "2026-11-15"], ASOF)

    # Inject future values everywhere: revisions of known observations published on the
    # cutoff day and later, new observations, HF rows dated on/after asof, months and a
    # GDP quarter that cannot have been published yet.
    known = _published(world)
    revisions = [known.assign(value=known["value"] * 1000 + 1e7, available_from=af, first_seen=af)
                 for af in ("2026-11-15", "2026-12-20")]
    dirty_store = pd.concat([world, *revisions], ignore_index=True)
    dirty_hf = hf.copy()
    dirty_hf.loc["2026-11-15":] = 1e7
    # (a reference month starting before asof can be out already, e.g. a preliminary
    # survey; one starting on/after asof cannot)
    dirty_monthly = pd.concat([monthly, _monthly(end="2027-01-01", seed=9).loc["2026-12-01":] * 1e5])
    dirty_quarterly = pd.concat([quarterly, pd.DataFrame(9e9, index=[CURRENT], columns=quarterly.columns)])

    dirty = build_panel(cfg, dirty_monthly, dirty_quarterly, dirty_store, dirty_hf, ASOF)
    pd.testing.assert_frame_equal(dirty, clean)

    # not vacuous: the current quarter has values from every kind of source
    cur = clean.loc[CURRENT]
    for col in ("eia_gasoline_supplied", "eia_crude_stocks", "dts_defense", "philly_capex",
                "mortgage_30y", "financial_conditions", "initial_claims", "dollar_index",
                "oil_price", "advance_goods_balance", "auto_sales", "personal_income"):
        assert np.isfinite(cur[col]), col
    assert clean.index[-1] == CURRENT
    assert cur[list(TARGET_COLUMNS.values())].isna().all()  # GDP for an unfinished quarter
    # the value is exactly the published-data computation
    eia = known[known["series"] == "eia_gasoline_supplied"]
    eia = pd.Series(eia["value"].to_numpy(), pd.to_datetime(eia["date"]))
    assert cur["eia_gasoline_supplied"] == pytest.approx(qtd_yoy(eia, pd.Period("2026Q4"), ASOF))
    # an observation published on asof-1 is used; one published on asof is not
    dts = known[known["series"] == "dts_defense"]
    assert dts["date"].max() == "2026-11-13"  # available_from 2026-11-14 < asof


def test_panel_contains_every_bridge_predictor():
    cfg = load_nowcast_config()
    monthly = _monthly()
    panel = build_panel(cfg, monthly, _quarterly(), _published(_world_store()), _hf(), ASOF)
    bridge = build_bridge_quarterly(monthly)
    for key, comp in COMPONENTS.items():
        for pred in comp["model"]["predictors"]:
            name = pred["name"]
            if name == "_ar1" or name in REPLACED_BRIDGE_PREDICTORS.get(key, set()):
                continue
            assert name in panel, (key, name)
            expected = bridge[BridgeModel._source_column(bridge, pred)].reindex(panel.index)
            pd.testing.assert_series_equal(panel[name], expected, check_names=False)
            assert panel[name].notna().sum() > 60, name
    for key, col in TARGET_COLUMNS.items():
        assert key in BRIDGE_ROWS and col in panel


def test_advance_overlay_replaces_forecast_trade_and_inventory_columns():
    cfg = load_nowcast_config()
    store = _published(_world_store())
    panel = build_panel(cfg, _monthly(), _quarterly(), store, _hf(), ASOF)

    def monthly(series):
        s = store[store["series"] == series]
        return pd.Series(s["value"].to_numpy(), pd.to_datetime(s["date"])).sort_index()

    bal = monthly("advance_goods_balance").resample("QS").mean()
    q3, q2 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-04-01")
    # Census basis (not the forecast's -1.0 BOP goods+services column), in $B
    assert panel.loc[q3, "advance_goods_balance"] == pytest.approx((bal[q3] - bal[q2]) / 1000)
    # the current quarter uses the advance months published so far (October, out Oct 28)
    assert panel.loc[CURRENT, "advance_goods_balance"] == pytest.approx(
        (monthly("advance_goods_balance")["2026-10-01"] - bal[q3]) / 1000)
    # inventories: the full report replaces the advance value once out; the stock
    # acceleration needs both stocks from the same reference month
    stocks = (monthly("full_wholesale_inventories").combine_first(monthly("advance_wholesale_inventories"))
              + monthly("full_retail_inventories").combine_first(monthly("advance_retail_inventories")))
    end = stocks.resample("QS").last()
    accel = end.diff().diff() / 1000
    assert panel.loc[q3, "advance_inventories"] == pytest.approx(accel[q3])
    assert panel.loc[CURRENT, "advance_inventories"] == pytest.approx(accel[CURRENT])


def test_rates_use_mean_level_change_and_capex_the_quarter_mean():
    cfg = load_nowcast_config()
    store, hf = _published(_world_store()), _hf()
    panel = build_panel(cfg, _monthly(), _quarterly(), store, hf[hf.index < "2026-11-15"], ASOF)
    nfci = hf["financial_conditions"]
    q3 = nfci["2026-07-01":"2026-09-30"].mean()
    assert panel.loc[CURRENT, "financial_conditions"] == pytest.approx(nfci["2026-10-01":"2026-11-14"].mean() - q3)
    assert panel.loc[pd.Timestamp("2026-07-01"), "financial_conditions"] == pytest.approx(
        q3 - nfci["2026-04-01":"2026-06-30"].mean())
    assert panel.loc[CURRENT, "oil_price"] == pytest.approx(qtd_yoy(hf["oil_wti"], pd.Period("2026Q4"), ASOF))
    capex = store[(store["series"] == "philly_capex") & store["date"].between("2026-10-01", "2026-12-31")]
    assert len(capex) == 1  # October only: November's (Nov 18) is not out yet
    assert panel.loc[CURRENT, "philly_capex"] == pytest.approx(capex["value"].mean())


def test_missing_source_features_are_nan():
    cfg = load_nowcast_config()
    store = _published(_world_store())
    no_dts = store[~store["series"].str.startswith("dts_")]
    panel = build_panel(cfg, _monthly(), _quarterly(), no_dts, _hf().drop(columns=["icsa"]), ASOF)
    for col in ("dts_federal_salaries", "dts_military_pay", "dts_defense", "dts_medicaid", "initial_claims"):
        assert col in panel and panel[col].isna().all(), col
    empty = build_panel(cfg, _monthly(), _quarterly(), pd.DataFrame(), pd.DataFrame(), ASOF)
    assert empty[["eia_gasoline_supplied", "advance_goods_balance", "advance_inventories"]].isna().all().all()
    assert empty["auto_sales"].notna().any()


def test_disabled_inputs_absent():
    cfg = load_nowcast_config()
    args = (_monthly(), _quarterly(), _published(_world_store()), _hf(), ASOF)
    panel = build_panel(cfg, *args)
    for name in ("advance_exports", "advance_imports", "tsa_throughput"):
        assert name not in panel
    sources = feature_sources(cfg)
    assert set(panel.columns) == set(sources) | set(TARGET_COLUMNS.values())
    assert sources["dts_defense"] == "dts" and sources["auto_sales"] == "bridge_monthly"
    assert sources["advance_inventories"] == "advance_inventories"

    rows = dict(cfg.rows)
    gov = rows["government"]
    rows["government"] = replace(gov, inputs=[replace(i, enabled=i.group != "dts") for i in gov.inputs])
    off = replace(cfg, rows=rows)
    panel_off = build_panel(off, *args)
    assert not [c for c in panel_off if c.startswith("dts_")]
    assert not [c for c in feature_sources(off) if c.startswith("dts_")]
    pd.testing.assert_frame_equal(panel_off, panel.drop(columns=[c for c in panel if c.startswith("dts_")]))


def test_panel_uses_latest_vintage_published_before_asof():
    cfg = load_nowcast_config()
    world = _world_store()
    gas = world[(world["series"] == "eia_gasoline_supplied") & (world["date"] == "2026-10-02")]
    early = gas.assign(value=gas["value"] + 500.0, available_from="2026-11-14", first_seen="2026-11-14")
    late = gas.assign(value=gas["value"] + 9e6, available_from="2026-11-15", first_seen="2026-11-15")
    store = pd.concat([world, early, late], ignore_index=True)
    panel = build_panel(cfg, _monthly(), _quarterly(), store, _hf(), ASOF)
    revised = _published(pd.concat([world, early], ignore_index=True))
    revised = revised[revised["series"] == "eia_gasoline_supplied"]
    s = pd.Series(revised["value"].to_numpy(), pd.to_datetime(revised["date"]))
    assert s["2026-10-02"] == pytest.approx(gas["value"].iloc[0] + 500.0)
    assert panel.loc[CURRENT, "eia_gasoline_supplied"] == pytest.approx(qtd_yoy(s, pd.Period("2026Q4"), ASOF))


def test_weekly_transforms_follow_r10():
    cfg = load_nowcast_config()
    store, hf = _published(_world_store()), _hf()
    panel = build_panel(cfg, _monthly(), _quarterly(), store, hf, ASOF)
    q4, q3 = pd.Period("2026Q4"), pd.Period("2026Q3")

    def stored(series):
        s = store[store["series"] == series]
        return pd.Series(s["value"].to_numpy(), pd.to_datetime(s["date"])).sort_index()

    def mean_change(s, q):
        prev = q - 1
        cur = s[q.start_time:min(q.end_time, pd.Timestamp(ASOF) - pd.Timedelta(days=1))]
        return cur.mean() - s[prev.start_time:prev.end_time].mean()

    # volumes and prices: quarter-to-date y/y (a past quarter: full-quarter y/y)
    for col, series in (("initial_claims", hf["icsa"]), ("dollar_index", hf["usd_broad"])):
        for q in (q4, q3):
            assert panel.loc[q.start_time, col] == pytest.approx(qtd_yoy(series, q, ASOF)), (col, q)
    # rates and petroleum stocks: quarter-to-date mean minus the previous quarter's mean
    for col in ("mortgage_30y", "eia_crude_stocks"):
        for q in (q4, q3):
            assert panel.loc[q.start_time, col] == pytest.approx(mean_change(stored(col), q)), (col, q)
    # yaml and code agree: every weekly/daily input is yoy or diff, per R10
    by_name = {s.name: s.transform for r in cfg.rows.values() for s in r.inputs}
    for name in ("initial_claims", "eia_gasoline_supplied", "dollar_index", "oil_price",
                 "dts_federal_salaries", "dts_military_pay", "dts_defense", "dts_medicaid"):
        assert by_name[name] == "yoy", name
    for name in ("mortgage_30y", "financial_conditions", "credit_spread", "yield_curve",
                 "eia_crude_stocks", "eia_total_stocks"):
        assert by_name[name] == "diff", name
    # any other weekly/daily transform is a config error
    rows = dict(cfg.rows)
    rows["pce_services"] = replace(rows["pce_services"], inputs=[
        replace(i, transform="level") if i.name == "initial_claims" else i for i in rows["pce_services"].inputs])
    with pytest.raises(ValueError, match="initial_claims"):
        build_panel(replace(cfg, rows=rows), _monthly(), _quarterly(), store, hf, ASOF)
