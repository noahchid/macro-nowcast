from datetime import date

import numpy as np
import pandas as pd
import pytest

from gdp.nowcast_hf import compute as compute_mod
from gdp.nowcast_hf import fit as fit_mod
from gdp.nowcast_hf.compute import NoBundleError, compute_nowcast, refresh_sources
from gdp.nowcast_hf.config import BRIDGE_ROWS, load_nowcast_config
from gdp.nowcast_hf.fit import fit_bundle
from gdp.nowcast_hf.store import SeriesStore
from shared.paths import DATA_PROC
from tests.gdp.test_nowcast_features import _hf, _monthly, _published, _quarterly, _world_store
from tests.gdp.test_nowcast_fit import ASOF, _first_release

FIRST = _first_release()
COVID = ["2020-01-01", "2020-04-01", "2020-07-01"]


def _inputs(cutoff, hide=None):
    """Fixture inputs; ``hide(store)`` -> boolean mask of store rows to remove."""
    store = _published(_world_store(), cutoff)
    if hide is not None:
        store = store[~hide(store)]
    return _monthly(), _quarterly(), store, _hf()


@pytest.fixture
def world(monkeypatch):
    state = {"hide": None}
    bundle = fit_bundle(ASOF, monthly=_monthly(), quarterly=_quarterly(),
                        store=_published(_world_store(), ASOF), hf=_hf(), cfg=load_nowcast_config(),
                        gate=None, first_release=FIRST, exclude_quarters=COVID)
    monkeypatch.setattr(compute_mod, "load_bundle", lambda: bundle)
    monkeypatch.setattr(compute_mod, "live_inputs", lambda d: _inputs(d, state["hide"]))
    monkeypatch.setattr(compute_mod, "first_release_targets", lambda d: FIRST)
    monkeypatch.setattr(compute_mod, "load_advance_release_dates", lambda: pd.Series(dtype="datetime64[ns]"))
    monkeypatch.setattr(compute_mod, "refresh_sources", lambda d, *, fetch, store=None: {})
    state["bundle"] = bundle
    return state


def test_compute_rows_sum_to_headline(world):
    out = compute_nowcast(ASOF, fetch=False)
    assert out.target_quarter == pd.Timestamp("2026-07-01")
    assert set(out.rows) == set(BRIDGE_ROWS)
    cfg = load_nowcast_config()
    assert out.headline.status == "complete"
    expected = sum(cfg.weights.get(k, 1.0) * out.rows[k].value for k in BRIDGE_ROWS)
    assert out.headline.value == pytest.approx(expected)
    assert out.ci is None
    assert out.stale_sources == {}
    some = next(r for r in out.rows.values() if r.inputs_used)
    assert some.last_obs and set(some.last_obs) <= set(some.inputs_used)


def test_compute_marks_stale_source_and_continues(world, monkeypatch):
    # DTS data ends a month before run day and its refresh failed; the run continues.
    world["hide"] = lambda s: s["series"].str.startswith("dts_") & (s["date"] > "2026-10-01")
    monkeypatch.setattr(compute_mod, "refresh_sources", lambda d, *, fetch, store=None: {
        "dts": "ModuleNotFoundError: No module named 'gdp.nowcast_hf.sources.dts'", "eia": None})
    out = compute_nowcast(ASOF, fetch=True)
    assert "refresh failed" in out.stale_sources["dts"]
    assert out.headline.status == "complete" and np.isfinite(out.headline.value)
    assert out.bundle_meta["source_errors"]["dts"].startswith("ModuleNotFoundError")


def test_stale_by_cadence_without_refresh_error(world):
    world["hide"] = lambda s: s["series"].str.startswith("eia_") & (s["date"] > "2026-10-20")
    out = compute_nowcast(ASOF, fetch=False)
    assert "days old" in out.stale_sources["eia"]
    assert "dts" not in out.stale_sources


def test_missing_fit_row_is_partial_and_named(world):
    world["bundle"].fits.pop("government")
    out = compute_nowcast(ASOF, fetch=False)
    assert out.headline.status == "partial" and out.headline.missing == ["government"]
    assert np.isnan(out.rows["government"].value)
    assert out.headline.value == pytest.approx(sum(out.headline.contributions.values()))


def test_fit_errors_are_in_bundle_meta(world):
    world["bundle"].data_signature["fit_errors"] = {"government": "ValueError: boom"}
    world["bundle"].fits.pop("government")
    out = compute_nowcast(ASOF, fetch=False)
    assert out.bundle_meta["fit_errors"] == {"government": "ValueError: boom"}


RANGE = {"half_width": {"1_7d": 0.4, "8_21d": 0.7, "22_45d": 1.0, "46_75d": 1.3, "over75d": 1.6}}


def test_ci_centred_on_headline_by_days_to_release(world, monkeypatch):
    world["bundle"].range_table = RANGE
    # Target 2026-Q3's advance print is 20 days after ASOF: the 8_21d half-width.
    monkeypatch.setattr(compute_mod, "load_advance_release_dates", lambda: pd.Series(
        [pd.Timestamp("2026-12-05")], index=pd.DatetimeIndex([pd.Timestamp("2026-07-01")])))
    out = compute_nowcast(ASOF, fetch=False)
    assert out.ci == pytest.approx((out.headline.value - 0.7, out.headline.value + 0.7))
    monkeypatch.setattr(compute_mod, "load_advance_release_dates", lambda: pd.Series(
        [pd.Timestamp("2026-11-20")], index=pd.DatetimeIndex([pd.Timestamp("2026-07-01")])))
    assert compute_nowcast(ASOF, fetch=False).ci == pytest.approx((out.headline.value - 0.4, out.headline.value + 0.4))


def test_days_to_release_estimated_when_release_date_unknown():
    q = pd.Timestamp("2026-10-01")
    assert compute_mod.days_to_release(date(2026, 11, 15), q, None) == 76  # 2026-12-31 + 30d = 2027-01-30
    known = pd.Series([pd.Timestamp("2027-01-28")], index=pd.DatetimeIndex([q]))
    assert compute_mod.days_to_release(date(2026, 11, 15), q, known) == 74
    past = pd.Series([pd.Timestamp("2026-11-01")], index=pd.DatetimeIndex([q]))  # stale: fall back to the estimate
    assert compute_mod.days_to_release(date(2026, 11, 15), q, past) == 76


def test_row_forecast_on_quarter_day_one(world, monkeypatch):
    # 2026-Q3 was printed before the new quarter began: target 2026-Q4, no Q4 observations.
    first = _first_release(q3_release="2026-09-25")
    monkeypatch.setattr(compute_mod, "first_release_targets", lambda d: first)
    # Government's inputs are unpublished for the previous quarter too (as federal
    # expenditures are until the GDP release), so nothing can be carried for that row.
    def inputs(d):
        monthly, quarterly, store, hf = _inputs(d)
        monthly = monthly.copy()
        gov = [c for c in monthly if c.startswith(("gov_employment", "federal_expenditures"))]
        monthly.loc[monthly.index >= "2026-07-01", gov] = np.nan
        return monthly, quarterly, store, hf

    monkeypatch.setattr(compute_mod, "live_inputs", inputs)
    out = compute_nowcast(date(2026, 10, 1), fetch=False)
    assert out.target_quarter == pd.Timestamp("2026-10-01")
    assert out.headline.status == "complete" and np.isfinite(out.headline.value)
    assert all(np.isfinite(r.value) for r in out.rows.values())
    gov, fit = out.rows["government"], world["bundle"].fits["government"]
    assert gov.kind_used == "ar_only" and gov.coefs == fit.fallback
    assert set(gov.features) == {"_ar1"} and gov.inputs_used == []
    assert gov.value == pytest.approx(fit.fallback["const"] + fit.fallback["_ar1"] * gov.features["_ar1"])
    assert out.rows["pce_goods"].kind_used == "main"


def test_no_bundle_raises_clear_error(monkeypatch):
    monkeypatch.setattr(compute_mod, "load_bundle", lambda: None)
    with pytest.raises(NoBundleError, match="ensure_bundle"):
        compute_nowcast(ASOF, fetch=False)


def test_compute_reads_forecast_files_read_only(world, monkeypatch):
    names = ("gdp_monthly.csv", "gdp_quarterly.csv", "gdp_daily_hf.parquet", "gdp_models.pkl")
    paths = [DATA_PROC / n for n in names if (DATA_PROC / n).exists()]
    before = {p: p.stat().st_mtime_ns for p in paths}
    monkeypatch.setattr(compute_mod, "live_inputs", fit_mod.live_inputs)  # the real file-reading loaders
    try:
        compute_nowcast(ASOF, fetch=False)
    except Exception:  # real files vs a fixture bundle may disagree; only the mtimes matter
        pass
    assert {p: p.stat().st_mtime_ns for p in paths} == before


def test_refresh_sources_contains_every_failure(tmp_path, monkeypatch):
    from gdp.nowcast_hf.sources import eia

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(eia, "refresh_eia", boom)
    errors = refresh_sources(ASOF, fetch=False, store=SeriesStore(tmp_path))
    assert set(errors) == {"dts", "eia", "tsa", "census_advance", "fred_inputs"}
    assert errors["eia"] == "RuntimeError: down"
    assert errors["tsa"] is None and errors["census_advance"] is None
    assert errors["dts"] is None or "dts" in errors["dts"]  # no DTS module yet: an error string
    assert not list(tmp_path.rglob("*"))  # fetch=False writes nothing


def test_refresh_sources_stops_at_the_overall_budget(tmp_path, monkeypatch):
    """One 240 s deadline for all refreshes (fake clock): each refresher gets the time left
    (capped at its own default), and sources not started in time are skipped, not raised."""
    from gdp.nowcast_hf.sources import census_advance, dts, eia, fred_inputs, tsa

    clock = {"t": 0.0}
    seen = {}

    def fake(key, cost, *, with_budget=True):
        def refresh(store, run_date, *, fetch=True, budget_s=None):
            seen[key] = budget_s
            clock["t"] += cost
            return None

        def refresh_no_budget(store, run_date, *, fetch=True):
            seen[key] = "no budget"
            clock["t"] += cost
            return None
        return refresh if with_budget else refresh_no_budget

    monkeypatch.setattr(dts, "refresh_dts", lambda store, run_date, *, fetch=True, budget_s=90.0:
                        seen.__setitem__("dts", budget_s) or clock.__setitem__("t", clock["t"] + 100.0))
    monkeypatch.setattr(eia, "refresh_eia", fake("eia", 100.0, with_budget=False))
    monkeypatch.setattr(tsa, "refresh_tsa", fake("tsa", 50.0))
    monkeypatch.setattr(census_advance, "refresh_advance", fake("census_advance", 1.0))
    monkeypatch.setattr(fred_inputs, "refresh_fred_inputs", fake("fred_inputs", 1.0))
    errors = refresh_sources(ASOF, fetch=True, store=SeriesStore(tmp_path), clock=lambda: clock["t"])
    assert seen == {"dts": 90.0, "eia": "no budget", "tsa": 40.0}  # dts capped at its own 90 s
    assert errors == {"dts": None, "eia": None, "tsa": None,
                      "census_advance": compute_mod.SKIPPED, "fred_inputs": compute_mod.SKIPPED}
    assert compute_mod.SKIPPED == "skipped: refresh budget spent"
    assert compute_mod.REFRESH_BUDGET_S == 240.0
    # A skipped source is stale like any failed refresh.
    stale = compute_mod._stale_sources([_spec("x", "fred_inputs", "mortgage_30y", "weekly")], RUN,
                                       errors, {"mortgage_30y": TODAY}, {}, {})
    assert stale == {"fred_inputs": "refresh failed: skipped: refresh budget spent"}


def _spec(name, source, series, frequency, display=None):
    from types import SimpleNamespace
    return SimpleNamespace(name=name, source=source, series=series, frequency=frequency,
                           display=display or name)


RUN = date(2026, 11, 15)
TODAY = pd.Timestamp(RUN)


def _ago(n):
    return TODAY - pd.Timedelta(days=n)


def test_staleness_thresholds():
    stale = compute_mod._stale_sources
    eia = _spec("e", "eia", "eia_x", "weekly")
    for n, flagged in ((14, False), (15, True)):
        assert bool(stale([eia], RUN, {}, {"eia_x": _ago(n)}, {}, {})) is flagged
    claims = _spec("c", "forecast_hf", "ICSA", "weekly")
    for n, flagged in ((14, False), (15, True)):
        assert bool(stale([claims], RUN, {}, {}, {}, {"c": _ago(n)})) is flagged
    oil = _spec("m", "forecast_hf", "DCOILWTICO", "daily")
    for n, flagged in ((10, False), (11, True)):
        assert bool(stale([oil], RUN, {}, {}, {}, {"m": _ago(n)})) is flagged
    # Advance: judged by publication date; the reference month (~70 days back) is irrelevant.
    adv = _spec("a", "census_advance", "trade_balance_change", "monthly")
    for n, flagged in ((39, False), (40, False), (41, True)):
        out = stale([adv], RUN, {}, {"advance_goods_balance": _ago(70)}, {"advance_goods_balance": _ago(n)}, {})
        assert bool(out) is flagged
    # DTS: 5 business days inside, 6 outside.
    dts = _spec("d", "dts", "dts_x", "daily")
    assert stale([dts], RUN, {}, {"dts_x": pd.Timestamp("2026-11-09")}, {}, {}) == {}
    assert "business days" in stale([dts], RUN, {}, {"dts_x": pd.Timestamp("2026-11-06")}, {}, {})["dts"]


def test_dead_series_flags_group_despite_fresh_siblings():
    specs = [_spec("oil", "forecast_hf", "DCOILWTICO", "daily", "oil price"),
             _spec("usd", "forecast_hf", "DTWEXBGS", "daily", "dollar index"),
             _spec("nfci", "forecast_hf", "NFCI", "weekly", "financial conditions")]
    hf_obs = {"oil": pd.Timestamp("2026-10-01"), "usd": _ago(1), "nfci": _ago(9)}
    out = compute_mod._stale_sources(specs, RUN, {}, {}, {}, hf_obs)
    assert list(out) == ["markets"]
    assert out["markets"] == "oil price last observation 2026-10-01 (45 days old)"


def test_eia_group_one_lagging_series():
    specs = [_spec("g", "eia", "eia_g", "weekly", "gasoline supplied"),
             _spec("c", "eia", "eia_c", "weekly", "crude stocks")]
    store_obs = {"eia_g": _ago(6), "eia_c": _ago(20)}
    out = compute_mod._stale_sources(specs, RUN, {}, store_obs, {}, {})
    assert list(out) == ["eia"] and "crude stocks" in out["eia"] and "gasoline" not in out["eia"]


def test_unknown_source_never_raises(world, monkeypatch):
    # An enabled source with no rule (tsa) or an unknown frequency is never stale on age.
    tsa = _spec("t", "tsa", "tsa_throughput", "daily")
    assert "days old" in compute_mod._stale_sources([tsa], RUN, {}, {"tsa_throughput": _ago(30)}, {}, {})["tsa"]
    odd = _spec("o", "mystery", "x", "quarterly")
    assert compute_mod._stale_sources([odd], RUN, {}, {"x": _ago(999)}, {}, {}) == {}
    # And a failure inside the check is contained: compute_nowcast still returns.
    def boom(*a, **k):
        raise RuntimeError("bad")
    monkeypatch.setattr(compute_mod, "_stale_sources", boom)
    out = compute_nowcast(ASOF, fetch=False)
    assert out.stale_sources == {"staleness_check": "RuntimeError: bad"}
    assert np.isfinite(out.headline.value)


def test_derived_bridge_input_last_obs_comes_from_its_monthly_column(world):
    # real_pce_qoq_saar is built from real_pce_monthly; attribution needs its last observation.
    out = compute_nowcast(ASOF, fetch=False)
    goods = out.rows["pce_goods"]
    assert "real_pce_qoq_saar" in goods.inputs_used
    monthly = compute_mod.live_inputs(ASOF)[0]
    expected = monthly["real_pce_monthly"].dropna()
    expected = expected[expected.index < pd.Timestamp(ASOF)].index.max().date().isoformat()
    assert goods.last_obs["real_pce_qoq_saar"] == expected
