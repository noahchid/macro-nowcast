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


def test_ci_centred_on_headline_when_range_table_present(world):
    world["bundle"].range_table = {"half_width": 1.2}
    out = compute_nowcast(ASOF, fetch=False)
    assert out.ci == pytest.approx((out.headline.value - 1.2, out.headline.value + 1.2))


def test_row_forecast_on_quarter_day_one(world, monkeypatch):
    # 2026-Q3 was printed before the new quarter began: target 2026-Q4, no Q4 observations.
    first = _first_release(q3_release="2026-09-25")
    monkeypatch.setattr(compute_mod, "first_release_targets", lambda d: first)
    out = compute_nowcast(date(2026, 10, 1), fetch=False)
    assert out.target_quarter == pd.Timestamp("2026-10-01")
    assert out.headline.status == "complete" and np.isfinite(out.headline.value)
    assert all(np.isfinite(r.value) for r in out.rows.values())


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


def test_staleness_thresholds():
    from types import SimpleNamespace as NS

    run = date(2026, 11, 15)
    today = pd.Timestamp(run)
    ago = lambda n: today - pd.Timedelta(days=n)  # noqa: E731
    stale = compute_mod._stale_sources

    def check(spec, inside, outside, **kw):
        names = {spec.name: ago(inside)}
        assert stale([spec], run, {}, *kw["mk"](inside), names if kw.get("hf") else {}) == {}
        names = {spec.name: ago(outside)}
        assert len(stale([spec], run, {}, *kw["mk"](outside), names if kw.get("hf") else {})) == 1

    eia = NS(name="e", source="eia", series="eia_x")
    check(eia, 14, 15, mk=lambda n: ({"eia_x": ago(n)}, {}))
    claims = NS(name="c", source="forecast_hf", series="ICSA")
    check(claims, 14, 15, mk=lambda n: ({}, {}), hf=True)
    markets = NS(name="m", source="forecast_hf", series="DCOILWTICO")
    check(markets, 10, 11, mk=lambda n: ({}, {}), hf=True)
    # Advance: judged by publication date; the reference month (~70 days back) is irrelevant.
    adv = NS(name="a", source="census_advance", series="trade_balance_change")
    mk = lambda n: ({"advance_goods_balance": ago(70)}, {"advance_goods_balance": ago(n)})  # noqa: E731
    check(adv, 39, 41, mk=mk)
    assert compute_mod._stale_sources([adv], run, {}, *mk(40), {}) == {}  # exactly 40 days: fresh
    # DTS: 5 business days inside, 6 outside (2026-11-09 Mon .. 2026-11-13 Fri window).
    dts = NS(name="d", source="dts", series="dts_x")
    assert stale([dts], run, {}, {"dts_x": pd.Timestamp("2026-11-09")}, {}, {}) == {}
    assert "business days" in stale([dts], run, {}, {"dts_x": pd.Timestamp("2026-11-06")}, {}, {})["dts"]
