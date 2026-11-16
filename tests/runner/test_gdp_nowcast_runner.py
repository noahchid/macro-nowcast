"""The weekly-data GDP nowcast in the daily run, the refit and the workflow (Task 18).

The nowcast is wired beside the forecast: it adds ``nowcast``/``nowcast_view`` to the GDP
result (Layout A) and never fails the run or touches the forecast result.
"""
import copy
from datetime import date

import pandas as pd
import pytest
import yaml

import gdp.nowcast_hf.attribution as att
import gdp.nowcast_hf.compute as compute_mod
import gdp.nowcast_hf.fit as fit_mod
import gdp.nowcast_hf.publish as publish_mod
from gdp.nowcast_hf.config import load_nowcast_config
from runner import daily, refit
from runner.email_render import _gdp_card, _gdp_forecast_card
from shared.paths import ROOT
from tests.shared.test_email_gdp_nowcast import FALLBACK_GOLDEN, _output, _rows, forecast_res

# Fixed run date, never the wall clock: ``_run_gdp_nowcast`` persists only when the run date
# is the real today, so a suite straddling midnight (import-time TODAY != test-time today)
# used to fail ``test_success_renders_layout_a`` depending on when the suite was started.
FIXED_DAY = date(2026, 11, 16)
TODAY = pd.Timestamp(FIXED_DAY)


class _FrozenDate(date):
    @classmethod
    def today(cls):
        return FIXED_DAY


@pytest.fixture(autouse=True)
def _frozen_clock(monkeypatch):
    monkeypatch.setattr(daily, "date", _FrozenDate)
NOWCAST_PATHS = (
    "data/processed/gdp_nowcast/series/",
    "data/processed/gdp_nowcast/target_cache/",
    "data/processed/gdp_nowcast_history.csv",
    "data/processed/gdp_nowcast_attribution_state.json",
)


@pytest.fixture
def wired(monkeypatch):
    """Stub compute (a fixed synthetic output) and record every write the runner makes."""
    calls = {"compute": [], "publish": 0, "save_state": 0}
    yesterday = att.build_state(_output(_rows(False), day=date(2026, 11, 12)), load_nowcast_config())

    def compute(run_date, *, fetch=True, first_release=None):
        calls["compute"].append(fetch)
        return _output(_rows(True), day=run_date)

    monkeypatch.setattr(compute_mod, "compute_nowcast", compute)
    monkeypatch.setattr(att, "load_previous_state", lambda before, path=None: yesterday)
    monkeypatch.setattr(fit_mod, "load_gate", lambda path=None: {"eia_stocks": {"keep": True}})
    monkeypatch.setattr(publish_mod, "publish", lambda output, **kw: calls.__setitem__("publish", calls["publish"] + 1))
    monkeypatch.setattr(att, "save_state", lambda state, *a, **kw: calls.__setitem__("save_state", calls["save_state"] + 1))
    return calls


def _gdp():
    res = forecast_res()
    res["result"].ensemble_audit = {"effective_weights": {"bridge": 0.24, "factor": 0.28, "kalman": 0.48}}
    return res


def test_success_renders_layout_a(wired):
    results, errors = {"gdp": _gdp()}, {}
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    assert errors == {}
    gdp = results["gdp"]
    now = gdp["nowcast"]
    assert set(now) == {"value", "change", "ci", "status", "missing", "target_quarter"}
    assert now["target_quarter"] == "2026-Q4" and now["status"] == "complete"
    assert now["ci"] == (0.41, 3.24)
    assert now["change"] == pytest.approx(gdp["nowcast_view"]["headline_change"])
    html = _gdp_card(gdp)
    assert "Nowcast · data so far" in html
    assert "Forecast 2.4% blends bridge 24% · factor 28% · Kalman 48%" in html  # R16 forecast passed
    assert wired == {"compute": [True], "publish": 1, "save_state": 1}


def test_runner_nowcast_failure_keeps_forecast_card(monkeypatch):
    def boom(run_date, *, fetch=True, first_release=None):
        raise RuntimeError("EIA file 404 and the bundle is gone")

    monkeypatch.setattr(compute_mod, "compute_nowcast", boom)
    results, errors = {"gdp": _gdp()}, {}
    before = copy.deepcopy({k: v for k, v in results["gdp"].items() if k != "result"})
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    gdp = results["gdp"]
    assert errors == {}
    assert gdp["warnings"] == ["GDP nowcast unavailable today"]
    assert "nowcast" not in gdp and "nowcast_view" not in gdp
    assert {k: v for k, v in gdp.items() if k not in ("result", "warnings")} == \
        {k: v for k, v in before.items() if k != "warnings"}
    # The card is today's forecast card, byte for byte.
    assert _gdp_card(gdp) == _gdp_forecast_card(gdp) == FALLBACK_GOLDEN.read_text()


def test_failure_without_gdp_is_its_own_error(monkeypatch):
    monkeypatch.setattr(compute_mod, "compute_nowcast",
                        lambda run_date, **kw: (_ for _ in ()).throw(compute_mod.NoBundleError("none")))
    results, errors = {}, {}
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    assert results == {} and errors == {"gdp_nowcast": "GDP nowcast unavailable today"}


def test_without_gdp_result_view_is_kept_apart(wired):
    results, errors = {}, {}
    daily._run_gdp_nowcast(False, None, TODAY, results, errors)
    assert errors == {} and "gdp" not in results
    assert results["gdp_nowcast"]["nowcast_view"]["footer"]["rows_sum"] is None  # no forecast
    assert results["gdp_nowcast"]["nowcast"]["value"] == pytest.approx(
        results["gdp_nowcast"]["nowcast_view"]["headline"])


def test_no_fetch_writes_nothing(wired):
    results, errors = {"gdp": _gdp()}, {}
    daily._run_gdp_nowcast(False, None, TODAY, results, errors)
    assert "nowcast_view" in results["gdp"]
    assert wired == {"compute": [False], "publish": 0, "save_state": 0}


def test_past_dated_run_neither_fetches_nor_writes(wired):
    results, errors = {"gdp": _gdp()}, {}
    daily._run_gdp_nowcast(True, "2026-11-13", pd.Timestamp("2026-11-13"), results, errors)
    assert "nowcast_view" in results["gdp"]
    assert wired == {"compute": [False], "publish": 0, "save_state": 0}


def test_write_failure_keeps_card(wired, monkeypatch):
    monkeypatch.setattr(publish_mod, "publish", lambda output, **kw: (_ for _ in ()).throw(OSError("disk")))
    results, errors = {"gdp": _gdp()}, {}
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    assert errors == {} and "nowcast_view" in results["gdp"]
    assert "GDP nowcast unavailable today" not in results["gdp"]["warnings"]


# --------------------------------------------------------------------------- workflow


def _blocks():
    steps = {s.get("name"): s for s in
             yaml.safe_load((ROOT / ".github/workflows/daily.yml").read_text())["jobs"]["nowcast"]["steps"]}
    return [steps["Restore committed calibration evidence over cached copies"]["run"],
            steps["Commit signals and nowcast history"]["run"]]


def test_workflow_force_adds_nowcast_paths_in_both_blocks():
    for block in _blocks():
        loop = next(line for line in block.splitlines() if "gdp_nowcast_history.csv" in line)
        for path in NOWCAST_PATHS:
            assert path in loop, path
        after = block[block.index(loop):]
        assert after.splitlines()[1].strip() == 'if [ -e "$path" ]; then git add -f "$path"; fi'
        # Raw snapshots stay in the actions cache only.
        assert "git add -f data/processed/gdp_nowcast/ " not in block
        assert "gdp_nowcast/snapshots/;" not in block and "snapshots/ " not in loop


# --------------------------------------------------------------------------- refit


class _FakeGDP:
    REFIT_CADENCE = "quarterly"

    def __init__(self, order):
        self.order = order

    def refit(self, refresh=True, macro_df=None, force=False):
        self.order.append("gdp_refit")


def test_refit_nowcast_step_contained(monkeypatch):
    order = []
    monkeypatch.setattr(refit, "_interfaces", lambda: {"gdp": _FakeGDP(order)})
    import shared.fred
    monkeypatch.setattr(shared.fred, "fetch_for_systems", lambda systems: {})
    monkeypatch.setattr(refit, "_cold_start_backfill", lambda store, today: order.append("backfill"))

    def refresh_cache():
        order.append("target_cache")
        raise ConnectionError("ALFRED down")

    def ensure(asof, *, force=False):
        order.append(("ensure_bundle", force))
        raise RuntimeError("fit exploded")

    monkeypatch.setattr(fit_mod, "refresh_target_cache", refresh_cache)
    monkeypatch.setattr(fit_mod, "ensure_bundle", ensure)
    out = refit.main(refresh=True, systems=["gdp"], force=True)
    assert out["errors"] == {} and out["required_failures"] == []
    assert "RuntimeError: fit exploded" in out["gdp_nowcast_error"]
    # After the GDP refit; a target-cache failure still lets the bundle step run.
    assert order == ["gdp_refit", "backfill", "target_cache", ("ensure_bundle", True)]


def test_refit_without_refresh_only_ensures_bundle(monkeypatch):
    order = []
    monkeypatch.setattr(refit, "_interfaces", lambda: {"gdp": _FakeGDP(order)})
    monkeypatch.setattr(refit, "_cold_start_backfill", lambda store, today: order.append("backfill"))
    monkeypatch.setattr(fit_mod, "refresh_target_cache", lambda: order.append("target_cache"))
    monkeypatch.setattr(fit_mod, "ensure_bundle", lambda asof, *, force=False: order.append("ensure")
                        or type("B", (), {"train_end": pd.Timestamp("2026-07-01"), "fitted_at": "x"})())
    out = refit.main(refresh=False, systems=["gdp"])
    assert out["gdp_nowcast_error"] is None
    assert order == ["gdp_refit", "ensure"]


def test_refit_skips_nowcast_without_gdp(monkeypatch):
    import runner.refit_policy as policy

    monkeypatch.setattr(refit, "_interfaces", lambda: {"gdp": _FakeGDP([]), "labor": _FakeGDP([])})
    monkeypatch.setattr(policy, "assess_refit", lambda *a, **k: {"due": False, "reasons": ["not due"]})
    monkeypatch.setattr(policy, "prepare_monthly_cache", lambda *a, **k: None)
    monkeypatch.setattr(refit, "_refit_gdp_nowcast", lambda *a, **k: pytest.fail("ran"))
    assert refit.main(refresh=False, systems=["labor"])["gdp_nowcast_error"] is None


def test_cold_start_backfill_degrades_without_pdftotext(tmp_path, monkeypatch, capsys):
    import gdp.nowcast_hf.sources.census_advance as ca
    import gdp.nowcast_hf.sources.dts as dts
    from gdp.nowcast_hf.store import SeriesStore

    seen = {}
    monkeypatch.setattr(dts, "backfill_dts", lambda store, end=None: (_ for _ in ()).throw(TimeoutError("api")))

    def history(pdf_dir, alfred_frames, *, get=None, pdfs=True):
        seen["pdfs"] = pdfs
        return pd.DataFrame({"series": ["advance_goods_balance"], "date": ["2018-01-01"],
                             "value": [-70000.0], "available_from": ["2018-02-28"]})

    monkeypatch.setattr(ca, "build_advance_history", history)
    store = SeriesStore(tmp_path)
    refit._cold_start_backfill(store, date(2026, 11, 15), which=lambda name: None)
    out = capsys.readouterr().out
    assert "DTS backfill failed" in out  # contained
    assert seen["pdfs"] is False and "pdftotext not found" in out
    stored = pd.read_csv(tmp_path / "series" / "census_advance.csv")
    assert stored["first_seen"].tolist() == ["2018-02-28"]
    # A warm store is left alone.
    monkeypatch.setattr(ca, "build_advance_history", lambda *a, **k: pytest.fail("refetched"))
    (tmp_path / "series" / "dts.csv").write_text("series,date,value,available_from,first_seen\n")
    refit._cold_start_backfill(store, date(2026, 11, 15), which=lambda name: None)


def test_malformed_view_is_reported_and_dropped(wired, monkeypatch):
    """A view the nowcast block cannot render is a nowcast failure in the runner: the reader
    gets the notice and the card is the forecast card (the card's own fallback stays too)."""
    real = att.build_view
    monkeypatch.setattr(att, "build_view",  # a view with every field but its footer
                        lambda *a, **k: {key: v for key, v in real(*a, **k).items() if key != "footer"})
    results, errors = {"gdp": _gdp()}, {}
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    gdp = results["gdp"]
    assert errors == {} and gdp["warnings"] == ["GDP nowcast unavailable today"]
    assert "nowcast" not in gdp and "nowcast_view" not in gdp
    assert wired["publish"] == 0 and wired["save_state"] == 0  # nothing persisted for a bad view
    assert _gdp_card(gdp) == _gdp_forecast_card(gdp) == FALLBACK_GOLDEN.read_text()
    # The card still falls back by itself if handed a malformed view.
    assert _gdp_card({**gdp, "nowcast_view": {"rows": "not a list"}, "nowcast": {"value": 1.0}}) \
        == FALLBACK_GOLDEN.read_text()


def test_nowcast_system_exit_is_contained(monkeypatch):
    def exits(run_date, *, fetch=True, first_release=None):
        raise SystemExit("gdp_monthly.csv missing")

    monkeypatch.setattr(compute_mod, "compute_nowcast", exits)
    results, errors = {"gdp": _gdp()}, {}
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    assert errors == {} and results["gdp"]["warnings"] == ["GDP nowcast unavailable today"]
    assert "nowcast_view" not in results["gdp"]
    results, errors = {}, {}
    daily._run_gdp_nowcast(True, None, TODAY, results, errors)
    assert errors == {"gdp_nowcast": "GDP nowcast unavailable today"}


def test_refit_nowcast_system_exit_is_contained(monkeypatch):
    monkeypatch.setattr(fit_mod, "ensure_bundle",
                        lambda asof, *, force=False: (_ for _ in ()).throw(SystemExit("no inputs")))
    assert refit._refit_gdp_nowcast(False) == "SystemExit: no inputs"
