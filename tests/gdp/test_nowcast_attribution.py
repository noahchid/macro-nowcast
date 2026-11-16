import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from gdp.nowcast_hf import attribution as attr
from gdp.nowcast_hf.compute import NowcastOutput, RowOut
from gdp.nowcast_hf.config import enabled_inputs, load_nowcast_config
from gdp.nowcast_hf.headline import headline

CFG = load_nowcast_config()
GATE = {"eia_stocks": {"keep": True}, "mortgage": {"keep": False}, "markets": {"keep": False},
        "claims": {"keep": False}, "eia_gasoline": {"keep": False}, "dts": {"keep": False}}
Q4 = pd.Timestamp("2026-10-01")


def _row(features: dict, coefs: dict, last_obs: dict | None = None, kind="main") -> RowOut:
    """A row whose value is exactly const + sum(coef * feature)."""
    value = coefs["const"] + sum(coefs[n] * features[n] for n in coefs if n != "const")
    used = [n for n in features if not n.startswith("_ar")]
    return RowOut(float(value), dict(features), dict(coefs), used, dict(last_obs or {}), kind)


def _na_row() -> RowOut:
    return RowOut(float("nan"), {}, {}, [], {}, "")


def _base_rows() -> dict[str, RowOut]:
    """Main-kind rows on each row's kept inputs (the deployed gate keeps eia_stocks only)."""
    kept = {}
    for key, spec in enabled_inputs(CFG, GATE):
        kept.setdefault(key, []).append(spec.name)
    rows = {}
    for i, (key, names) in enumerate(kept.items()):
        feats = {n: 1.0 + 0.1 * j + i for j, n in enumerate(names)}
        feats["_ar1"] = 2.0
        coefs = {"const": 0.5, **{n: 0.2 + 0.05 * j for j, n in enumerate(names)}, "_ar1": 0.3}
        rows[key] = _row(feats, coefs, {n: "2026-10-01" for n in names})
    return rows


def _output(rows: dict[str, RowOut], day=date(2026, 11, 13), quarter=Q4, stale=None, ci=(0.5, 3.0)) -> NowcastOutput:
    head = headline({k: r.value for k, r in rows.items()}, CFG)
    return NowcastOutput(day, quarter, rows, head, ci, dict(stale or {}), {})


def _bump(row: RowOut, name: str, delta: float, last_obs: str | None = None) -> RowOut:
    feats = dict(row.features)
    feats[name] += delta
    obs = dict(row.last_obs)
    if last_obs is not None:
        obs[name] = last_obs
    return _row(feats, row.coefs, obs, row.kind_used)


def _pair(today_rows, yesterday_rows, **kw):
    t, y = _output(today_rows, **kw), _output(yesterday_rows, day=date(2026, 11, 12), **kw)
    return t, attr.attribute(attr.build_state(t, CFG), attr.build_state(y, CFG), CFG)


def _row_sum(r: dict) -> float:
    return sum(r["sources"].values()) + r["revisions"] + r["model_update"]


# --------------------------------------------------------------------------- exactness


def test_rows_sum_to_headline_change():
    rng = np.random.default_rng(7)
    for _ in range(300):
        base = _base_rows()
        yesterday, today = {}, {}
        for key, row in base.items():
            names = [n for n in row.coefs if n != "const"]
            fy = {n: float(rng.normal(0, 3)) for n in names}
            ft = {n: v + (float(rng.normal(0, 1)) if rng.random() < 0.6 else 0.0) for n, v in fy.items()}
            cy = {n: float(rng.normal(0, 1)) for n in row.coefs}
            ct = dict(cy)
            if rng.random() < 0.15:  # refit
                ct = {n: v + float(rng.normal(0, 0.1)) for n, v in cy.items()}
            obs_y = {n: "2026-10-01" for n in names if not n.startswith("_ar")}
            obs_t = {n: ("2026-11-01" if rng.random() < 0.4 else d) for n, d in obs_y.items()}
            ky, kt = "main", "main"
            if rng.random() < 0.1:  # R11 kind switch: today on constant + AR only
                kt, ft, ct = "ar_only", {"_ar1": ft["_ar1"]}, {"const": ct["const"], "_ar1": ct["_ar1"]}
            yesterday[key] = _row(fy, cy, obs_y, ky)
            today[key] = _row(ft, ct, obs_t, kt)
            if rng.random() < 0.05:
                (yesterday if rng.random() < 0.5 else today)[key] = _na_row()
        t, a = _pair(today, yesterday)
        assert a["status"] == "ok"
        for r in a["rows"].values():
            if r["total"] is not None:
                assert abs(_row_sum(r) - r["total"]) <= 1e-12
        totals = sum(r["total"] for r in a["rows"].values() if r["total"] is not None)
        y_head = headline({k: r.value for k, r in yesterday.items()}, CFG).value
        if np.isfinite(t.headline.value) and np.isfinite(y_head):
            assert a["headline_change"] == pytest.approx(t.headline.value - y_head, abs=1e-12)
            assert abs(totals + a["unavailable_change"] - a["headline_change"]) <= 1e-12
            view = attr.build_view(t, a, CFG, GATE, None)
            td = view["today"]
            pieces = (sum(x["amount"] for x in td["releases"]) + (td["revisions"] or 0) + (td["model_update"] or 0)
                      + (td["rows_unavailable"] or 0))
            assert td["headline_change"] == pytest.approx(a["headline_change"], abs=1e-12)
            # Only the hide rule (|x| < 0.005 per shown term) separates the shown terms from the total.
            assert abs(pieces - td["headline_change"]) < 0.005 * (len(td["releases"]) + 3) + 1e-12


def test_contribution_rows_count_at_weight_one():
    y = _base_rows()
    t = dict(y)
    t["inventories"] = _bump(y["inventories"], "advance_inventories", 1.0, "2026-11-01")
    t["pce_services"] = _bump(y["pce_services"], "nonfarm_payrolls", 1.0, "2026-11-01")
    _, a = _pair(t, y)
    assert a["rows"]["inventories"]["total"] == pytest.approx(y["inventories"].coefs["advance_inventories"])
    assert a["rows"]["pce_services"]["total"] == pytest.approx(0.45 * y["pce_services"].coefs["nonfarm_payrolls"])


# --------------------------------------------------------------------------- credit rule


def test_weekly_source_credited_only_when_last_obs_advanced():
    y = _base_rows()
    stocks = "EIA petroleum stocks (weekly)"
    # The feature moved but no new week was published: a revision.
    _, a = _pair({**y, "inventories": _bump(y["inventories"], "eia_crude_stocks", 2.0)}, y)
    r = a["rows"]["inventories"]
    assert stocks not in r["sources"]
    assert r["revisions"] == pytest.approx(2.0 * y["inventories"].coefs["eia_crude_stocks"])
    # A new week: credited by name, with its period.
    _, a = _pair({**y, "inventories": _bump(y["inventories"], "eia_crude_stocks", 2.0, "2026-11-06")}, y)
    r = a["rows"]["inventories"]
    assert r["sources"][stocks] == pytest.approx(2.0 * y["inventories"].coefs["eia_crude_stocks"])
    assert r["revisions"] == pytest.approx(0.0, abs=1e-12)
    assert r["periods"][stocks] == "wk Nov 6"
    assert a["advanced"] == {"eia_crude_stocks": "2026-11-06"}


def test_group_credit_covers_sibling_inputs():
    # One input of the group advanced: the whole group's move is credited to it.
    y = _base_rows()
    inv = _bump(_bump(y["inventories"], "eia_crude_stocks", 1.0, "2026-11-06"), "eia_total_stocks", 1.0)
    _, a = _pair({**y, "inventories": inv}, y)
    c = y["inventories"].coefs
    assert a["rows"]["inventories"]["sources"]["EIA petroleum stocks (weekly)"] == pytest.approx(
        c["eia_crude_stocks"] + c["eia_total_stocks"])


def test_monthly_release_credited_by_its_own_name():
    y = _base_rows()
    t = {**y, "pce_services": _bump(y["pce_services"], "nonfarm_payrolls", 1.0, "2026-10-01")}
    t["pce_services"] = _bump(t["pce_services"], "unemployment_rate", -0.5, "2026-11-01")
    t["nonres_fixed_investment"] = _bump(y["nonres_fixed_investment"], "philly_capex", 3.0, "2026-11-01")
    _, a = _pair(t, y)
    s = a["rows"]["pce_services"]["sources"]
    c = y["pce_services"].coefs
    assert list(s) == ["Jobs report"]
    assert s["Jobs report"] == pytest.approx(0.45 * (c["nonfarm_payrolls"] - 0.5 * c["unemployment_rate"]))
    assert a["rows"]["pce_services"]["periods"]["Jobs report"] == "Nov"
    assert set(a["rows"]["nonres_fixed_investment"]["sources"]) == {"Fed capex surveys"}


def test_refit_shows_model_update():
    y = _base_rows()
    inv = y["inventories"]
    refit = _row({**inv.features, "eia_crude_stocks": inv.features["eia_crude_stocks"] + 1},
                 {**inv.coefs, "eia_crude_stocks": inv.coefs["eia_crude_stocks"] + 0.1},
                 {**inv.last_obs, "eia_crude_stocks": "2026-11-06"})
    _, a = _pair({**y, "inventories": refit}, y)
    r = a["rows"]["inventories"]
    assert r["sources"] == {} and r["revisions"] == 0.0
    assert r["model_update"] == r["total"] == pytest.approx(refit.value - inv.value)
    # R11: a switch to the constant+AR fallback is a model update too, even with equal coefs.
    gov = y["government"]
    ar = _row({"_ar1": gov.features["_ar1"]}, {"const": gov.coefs["const"], "_ar1": gov.coefs["_ar1"]}, {}, "ar_only")
    _, a = _pair({**y, "government": ar}, y)
    g = a["rows"]["government"]
    assert g["sources"] == {} and g["model_update"] == g["total"] == pytest.approx(0.17 * (ar.value - gov.value))


def test_missing_row_change_is_kept_out_of_rows_but_in_the_headline_change():
    y = _base_rows()
    t = {**y, "government": _na_row(),
         "inventories": _bump(y["inventories"], "eia_crude_stocks", 0.5, "2026-11-06")}
    out, a = _pair(t, y)
    assert a["rows"]["government"]["total"] is None
    assert a["unavailable_change"] == pytest.approx(-0.17 * y["government"].value)
    totals = sum(r["total"] for r in a["rows"].values() if r["total"] is not None)
    assert totals + a["unavailable_change"] == pytest.approx(a["headline_change"], abs=1e-12)
    # Footer line 1 shows the n/a row as its own term, not inside "model update".
    v = attr.build_view(out, a, CFG, GATE, None)
    assert v["today"]["model_update"] is None
    assert v["today"]["rows_unavailable"] == pytest.approx(a["unavailable_change"])
    gone = -0.17 * y["government"].value
    stocks = 0.5 * y["inventories"].coefs["eia_crude_stocks"]
    assert v["footer"]["today"] == (f"Nowcast today: EIA petroleum stocks (weekly) +{stocks:.2f} · "
                                    f"rows n/a −{abs(gone):.2f} → {'+' if gone + stocks >= 0 else '−'}"
                                    f"{abs(gone + stocks):.2f}")


def test_no_yesterday_and_schema_mismatch():
    t = _output(_base_rows())
    state = attr.build_state(t, CFG)
    assert attr.attribute(state, None, CFG)["status"] == "no_yesterday"
    assert attr.attribute(state, {**state, "schema": 99}, CFG)["status"] == "no_yesterday"
    a, warning = attr.safe_attribute(state, {**state, "rows": "garbage"}, CFG)
    assert a["status"] == "no_yesterday" and "unusable" in warning


# --------------------------------------------------------------------------- view


def test_new_quarter_view_has_no_today_lines():
    rows = _base_rows()
    rows["government"] = _row({"_ar1": 1.5}, {"const": 1.0, "_ar1": 0.4}, {}, "ar_only")
    rows["inventories"] = _row({"_ar1": 0.2}, {"const": 0.0, "_ar1": 0.5}, {}, "ar_only")
    t = _output(rows, day=date(2027, 1, 2), quarter=pd.Timestamp("2027-01-01"))
    y = _output(_base_rows(), day=date(2026, 12, 31))
    a = attr.attribute(attr.build_state(t, CFG), attr.build_state(y, CFG), CFG)
    assert a["status"] == "new_quarter" and a["new_quarter"] == "Q1 2027"
    v = attr.build_view(t, a, CFG, GATE, None)
    assert v["status"] == "new_quarter" and v["quarter"] == "Q1"
    assert v["today"] is None and v["footer"]["today"] is None
    assert v["status_note"] == "New quarter: Q1 2027"
    for r in v["rows"]:
        assert r["change"] is None and r["releases"] == [] and not r["tinted"]
        assert r["revisions"] is None and r["model_update"] is None
    by_key = {r["key"]: r for r in v["rows"]}
    assert by_key["inventories"]["weekly_lines"] == []  # constant + AR: no teal line
    assert by_key["government"]["monthly_line"] == attr.AR_ONLY_LINE


def test_teal_lines_only_for_used_and_kept_inputs():
    rows = _base_rows()
    # Housing carries a gate-dropped weekly input (mortgage); consumer services a disabled one (TSA).
    h = rows["residential_investment"]
    rows["residential_investment"] = _row({**h.features, "mortgage_30y": 0.3}, {**h.coefs, "mortgage_30y": -1.0},
                                          {**h.last_obs, "mortgage_30y": "2026-11-06"})
    s = rows["pce_services"]
    rows["pce_services"] = _row({**s.features, "tsa_throughput": 2.0}, {**s.coefs, "tsa_throughput": 0.1},
                                {**s.last_obs, "tsa_throughput": "2026-11-10"})
    # Inventories: eia_total_stocks was dropped by R8 (not in the fitted row's features).
    inv = rows["inventories"]
    feats = {k: v for k, v in inv.features.items() if k != "eia_total_stocks"}
    rows["inventories"] = _row({**feats, "eia_crude_stocks": -3200.0},
                               {k: v for k, v in inv.coefs.items() if k != "eia_total_stocks"},
                               {"advance_inventories": "2026-09-01", "eia_crude_stocks": "2026-11-06"})
    v = attr.build_view(_output(rows), attr.attribute(attr.build_state(_output(rows), CFG), None, CFG), CFG, GATE, None)
    by_key = {r["key"]: r for r in v["rows"]}
    assert by_key["inventories"]["weekly_lines"] == ["Crude stocks QTD avg −3.2M bbl vs last qtr avg (wk Nov 6)"]
    for key in ("residential_investment", "pce_services", "pce_goods", "government", "net_exports",
                "nonres_fixed_investment"):
        assert by_key[key]["weekly_lines"] == [], key
    # The same inventories row on its constant+AR fallback shows no teal line.
    rows["inventories"] = _row({"_ar1": 0.2}, {"const": 0.0, "_ar1": 0.5}, {}, "ar_only")
    v = attr.build_view(_output(rows), {"status": "no_yesterday", "rows": {}}, CFG, GATE, None)
    assert {r["key"]: r for r in v["rows"]}["inventories"]["weekly_lines"] == []
    # With no gate every enabled weekly input that the row uses is listed (mortgage, a weekly diff).
    v = attr.build_view(_output(rows), {"status": "no_yesterday", "rows": {}}, CFG, None, None)
    housing = {r["key"]: r for r in v["rows"]}["residential_investment"]
    assert housing["weekly_lines"] == ["30-yr mortgage rate QTD avg +0.30 pt vs last qtr avg (wk Nov 6)"]


def test_stale_suffix():
    rows = _base_rows()
    inv = rows["inventories"]
    rows["inventories"] = _row({**inv.features, "eia_crude_stocks": 1500.0, "eia_total_stocks": -800.0}, inv.coefs,
                               {**inv.last_obs, "eia_crude_stocks": "2026-10-23", "eia_total_stocks": "2026-10-23"})
    out = _output(rows, stale={"eia": "eia_crude_stocks last observation 2026-10-23 (21 days old)"})
    v = attr.build_view(out, {"status": "no_yesterday", "rows": {}}, CFG, GATE, None)
    lines = {r["key"]: r for r in v["rows"]}["inventories"]["weekly_lines"]
    assert lines == ["Crude stocks QTD avg +1.5M bbl vs last qtr avg (wk Oct 23) (stale)",
                     "Total petroleum stocks QTD avg −0.8M bbl vs last qtr avg (wk Oct 23) (stale)"]
    v = attr.build_view(_output(rows), {"status": "no_yesterday", "rows": {}}, CFG, GATE, None)
    assert not any("(stale)" in line for r in v["rows"] for line in r["weekly_lines"])
    assert not any("(stale)" in (r["monthly_line"] or "") for r in v["rows"])
    # A stale monthly source (the capex surveys' FRED refresh failed) is shown as such too.
    n = rows["nonres_fixed_investment"]
    rows["nonres_fixed_investment"] = _row(n.features, n.coefs, {**n.last_obs, "philly_capex": "2026-11-01",
                                                                 "empire_capex": "2026-11-01"})
    out = _output(rows, stale={"fred_inputs": "refresh failed: HTTPError"})
    lines = {r["key"]: r["monthly_line"] for r in attr.build_view(out, {"status": "no_yesterday", "rows": {}},
                                                                    CFG, GATE, None)["rows"]}
    assert lines["nonres_fixed_investment"] == "Philly Fed capex (Nov) (stale) +3 more (stale)"
    assert lines["pce_services"] == "Personal income (Oct) +3 more"  # bridge monthly: not a stale source


def test_view_shape_rows_and_footers():
    y = _base_rows()
    t = {**y, "inventories": _bump(y["inventories"], "eia_crude_stocks", 0.5, "2026-11-06"),
         "pce_services": _bump(y["pce_services"], "nonfarm_payrolls", 0.4, "2026-11-01")}
    out, a = _pair(t, y)
    line3 = "Nowcast backtest MAE 1.3 pp · forecast 1.5 pp (2016–, ex-2020) at this horizon"
    v = attr.build_view(out, a, CFG, GATE, line3)
    forecast_keys = {"quarter", "status", "new_quarter", "rows", "bridge_total", "components_sum", "aggregation",
                     "today", "also_new", "blend", "headline", "na_rows"}
    assert forecast_keys <= set(v)
    assert v["headline"] == pytest.approx(out.headline.value) == pytest.approx(v["components_sum"])
    assert v["headline_status"] == "complete" and v["missing_rows"] == []
    assert sum(r["contribution"] for r in v["rows"]) == pytest.approx(v["headline"], abs=1e-12)
    contribs = [r["contribution"] for r in v["rows"]]
    assert contribs == sorted(contribs, reverse=True)
    inv = {r["key"]: r for r in v["rows"]}["inventories"]
    assert inv["tinted"] and inv["releases"][0]["name"] == "EIA petroleum stocks (weekly)"
    assert v["footer"]["backtest"] == line3
    assert v["footer"]["rows_sum"] is None  # line 2 needs the forecast (R16)
    f1 = v["footer"]["today"]
    assert f1.startswith("Nowcast today: ") and f1.endswith(f"→ +{a['headline_change']:.2f}")
    assert "EIA petroleum stocks (weekly) +" in f1 and "Jobs report +" in f1
    json.dumps(v)  # renderer-ready: plain JSON

    v = attr.build_view(out, a, CFG, GATE, line3,
                        forecast={"value": 2.4, "weights": {"bridge": 0.24, "factor": 0.28, "kalman": 0.48}})
    assert v["footer"]["rows_sum"] == (f"Rows sum to the nowcast {out.headline.value:.1f}% · Forecast 2.4% blends "
                                       "bridge 24% · factor 28% · Kalman 48%")
    assert v["blend"] == {"bridge": 24, "factor": 28, "kalman": 48}


def test_partial_headline_view_lists_missing_rows():
    rows = {**_base_rows(), "government": _na_row()}
    out = _output(rows)
    v = attr.build_view(out, attr.attribute(attr.build_state(out, CFG), None, CFG), CFG, GATE, None)
    assert v["headline_status"] == "partial" and v["missing_rows"] == ["government"]
    assert v["na_rows"] == ["Government"]
    gov = {r["key"]: r for r in v["rows"]}["government"]
    assert gov["contribution"] is None and gov["monthly_line"] is None and v["rows"][-1]["key"] == "government"
    assert v["status_note"] == "No comparison with yesterday available"


def test_monthly_line_shows_latest_input_with_its_own_month():
    rows = _base_rows()
    s = rows["pce_services"]
    # Personal income is a month behind; payrolls is the newest (ties with later inputs go to config order).
    rows["pce_services"] = _row(s.features, s.coefs, {"personal_income": "2026-09-01", "nonfarm_payrolls": "2026-10-01",
                                                      "unemployment_rate": "2026-10-01",
                                                      "avg_hourly_earnings": "2026-08-01"})
    h = rows["residential_investment"]
    rows["residential_investment"] = _row(h.features, h.coefs, {"housing_starts": "2026-08-01",
                                                                "building_permits": "2026-09-01"})
    v = attr.build_view(_output(rows), {"status": "no_yesterday", "rows": {}}, CFG, GATE, None)
    by_key = {r["key"]: r for r in v["rows"]}
    assert by_key["pce_services"]["monthly_line"] == "Payrolls (Oct) +3 more"
    assert by_key["residential_investment"]["monthly_line"] == "Permits (Sep) +1 more"  # not dated by starts
    assert by_key["pce_services"]["indicator_text"] == by_key["pce_services"]["monthly_line"]
    # A row with a single monthly input has no "+N more".
    inv = by_key["inventories"]["monthly_line"]
    assert inv == "Advance wholesale + retail inventories (Oct)"


# --------------------------------------------------------------------------- state persistence


def test_state_save_and_load_previous(tmp_path):
    path = tmp_path / "state.json"
    s1 = attr.build_state(_output(_base_rows(), day=date(2026, 11, 12)), CFG)
    s2 = attr.build_state(_output(_base_rows(), day=date(2026, 11, 13)), CFG)
    attr.save_state(s1, path)
    attr.save_state(s2, path)
    assert attr.load_previous_state("2026-11-13", path) == json.loads(json.dumps(s1))
    assert attr.load_previous_state("2026-11-12", path) is None
    assert s2["schema"] == attr.SCHEMA and s2["target_quarter"] == "2026-Q4"
    assert set(s2["rows"]["inventories"]) >= {"value", "coefs", "features", "kind_used"}
    assert s2["last_obs"]["eia_crude_stocks"] == "2026-10-01"
    assert attr.STATE_PATH.name == "gdp_nowcast_attribution_state.json"


# --------------------------------------------------------------------------- backtest footer


def test_backtest_line():
    table = {"buckets": {"1_7d": {"nowcast_mae": 1.234, "forecast_mae": 1.46, "dates": 30},
                         "over75d": {"nowcast_mae": 2.0, "forecast_mae": 1.55, "dates": 200}}}
    assert attr.backtest_line(3, table) == ("Nowcast backtest MAE 1.2 pp · forecast 1.5 pp (2016–, ex-2020) "
                                            "at this horizon")
    assert attr.backtest_line(120, table).startswith("Nowcast backtest MAE 2.0 pp · forecast 1.6 pp")
    assert attr.backtest_line(30, table) is None
    assert attr.backtest_line(3, None) is None


def test_committed_backtest_table_covers_every_bucket():
    table = attr.load_backtest_table()
    assert table is not None
    assert table["excluded_quarters"] == ["2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4"]
    for b in ("1_7d", "8_21d", "22_45d", "46_75d", "over75d"):
        e = table["buckets"][b]
        assert e["dates"] > 0 and e["nowcast_mae"] > 0 and e["forecast_mae"] > 0
        assert attr.backtest_line({"1_7d": 3, "8_21d": 10, "22_45d": 30, "46_75d": 60, "over75d": 90}[b], table)
