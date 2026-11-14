"""Attribution of daily bridge-component changes to releases, revisions, markets."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from gdp.models.bridge_model import ComponentConfig
from gdp.nowcast.attribution import (
    attribute_day,
    build_attribution_state,
    safe_attribute_day,
)
from gdp.nowcast.display_config import (
    DisplayConfig,
    PredictorSource,
)

DISPLAY = DisplayConfig(
    rows={},
    predictors={
        "nonfarm_payrolls": PredictorSource("nonfarm_payrolls", "Jobs report"),
        "gov_employment": PredictorSource("gov_employment", "Jobs report"),
        "claims": PredictorSource("claims", "Claims"),
    },
    other_inputs={},
)
CFGS = {
    "pce_services": ComponentConfig("pce_services", "PCE services", 1, 0.45, "g", "multivariate"),
    "government": ComponentConfig("government", "Gov", 2, 0.17, "g", "multivariate"),
    "net_exports": ComponentConfig(
        "net_exports", "NX", 3, 0.0, "g", "multivariate", is_contribution=True
    ),
}


def comp(forecast, feats, coefs, preds=None, hf=0.0, kind="main"):
    return {
        "model_kind": kind,
        "coefficients": {"const": 0.0, **coefs},
        "features": dict(feats),
        "feature_predictors": preds or {c: c.rsplit("_lag", 1)[0] for c in feats},
        "hf_adjustment": hf,
        "forecast": forecast,
    }


def state(components, last_obs=None, quarter="2026-Q4", headline=1.0):
    return {
        "schema": 1,
        "date": "2026-11-14",
        "target_quarter": quarter,
        "bridge_headline": headline,
        "components": components,
        "series_last_obs": last_obs or {},
    }


def jobs_pair(advance=True):
    y_obs = {"nonfarm_payrolls": "2026-09-01", "gov_employment": "2026-09-01"}
    t_obs = {k: "2026-10-01" for k in y_obs} if advance else dict(y_obs)
    yest = state(
        {
            "pce_services": comp(1.0, {"nonfarm_payrolls_lag0": 0.1}, {"nonfarm_payrolls_lag0": 0.4}),
            "government": comp(1.0, {"gov_employment_lag0": 0.0}, {"gov_employment_lag0": 0.6}),
        },
        y_obs,
    )
    today = state(
        {
            "pce_services": comp(1.04, {"nonfarm_payrolls_lag0": 0.2}, {"nonfarm_payrolls_lag0": 0.4}),
            "government": comp(1.06, {"gov_employment_lag0": 0.1}, {"gov_employment_lag0": 0.6}),
        },
        t_obs,
    )
    return today, yest


def test_row_lines_sum_to_row_total():
    rng = np.random.default_rng(7)
    for _ in range(50):
        cols = ["nonfarm_payrolls", "gov_employment", "claims"]
        coefs = {f"{c}_lag0": float(rng.normal()) for c in cols}
        preds = {f"{c}_lag0": c for c in cols}
        mk = lambda: {c: float(rng.normal()) for c in coefs}  # noqa: E731
        fy, ft = float(rng.normal()), float(rng.normal())
        y_obs = {c: "2026-09-01" for c in cols}
        t_obs = {c: ("2026-10-01" if rng.random() < 0.5 else "2026-09-01") for c in cols}
        yest = state({"pce_services": comp(fy, mk(), coefs, preds, hf=float(rng.normal()))}, y_obs)
        today = state({"pce_services": comp(ft, mk(), coefs, preds, hf=float(rng.normal()))}, t_obs)
        row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
        total = sum(row.releases.values()) + row.revisions + row.markets + row.model_update
        assert total == pytest.approx(row.total, abs=1e-12)
        assert row.total == pytest.approx(0.45 * (ft - fy), abs=1e-12)


def test_jobs_report_credits_two_rows():
    today, yest = jobs_pair(advance=True)
    att = attribute_day(today, yest, CFGS, DISPLAY)
    assert att.status == "ok"
    assert att.rows["pce_services"].releases == {"Jobs report": pytest.approx(0.018)}
    assert att.rows["government"].releases == {"Jobs report": pytest.approx(0.0102)}
    assert att.rows["pce_services"].release_months == {"Jobs report": "Oct"}
    assert att.rows["government"].release_months == {"Jobs report": "Oct"}
    assert sorted(att.new_series) == ["gov_employment", "nonfarm_payrolls"]


def test_value_change_without_new_obs_is_revision():
    today, yest = jobs_pair(advance=False)
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row.releases == {}
    assert row.revisions == pytest.approx(0.018)


def test_fallback_to_main_switch_is_model_update():
    yest = state({"pce_services": comp(1.0, {"a_lag0": 0.1}, {"a_lag0": 0.4}, kind="release_fallback")})
    today = state({"pce_services": comp(1.2, {"a_lag0": 0.3}, {"a_lag0": 0.4}, kind="main")})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row.model_update == pytest.approx(0.45 * 0.2)
    assert row.releases == {} and row.revisions == 0.0 and row.markets == 0.0


def test_refit_coefficients_change_is_model_update():
    yest = state({"pce_services": comp(1.0, {"a_lag0": 0.1}, {"a_lag0": 0.4})})
    today = state({"pce_services": comp(1.1, {"a_lag0": 0.1}, {"a_lag0": 0.5})})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row.model_update == pytest.approx(0.045)
    assert row.releases == {} and row.revisions == 0.0

    today2 = state({"pce_services": comp(1.1, {"a_lag0": 0.1, "b_lag0": 0.0}, {"a_lag0": 0.4, "b_lag0": 0.1})})
    row2 = attribute_day(today2, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row2.model_update == pytest.approx(0.045)


def test_hf_change_is_markets_only():
    feats, coefs = {"a_lag0": 0.1}, {"a_lag0": 0.4}
    yest = state({"pce_services": comp(1.0, feats, coefs, hf=-0.10)})
    today = state({"pce_services": comp(1.0 - 0.057, feats, coefs, hf=-0.157)})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row.markets == pytest.approx(-0.02565)
    assert row.revisions == pytest.approx(0.0, abs=1e-12)
    assert row.releases == {} and row.model_update == 0.0


def test_ar_predictor_change_is_revision():
    yest = state({"pce_services": comp(1.0, {"_ar1_lag0": 0.1}, {"_ar1_lag0": 0.4}, {"_ar1_lag0": "_ar1"})})
    today = state({"pce_services": comp(1.04, {"_ar1_lag0": 0.2}, {"_ar1_lag0": 0.4}, {"_ar1_lag0": "_ar1"})})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row.revisions == pytest.approx(0.018)
    assert row.releases == {}


def test_contribution_unit_component_uses_weight_one():
    yest = state({"net_exports": comp(0.5, {"a_lag0": 0.1}, {"a_lag0": 0.4})})
    today = state({"net_exports": comp(0.19, {"a_lag0": 0.1}, {"a_lag0": 0.4})})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["net_exports"]
    assert row.total == pytest.approx(-0.31)
    assert row.revisions == pytest.approx(-0.31)


def test_missing_forecast_gives_no_lines():
    yest = state({"pce_services": comp(None, {}, {})})
    today = state({"pce_services": comp(1.0, {}, {})})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    assert row.total is None and row.releases == {}


def test_no_yesterday_and_new_quarter_statuses():
    today, yest = jobs_pair()
    a = attribute_day(today, None, CFGS, DISPLAY)
    assert a.status == "no_yesterday" and a.rows == {}
    bad = dict(yest, schema=99)
    assert attribute_day(today, bad, CFGS, DISPLAY).status == "no_yesterday"
    q = dict(today, target_quarter="2027-Q1")
    b = attribute_day(q, yest, CFGS, DISPLAY)
    assert b.status == "new_quarter" and b.new_quarter == "Q1 2027" and b.rows == {}


def test_bridge_headline_change():
    today, yest = jobs_pair()
    today["bridge_headline"], yest["bridge_headline"] = 1.5, 1.2
    assert attribute_day(today, yest, CFGS, DISPLAY).bridge_headline_change == pytest.approx(0.3)
    today["bridge_headline"] = None
    assert attribute_day(today, yest, CFGS, DISPLAY).bridge_headline_change is None
    assert attribute_day(today, None, CFGS, DISPLAY).bridge_headline_change is None


class _Result:
    date = "2026-11-14"
    target_quarter = "2026-Q4"
    bridge_headline = float("nan")
    bridge_state = {
        "pce_services": comp(float("nan"), {"a_lag0": np.float64(0.1)}, {"a_lag0": 0.4}),
    }


def test_state_is_json_roundtrippable():
    idx = pd.to_datetime(["2026-08-01", "2026-09-01", "2026-10-01"])
    monthly = pd.DataFrame(
        {
            "nonfarm_payrolls": [1.0, 2.0, np.nan],
            "nonfarm_payrolls_mom": [0.1, 0.2, 0.3],
            "gov_employment": [1.0, 2.0, 3.0],
        },
        index=idx,
    )
    daily = pd.DataFrame(
        {"claims": [1.0, 2.0, np.nan]}, index=pd.to_datetime(["2026-11-11", "2026-11-12", "2026-11-13"])
    )
    st = build_attribution_state(_Result(), CFGS, DISPLAY, monthly, daily, "2026-11-14")
    assert json.loads(json.dumps(st)) == st
    assert st["schema"] == 1 and st["target_quarter"] == "2026-Q4"
    assert st["bridge_headline"] is None
    assert st["components"]["pce_services"]["forecast"] is None
    assert st["series_last_obs"] == {
        "nonfarm_payrolls": "2026-09-01",
        "gov_employment": "2026-10-01",
    }
    assert st["daily_last_obs"] == {"claims": "2026-11-12"}
    assert not any(isinstance(v, float) and math.isnan(v) for v in st["components"]["pce_services"].values())
    build_attribution_state(_Result(), CFGS, DISPLAY, monthly, None, "2026-11-14")


def test_consistent_state_residual_is_zero():
    """forecast == const + sum(beta*x) + hf on both days -> no residual leaks."""
    cols = ["nonfarm_payrolls", "ar_term"]
    coefs = {"nonfarm_payrolls_lag0": 0.4, "ar_term": 0.5}
    preds = {"nonfarm_payrolls_lag0": "nonfarm_payrolls", "ar_term": "_ar1"}

    def mk(x_nfp, x_ar, hf):
        fc = 0.3 + 0.4 * x_nfp + 0.5 * x_ar + hf
        c = comp(fc, {"nonfarm_payrolls_lag0": x_nfp, "ar_term": x_ar}, coefs, preds, hf=hf)
        c["coefficients"]["const"] = 0.3
        return c

    yest = state({"pce_services": mk(0.1, 1.0, 0.02)}, {"nonfarm_payrolls": "2026-09-01"})
    today = state({"pce_services": mk(0.3, 1.2, 0.05)}, {"nonfarm_payrolls": "2026-10-01"})
    row = attribute_day(today, yest, CFGS, DISPLAY).rows["pce_services"]
    w = 0.45
    assert row.releases["Jobs report"] == pytest.approx(w * 0.4 * 0.2, abs=1e-12)
    assert row.markets == pytest.approx(w * 0.03, abs=1e-12)
    # revisions are exactly the AR amount: no leaked residual
    assert row.revisions == pytest.approx(w * 0.5 * 0.2, abs=1e-12)
    assert row.model_update == 0.0


def test_daily_usd_broad_advance_does_not_credit_dollar_index():
    disp = DisplayConfig(
        rows={},
        predictors={"usd_broad": PredictorSource("usd_broad", "Dollar index")},
        other_inputs={},
    )
    coefs = {"usd_broad_lag1": 0.2}
    preds = {"usd_broad_lag1": "usd_broad"}
    yest = state({"pce_services": comp(1.0, {"usd_broad_lag1": 0.0}, coefs, preds)},
                 {"usd_broad": "2026-09-01"})
    today = state({"pce_services": comp(1.02, {"usd_broad_lag1": 0.1}, coefs, preds)},
                  {"usd_broad": "2026-09-01"})
    yest["daily_last_obs"] = {"usd_broad": "2026-11-12"}
    today["daily_last_obs"] = {"usd_broad": "2026-11-13"}
    att = attribute_day(today, yest, CFGS, disp)
    assert att.rows["pce_services"].releases == {}
    assert att.rows["pce_services"].revisions == pytest.approx(0.45 * 0.02)
    assert "usd_broad" in att.new_series  # still visible to "also new"


def test_state_keeps_daily_last_obs_separate():
    from types import SimpleNamespace
    idx = pd.to_datetime(["2026-09-01"])
    monthly = pd.DataFrame({"usd_broad": [1.0]}, index=idx)
    daily = pd.DataFrame({"usd_broad": [1.0]}, index=pd.to_datetime(["2026-11-13"]))
    res = SimpleNamespace(target_quarter="2026-Q4", bridge_headline=1.0, bridge_state={})
    st = build_attribution_state(res, CFGS, DISPLAY, monthly, daily, "2026-11-14")
    assert st["series_last_obs"] == {"usd_broad": "2026-09-01"}
    assert st["daily_last_obs"] == {"usd_broad": "2026-11-13"}


def test_corrupt_yesterday_degrades_to_no_comparison():
    today, yest = jobs_pair()
    yest["components"]["pce_services"]["forecast"] = "garbage"
    att, warn = safe_attribute_day(today, yest, CFGS, DISPLAY)
    assert att.status == "no_yesterday" and warn and "no comparison" in warn
    att_ok, warn_ok = safe_attribute_day(*jobs_pair(), CFGS, DISPLAY)
    assert att_ok.status == "ok" and warn_ok is None
