"""Display-ready components view for the GDP email section."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gdp.models.bridge_model import ComponentConfig
from gdp.nowcast.attribution import DayAttribution, RowChange, build_components_view
from gdp.nowcast.display_config import load_display_config

DISPLAY = load_display_config()
CFGS = {
    "pce_goods": ComponentConfig("pce_goods", "PCE goods", 1, 0.23, "g", "multivariate"),
    "pce_services": ComponentConfig("pce_services", "PCE services", 2, 0.45, "g", "multivariate"),
    "nonres_fixed_investment": ComponentConfig("nonres_fixed_investment", "Nonres", 3, 0.14, "g", "multivariate"),
    "residential_investment": ComponentConfig("residential_investment", "Resid", 4, 0.04, "g", "multivariate"),
    "inventories": ComponentConfig("inventories", "Inv", 5, 0.01, "g", "multivariate", is_contribution=True),
    "government": ComponentConfig("government", "Gov", 6, 0.17, "g", "multivariate"),
    "net_exports": ComponentConfig("net_exports", "NX", 7, -0.03, "g", "multivariate", is_contribution=True),
}
VALUES = {
    "pce_goods": 5.3467, "pce_services": 2.4542, "nonres_fixed_investment": 9.0719,
    "residential_investment": -3.3856, "inventories": -0.2163, "government": 2.2633,
    "net_exports": -2.6460,
}


def contribution(key, v):
    c = CFGS[key]
    return v if c.is_contribution else c.weight * v


def make_result(values=None, bridge=None):
    values = dict(VALUES if values is None else values)
    comps = sum(contribution(k, v) for k, v in values.items() if not np.isnan(v))
    return SimpleNamespace(
        component_forecasts=values,
        bridge_headline=comps if bridge is None else bridge,
        ensemble_headline=1.04,
        ensemble_audit={"effective_weights": {"bridge": 0.5, "factor": 0.3, "kalman": 0.2}},
        target_quarter="2026-Q4",
        bridge_state={},
    )


def monthly_df():
    idx = pd.to_datetime(["2026-05-01", "2026-06-01", "2026-09-01"])
    return pd.DataFrame(
        {
            "nonfarm_payrolls": [158700.0, 158865.0, np.nan],
            "housing_starts": [1200.0, 1300.0, 1310.0],
            "trade_balance": [-50000.0, -55000.0, -59600.0],
            "retail_sales_mom": [0.1, 0.2, 0.4],
        },
        index=idx,
    )


def view(result=None, attribution=None, monthly=None, headline_change=0.1, hf=frozenset()):
    return build_components_view(
        result or make_result(), CFGS, DISPLAY,
        monthly_df() if monthly is None else monthly,
        attribution or DayAttribution(status="ok"), headline_change, set(hf),
    )


def test_rows_sorted_and_contributions():
    v = view()
    assert [r["key"] for r in v["rows"]] == [
        "nonres_fixed_investment", "pce_goods", "pce_services", "government",
        "residential_investment", "inventories", "net_exports",
    ]
    assert v["quarter"] == "Q4"
    assert v["components_sum"] == pytest.approx(0.99, abs=0.01)
    assert v["blend"] == {"bridge": 50, "factor": 30, "kalman": 20}
    assert v["rows"][0]["label"] == "Business investment"


def day():
    rows = {
        "pce_services": RowChange(total=0.30, releases={"Jobs report": 0.25, "Claims": 0.004},
                                  release_months={"Jobs report": "Oct"}, revisions=0.03,
                                  markets=0.01, model_update=0.0),
        "government": RowChange(total=0.10, releases={"Jobs report": 0.08},
                                release_months={"Jobs report": "Oct"}, revisions=0.02),
        "net_exports": RowChange(total=-0.05, markets=-0.05),
    }
    return DayAttribution(status="ok", rows=rows, bridge_headline_change=0.40,
                          new_series=["nonfarm_payrolls", "oil_wti", "claims"])


def test_view_sums_add_up():
    v = view(attribution=day())
    assert sum(r["contribution"] for r in v["rows"]) + v["aggregation"] == pytest.approx(v["bridge_total"])
    assert sum(r["change"] for r in v["rows"] if r["change"] is not None) + v["today"]["aggregation"] == pytest.approx(
        v["today"]["bridge_change"]
    )
    assert v["today"]["aggregation"] == pytest.approx(0.40 - 0.35)
    assert v["today"]["headline_change"] == 0.1
    assert v["today"]["releases"] == [{"name": "Jobs report", "amount": pytest.approx(0.33), "rows": 2}]


def test_nan_component_row_and_aggregation_term():
    vals = dict(VALUES, government=float("nan"))
    res = make_result(vals, bridge=1.5)
    v = view(res)
    gov = next(r for r in v["rows"] if r["key"] == "government")
    assert gov["contribution"] is None
    assert v["rows"][-1]["key"] == "government"
    assert "Government" in v["na_rows"]
    assert v["aggregation"] == pytest.approx(1.5 - v["components_sum"])
    assert v["aggregation"] != 0


def test_indicator_text_formats():
    m = monthly_df()
    m.loc["2026-09-01", "nonfarm_payrolls"] = 158984.0
    m.loc["2026-06-01", "nonfarm_payrolls"] = 158865.0
    v = view(monthly=m)
    by = {r["key"]: r["indicator_text"] for r in v["rows"]}
    assert by["pce_services"] == "Payrolls +119K (Sep)"
    assert by["net_exports"] == "Trade balance −$59.6B (Sep)"
    assert by["residential_investment"] == "Housing starts 1.31M (Sep)"
    assert by["government"] is None  # column missing


def test_pct_mom_indicator_and_fallback_kind():
    res = make_result()
    res.bridge_state = {"pce_goods": {"model_kind": "release_fallback"}}
    v = view(res)
    by = {r["key"]: r["indicator_text"] for r in v["rows"]}
    assert by["pce_goods"] == "Retail sales +0.4% m/m (Sep)" or by["pce_goods"] is None
    m = monthly_df()
    m["retail_sales_mom"] = [0.1, 0.2, 0.4]
    m["retail_sales"] = 1.0
    v = view(res, monthly=m)
    assert next(r for r in v["rows"] if r["key"] == "pce_goods")["indicator_text"] == "Retail sales +0.4% m/m (Sep)"


def test_small_amounts_hidden_and_markets_never_tints():
    v = view(attribution=day())
    rows = {r["key"]: r for r in v["rows"]}
    nx = rows["net_exports"]
    assert nx["tinted"] is False and nx["markets"] == -0.05
    svc = rows["pce_services"]
    assert svc["tinted"] is True
    assert [x["name"] for x in svc["releases"]] == ["Jobs report"]
    assert svc["releases"][0]["month"] == "Oct"
    assert svc["model_update"] is None
    assert rows["pce_goods"]["change"] is None and rows["pce_goods"]["releases"] == []


def test_also_new_excludes_bridge_and_hf_columns():
    v = view(attribution=day(), hf={"claims"})
    assert v["also_new"] == ["Oil"]


def test_degraded_statuses_pass_through():
    v = view(attribution=DayAttribution(status="no_yesterday"), headline_change=None)
    assert v["status"] == "no_yesterday" and v["today"] is None
    v = view(attribution=DayAttribution(status="new_quarter", new_quarter="Q1 2027"))
    assert v["today"] is None and v["new_quarter"] == "Q1 2027"


def test_footer_terms_add_up_with_many_sub_threshold_parts():
    """Seven rows each with release/revision/markets 0.004 (all individually hidden)."""
    rows = {k: RowChange(total=0.012, releases={"Jobs report": 0.004},
                         release_months={"Jobs report": "Oct"}, revisions=0.004, markets=0.004)
            for k in CFGS}
    att = DayAttribution(status="ok", rows=rows, bridge_headline_change=0.084)
    t = view(attribution=att)["today"]
    # per-row lines are all hidden, but the footer totals (0.028 each) are shown
    assert [r["amount"] for r in t["releases"]] == [pytest.approx(0.028)]
    assert t["releases"][0]["rows"] == 0
    assert t["revisions"] == pytest.approx(0.028) and t["markets"] == pytest.approx(0.028)
    shown = [r["amount"] for r in t["releases"]] + [
        t[k] for k in ("revisions", "markets", "model_update", "aggregation") if t[k] is not None]
    hidden_terms = 5 - len(shown)
    # each hidden term is < 0.005, so the shown terms miss the total by < 0.005 * hidden terms
    assert sum(shown) == pytest.approx(t["bridge_change"], abs=0.005 * max(hidden_terms, 1))


def test_footer_terms_add_up_general():
    v = view(attribution=day())
    t = v["today"]
    terms = [r["amount"] for r in t["releases"]] + [
        t[k] or 0.0 for k in ("revisions", "markets", "model_update", "aggregation")]
    # hidden terms: at most revisions/markets/model_update/aggregation and the Claims release
    assert sum(terms) == pytest.approx(t["bridge_change"], abs=0.005 * 5)


def test_unlabelled_other_input_gets_readable_fallback():
    att = DayAttribution(status="ok", new_series=["some_new_series", "case_shiller", "oil_wti"])
    assert view(attribution=att)["also_new"] == ["Some new series", "Case-Shiller prices", "Oil"]
