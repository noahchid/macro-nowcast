"""GDP card Layout A: forecast and nowcast tiles, then the nowcast's component rows.

The nowcast view is produced by the real ``gdp.nowcast_hf.attribution.build_view`` on a
synthetic two-day pair, so the golden follows the view's actual shape and copy.
"""
import copy
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from gdp.nowcast_hf import attribution as attr
from gdp.nowcast_hf.compute import NowcastOutput, RowOut
from gdp.nowcast_hf.config import enabled_inputs, load_nowcast_config
from gdp.nowcast_hf.headline import headline
from runner.email_render import _gdp_card

FIX = Path(__file__).parent / "fixtures"
CFG = load_nowcast_config()
# The deployed gate keeps eia_stocks only; claims is kept here too so two rows carry teal lines.
GATE = {"eia_stocks": {"keep": True}, "claims": {"keep": True}, "mortgage": {"keep": False},
        "markets": {"keep": False}, "eia_gasoline": {"keep": False}, "dts": {"keep": False}}
BACKTEST = {"buckets": {"46_75d": {"nowcast_mae": 1.82, "forecast_mae": 1.45, "dates": 164}}}
FORECAST = {"value": 2.4, "weights": {"bridge": 0.24, "factor": 0.28, "kalman": 0.48}}
Q4 = pd.Timestamp("2026-10-01")

# Row value targets (growth rows in % SAAR, contribution rows in pp).
TARGETS = {"pce_goods": 1.9, "pce_services": 2.3, "nonres_fixed_investment": 5.2,
           "residential_investment": -3.1, "government": 1.4, "inventories": -0.20,
           "net_exports": -0.62}
# Weekly features in the series' own units: thousand bbl (diff), % y/y QTD (yoy).
WEEKLY = {"eia_crude_stocks": (-28300.0, 1e-5, "2026-11-07"),
          "eia_total_stocks": (-75100.0, 2e-6, "2026-11-07"),
          "initial_claims": (3.4, -0.02, "2026-11-08")}
MONTHLY_OBS = {"philly_capex": "2026-11-01", "empire_capex": "2026-11-01",
               "advance_inventories": "2026-10-01", "advance_goods_balance": "2026-10-01"}


def _kept() -> dict[str, list[str]]:
    kept: dict[str, list[str]] = {}
    for key, spec in enabled_inputs(CFG, GATE):
        kept.setdefault(key, []).append(spec.name)
    return kept


def _row(key: str, names: list[str], feats: dict, obs: dict) -> RowOut:
    """A main-kind row hitting TARGETS[key] with yesterday's features: the constant absorbs
    the rest, so today's moves are exactly coef * Δfeature."""
    coefs = {n: WEEKLY[n][1] if n in WEEKLY else 0.4 for n in names}
    coefs["_ar1"] = 0.3
    base = {n: WEEKLY[n][0] if n in WEEKLY else 0.5 for n in names}
    base["_ar1"] = 2.0
    coefs["const"] = TARGETS[key] - sum(coefs[n] * base[n] for n in base)
    value = coefs["const"] + sum(coefs[n] * feats[n] for n in feats)
    return RowOut(float(value), dict(feats), coefs, list(names), dict(obs), "main")


def _rows(today: bool) -> dict[str, RowOut]:
    rows = {}
    for key, names in _kept().items():
        feats = {n: WEEKLY[n][0] if n in WEEKLY else 0.5 for n in names}
        feats["_ar1"] = 2.0
        obs = {n: WEEKLY[n][2] if n in WEEKLY else MONTHLY_OBS.get(n, "2026-09-01") for n in names}
        if not today:
            # Yesterday: the previous EIA week and September payrolls.
            for n in ("eia_crude_stocks", "eia_total_stocks"):
                if n in feats:
                    feats[n] -= -3300.0
                    obs[n] = "2026-10-31"
            if "nonfarm_payrolls" in feats:
                feats["nonfarm_payrolls"] = 0.35
                obs["nonfarm_payrolls"] = "2026-08-01"
            if "housing_starts" in feats:
                feats["housing_starts"] = 1.0  # a revision: no newer observation today
        elif "nonfarm_payrolls" in obs:
            obs["nonfarm_payrolls"] = "2026-10-01"
        rows[key] = _row(key, names, feats, obs)
    return rows


def _output(rows: dict[str, RowOut], day=date(2026, 11, 13)) -> NowcastOutput:
    head = headline({k: r.value for k, r in rows.items()}, CFG)
    return NowcastOutput(day, Q4, rows, head, (0.41, 3.24), {}, {})


def nowcast_parts(today_rows=None, yesterday_rows=None, forecast=FORECAST):
    """(output, view, nowcast headline dict) for a real build_view on a two-day pair."""
    t = _output(today_rows or _rows(True))
    y = _output(yesterday_rows or _rows(False), day=date(2026, 11, 12))
    a = attr.attribute(attr.build_state(t, CFG), attr.build_state(y, CFG), CFG)
    view = attr.build_view(t, a, CFG, GATE, attr.backtest_line(60, BACKTEST), forecast)
    head = t.headline
    nowcast = {"value": head.value, "change": view["headline_change"], "ci": view["ci"],
               "status": head.status, "missing": list(head.missing), "target_quarter": "2026-Q4"}
    return t, view, nowcast


def bridge_view():
    """The forecast's bridge components view (as in test_email_gdp_components)."""
    return {
        "quarter": "Q4", "status": "ok", "new_quarter": None,
        "rows": [{"key": "cs", "label": "Consumer services", "contribution": 1.10,
                  "indicator_text": "Payrolls +119K (Oct)", "change": -0.02, "tinted": True,
                  "releases": [{"name": "Jobs report", "month": "Oct", "amount": 0.04}],
                  "revisions": -0.01, "markets": -0.05, "model_update": None},
                 {"key": "ne", "label": "Net exports", "contribution": -2.65,
                  "indicator_text": None, "change": None, "tinted": False, "releases": [],
                  "revisions": None, "markets": None, "model_update": None}],
        "bridge_total": 0.99, "components_sum": 0.99, "aggregation": 0.0,
        "today": {"releases": [{"name": "Jobs report", "amount": 0.04, "rows": 1}],
                  "revisions": -0.01, "markets": -0.05, "model_update": None,
                  "aggregation": 0.0, "bridge_change": -0.02, "headline_change": -0.17},
        "also_new": [], "blend": {"bridge": 24, "factor": 28, "kalman": 48},
        "headline": 2.4, "na_rows": [],
    }


def forecast_res():
    """Today's GDP result without the nowcast (Task 18 adds nowcast and nowcast_view)."""
    return {
        "date": "2026-11-13", "warnings": [], "news": [],
        "result": SimpleNamespace(probabilities={"gt_0": 0.81, "gt_1": 0.68, "gt_2": 0.55,
                                                 "gt_3": 0.36}),
        "headline": {"target_quarter": "2026-Q4", "nowcast": 2.4, "nowcast_ci": (-0.7, 5.1),
                     "change": -0.17, "bridge": 1.0, "factor": 2.6, "kalman": 2.9,
                     "calibrated": True, "prob_lt_0": 0.19},
        "components_view": bridge_view(),
    }


def layout_a_res(**kw):
    _, view, nowcast = nowcast_parts(**kw)
    return {**forecast_res(), "nowcast_view": view, "nowcast": nowcast}


FALLBACK_GOLDEN = FIX / "gdp_card_forecast.html"
LAYOUT_A_GOLDEN = FIX / "gdp_card_layout_a.html"


def _section(html: str, start: str, end: str) -> str:
    return html[html.index(start):html.index(end)]


def test_layout_a_golden():
    html = _gdp_card(layout_a_res())
    # Tiles: forecast then nowcast, both with a 90% range (ruling R1/R6).
    assert "Forecast · what BEA will print" in html and "Nowcast · data so far" in html
    assert "90% range −0.7 to 5.1 · P(&lt;0) 19%" in html
    assert "90% range 0.4 to 3.2" in html
    assert "▼0.17 today" in html and "▼0.02 today" in html
    assert "CI" not in html  # the fallback's "90% CI" footer is not in Layout A
    # Order: tiles, bridge/factor/Kalman row, nowcast rows, probability bars.
    marks = ["Forecast · what BEA will print", "Model components",
             "Nowcast by component, pp · today's change", "Consumer services",
             "Nowcast today:", "Growth probabilities"]
    pos = [html.index(m) for m in marks]
    assert pos == sorted(pos)
    assert "Where Q4 growth comes from" not in html  # the bridge block is replaced
    # Under a row only today's new data: the credited release, no standing input line.
    rows_part = _section(html, "Nowcast by component, pp · today's change", "Nowcast today:")
    assert "more" not in rows_part and "Payrolls" not in rows_part and "QTD avg" not in rows_part
    assert "● EIA petroleum stocks (weekly), wk Nov 7 −0.04" in rows_part
    # The collapsed map of each component to its inputs, after the footer lines.
    sources = _section(html, "<details", "</details>")
    assert "<summary" in sources and "Data behind each component" in sources
    assert "Personal income (Sep), Payrolls (Oct)" in sources
    assert "Crude stocks (wk Nov 7), Total petroleum stocks (wk Nov 7)" in sources
    assert html.index("Nowcast backtest MAE") < html.index("<details") < html.index("Growth probabilities")
    assert "revisions −0.01" in html  # housing moved without a new observation
    # The three footer lines.
    assert ("Nowcast today: EIA petroleum stocks (weekly) −0.04 · Jobs report +0.03 · "
            "revisions −0.01 → −0.02<br>") in html
    assert ("Rows sum to the nowcast 1.5% · Forecast 2.4% blends bridge 24% · factor 28% · "
            "Kalman 48%<br>") in html
    assert "Nowcast backtest MAE 1.8 pp · forecast 1.4 pp (2016–, ex-2020) at this horizon" in html
    assert html == LAYOUT_A_GOLDEN.read_text()


def test_card_shows_excluded_rows():
    today = _rows(True)
    for key in ("government", "residential_investment"):
        today[key] = RowOut(float("nan"), {}, {}, [], {}, "")
    t, view, nowcast = nowcast_parts(today_rows=today)
    assert nowcast["status"] == "partial"
    html = _gdp_card({**forecast_res(), "nowcast_view": view, "nowcast": nowcast})
    tile = _section(html, "Nowcast · data so far", "Model components")
    assert "excludes Housing, Government (n/a)" in tile
    # The headline is the sum of the shown rows, never rescaled.
    shown = sum(r["contribution"] for r in view["rows"] if r["contribution"] is not None)
    assert f"{shown:.1f}%" in tile and abs(shown - t.headline.value) < 1e-12
    rows = html.split("<tr")
    for label in ("Housing", "Government"):
        row = next(r for r in rows if f"<div>{label}</div>" in r)
        assert ">n/a</span>" in row
    assert "rescales" not in html
    # Rows that went n/a today get their own footer-1 term.
    assert re.search(r"Nowcast today: [^<]*rows n/a [+−]\d\.\d\d → ", html)


def test_fallback_identical_to_current_card(monkeypatch):
    golden = FALLBACK_GOLDEN.read_text()
    base = forecast_res()
    assert _gdp_card(base) == golden
    assert _gdp_card({**base, "nowcast_view": None, "nowcast": None}) == golden
    _, view, nowcast = nowcast_parts()
    no_footer = {k: v for k, v in view.items() if k != "footer"}
    unlabeled = copy.deepcopy(view)
    del unlabeled["rows"][0]["label"]
    broken = [
        {"nowcast_view": {}, "nowcast": nowcast},
        {"nowcast_view": no_footer, "nowcast": nowcast},
        {"nowcast_view": unlabeled, "nowcast": nowcast},
        {"nowcast_view": {**view, "rows": "x"}, "nowcast": nowcast},
        {"nowcast_view": view},  # no headline dict
        {"nowcast_view": view, "nowcast": {**nowcast, "value": float("nan")}},
        {"nowcast_view": "not a view", "nowcast": nowcast},
    ]
    for extra in broken:
        assert _gdp_card({**base, **extra}) == golden, extra

    def boom(_view):
        raise RuntimeError("render failed")
    monkeypatch.setattr("runner.email_gdp_components.render_nowcast_block", boom)
    assert _gdp_card({**base, "nowcast_view": view, "nowcast": nowcast}) == golden


def _assert_balanced(html: str) -> None:
    """Every opened table/tr/td/div/span/b closes, in order."""
    from html.parser import HTMLParser
    stack, tags = [], ("table", "tr", "td", "div", "span", "b")

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag in tags:
                stack.append(tag)

        def handle_endtag(self, tag):
            if tag in tags:
                assert stack and stack.pop() == tag, tag
    P().feed(html)
    assert not stack, stack


def test_email_safe_markup():
    cards = [_gdp_card(layout_a_res()), _gdp_card(layout_a_res(forecast=None))]
    today = _rows(True)
    today["government"] = RowOut(float("nan"), {}, {}, [], {}, "")
    cards.append(_gdp_card(layout_a_res(today_rows=today)))
    for html in cards:
        for bad in ("display:flex", "flex", "grid", "@media", "<style", "class=", "<script"):
            assert bad not in html, bad
        _assert_balanced(html)
        # Tiles: one table row of two cells (plus a spacer), not inline-block boxes.
        tiles = _section(html, "2026-Q4</span>", "Model components")
        assert tiles.count('<td width="49%"') == 2
        assert "inline-block" not in tiles
        assert "#f0fdfa" in tiles and "#99f6e4" in tiles


def test_teal_ink_only_on_weekly_sources():
    _, view, _ = nowcast_parts()
    html = _gdp_card(layout_a_res())
    inked = re.findall(r'<(?:div|span) style="(?:[^"]*;)?color:#0f766e[;"][^>]*>([^<]*)<', html)
    weekly = [", ".join(r["sources"]["high_frequency"]) for r in view["rows"] if r["sources"]["high_frequency"]]
    assert len(weekly) == 2  # claims; the two EIA series share one line
    # The period pill keeps the card's accent; every other teal-inked element is a weekly input.
    assert inked == ["2026-Q4"] + weekly
    assert html.count("#f0fdfa") == 1 and html.count("#99f6e4") == 1


def test_footer_lines_follow_the_view():
    # R16: footer line 2 only when build_view was given the forecast.
    html = _gdp_card(layout_a_res(forecast=None))
    assert "Rows sum to the nowcast" not in html
    assert "Nowcast today:" in html and "Nowcast backtest MAE" in html
    # No yesterday: the status note is line 1, no today chip on the nowcast tile.
    t = _output(_rows(True))
    a = attr.attribute(attr.build_state(t, CFG), None, CFG)
    view = attr.build_view(t, a, CFG, GATE, None, FORECAST)
    nowcast = {"value": t.headline.value, "change": view["headline_change"], "ci": view["ci"],
               "status": "complete", "missing": [], "target_quarter": "2026-Q4"}
    html = _gdp_card({**forecast_res(), "nowcast_view": view, "nowcast": nowcast})
    assert "No comparison with yesterday available<br>Rows sum to the nowcast" in html
    tile = _section(html, "Nowcast · data so far", "Model components")
    assert "today" not in tile
    # A nowcast for another quarter than the forecast says so.
    html = _gdp_card({**forecast_res(), "nowcast_view": view,
                      "nowcast": {**nowcast, "target_quarter": "2027-Q1"}})
    assert "for 2027-Q1" in _section(html, "Nowcast · data so far", "Model components")
