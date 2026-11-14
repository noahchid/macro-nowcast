"""Tests for the GDP 'where growth comes from' email block."""
import copy
from pathlib import Path

from runner.email_gdp_components import render_components_block


def _row(key, label, c, ind=None, change=None, tinted=False, releases=(),
         rev=None, mk=None, mu=None):
    return {"key": key, "label": label, "contribution": c, "indicator_text": ind,
            "change": change, "tinted": tinted, "releases": list(releases),
            "revisions": rev, "markets": mk, "model_update": mu}


def _view():
    jr = lambda m, a: {"name": "Jobs report", "month": m, "amount": a}
    return {
        "quarter": "Q4", "status": "ok", "new_quarter": None,
        "rows": [
            _row("bi", "Business investment", 1.27, "Core capex orders +0.9% (Sep)"),
            _row("cs", "Consumer services", 1.10, "Payrolls +119K (Oct)", -0.02, True,
                 [jr("Oct", 0.04)], rev=-0.01, mk=-0.05),
            _row("gov", "Government", 0.38, "Gov't payrolls +22K (Oct)", 0.01, True,
                 [jr("Oct", 0.01)]),
            _row("mk", "Markets only", 0.20, None, -0.03, False, mk=-0.03),
            _row("hs", "Housing", -0.14, "Housing starts 1.31M (Sep)"),
            _row("ne", "Net exports", -2.65, None, -0.31, True,
                 [{"name": "Trade report", "month": "Sep", "amount": -0.31}]),
        ],
        "bridge_total": 0.99, "components_sum": 0.99, "aggregation": 0.0,
        "today": {"releases": [{"name": "Jobs report", "amount": 0.05, "rows": 2},
                               {"name": "Trade report", "amount": -0.31, "rows": 1}],
                  "revisions": -0.01, "markets": -0.05, "model_update": None,
                  "aggregation": 0.001, "bridge_change": -0.24,
                  "headline_change": -0.17},
        "also_new": ["oil", "5-yr breakeven"],
        "blend": {"bridge": 24, "factor": 28, "kalman": 48},
        "headline": 2.4, "na_rows": [],
    }


def test_block_is_client_safe():
    html = render_components_block(_view())
    assert html
    for bad in ("display:flex", "@media", "<style"):
        assert bad not in html


def test_block_copy_and_order():
    html = render_components_block(_view())
    assert "Where Q4 growth comes from · bridge model, pp · today's change" in html
    assert "● Jobs report, Oct +0.04" in html
    assert "● Jobs report, Oct +0.01" in html
    assert "markets &amp; claims −0.05" in html
    assert "Bridge today:" in html
    assert "jobs report +0.05 (2 rows)" in html
    assert "trade report −0.31 (" not in html
    assert "· Headline −0.17" in html
    assert ("Bridge total +0.99 · headline 2.4% blends bridge 24% · "
            "factor 28% · Kalman 48%") in html
    assert "Also new, not in the bridge rows: oil, 5-yr breakeven" in html
    assert "revisions −0.01" in html
    # aggregation 0.001 hidden
    assert "aggregation" not in html
    names = ["Business investment", "Consumer services", "Government",
             "Markets only", "Housing", "Net exports"]
    pos = [html.index(n) for n in names]
    assert pos == sorted(pos)


def test_footer3_shows_aggregation_when_material():
    v = _view()
    v["aggregation"] = 0.07
    v["components_sum"] = 0.92
    html = render_components_block(v)
    assert "Bridge total +0.99 (components +0.92 · aggregation +0.07) · headline" in html


def test_missing_blend_members_omitted():
    v = _view()
    v["blend"] = {"bridge": 50, "kalman": 50}
    html = render_components_block(v)
    assert "blends bridge 50% · Kalman 50%" in html
    assert "factor" not in html


def test_tint_only_on_release_rows():
    html = render_components_block(_view())
    cells = html.split("<tr")
    mk = next(c for c in cells if "Markets only" in c)
    assert "#f7f8ff" not in mk
    cs = next(c for c in cells if "Consumer services" in c)
    assert "#f7f8ff" in cs
    bi = next(c for c in cells if "Business investment" in c)
    assert "#f7f8ff" not in bi


def test_bar_colours_and_widths():
    html = render_components_block(_view())
    assert "#059669" in html and "#dc2626" in html
    assert 'width="100%"' in html  # the largest |c|


def test_degraded_footers():
    v = _view()
    v["status"] = "no_yesterday"
    v["today"] = None
    html = render_components_block(v)
    assert "No comparison with yesterday available" in html
    assert "Business investment" in html
    v2 = copy.deepcopy(_view())
    v2["status"], v2["new_quarter"], v2["today"] = "new_quarter", "Q1 2027", None
    v2["rows"][0]["contribution"] = None
    html2 = render_components_block(v2)
    assert "New quarter: Q1 2027" in html2
    assert "n/a" in html2


def test_none_view_renders_nothing():
    assert render_components_block(None) == ""


def test_na_rows_note_rendered():
    v = _view()
    v["na_rows"] = ["Government", "Housing"]
    html = render_components_block(v)
    assert ("n/a today: Government, Housing (excluded; bridge total rescales the rest)"
            in html)
    assert "n/a today" not in render_components_block(_view())


def test_footer_not_empty_when_all_parts_hidden():
    v = _view()
    v["today"] = {"releases": [], "revisions": None, "markets": None,
                  "model_update": None, "aggregation": 0.0, "bridge_change": 0.0,
                  "headline_change": 0.01}
    html = render_components_block(v)
    assert "Bridge today: no material change → +0.00 · Headline +0.01" in html


FIXTURE = Path(__file__).parent / "fixtures" / "components_block_full.html"


def test_golden_full_view():
    html = render_components_block(_view())
    assert html == FIXTURE.read_text()
