"""Tests for the unified email dashboard renderer."""
from runner.email_render import render_dashboard


def _results():
    class News:
        headline_delta = 0.62
        core_delta = 0.33
        items = []
    return {
        "inflation": {
            "date": "2026-08-10",
            "warnings": [],
            "news": News(),
            "headline": {
                "target_month": "2026-08",
                "headline": 4.34, "headline_ci": (3.39, 5.33),
                "core": 3.01, "core_ci": (2.15, 3.92),
                "calibrated": True,
                "threshold_probs": {"prob_gt_3.00": 0.98, "prob_gt_4.00": 0.52},
            },
        },
        "labor": {
            "date": "2026-08-10",
            "warnings": [],
            "headline": {
                "regime": "expansion", "regime_score": 0.10,
                "nfp_forecast": -18.0, "nfp_ci": (-243.0, 267.0),
                "claims_forecast": 212160.0, "claims_ci": (125343.0, 236905.0),
                "unemployment_forecast": 5.8, "unemployment_ci": (5.4, 6.0),
                "calibrated": True,
            },
            "nfp_probs": {"gt_0": 0.75, "gt_100": 0.01},
        },
        "gdp": {
            "date": "2026-08-10",
            "warnings": [],
            "news": [],
            "result": None,
            "headline": {
                "target_quarter": "2026-Q3",
                "nowcast": 1.8, "nowcast_ci": (-1.3, 4.6),
                "bridge": 0.7, "factor": 1.8, "kalman": 2.2,
                "calibrated": True, "prob_lt_0": 0.20,
            },
        },
    }


def test_dashboard_is_client_safe_and_complete():
    html = render_dashboard(_results(), {}, "2026-08-10")
    # No layout primitives that break Outlook/Gmail.
    assert "display:flex" not in html
    assert "@media" not in html
    assert "<style" not in html
    # Core numbers present.
    for token in ("4.34%", "3.01%", "-18K", "5.8%", "212,160", "1.8%"):
        assert token in html
    # Single valid document.
    assert html.count("<body") == 1 and html.count("</body>") == 1


def test_dashboard_degrades_without_email_suppression():
    results = _results()
    results.pop("gdp")
    html = render_dashboard(results, {"gdp": "boom\nValueError: bad"}, "2026-08-10")
    assert "Degraded run" in html
    assert "ValueError: bad" in html
    # Surviving systems still render.
    assert "4.34%" in html and "-18K" in html


def test_dashboard_handles_all_missing():
    html = render_dashboard({}, {"inflation": "x", "labor": "y", "gdp": "z"},
                            "2026-08-10")
    assert html.count("unavailable") == 3


def test_gdp_card_drops_movers_and_shows_today_chip():
    r = _results()
    r["gdp"]["headline"]["change"] = -0.17
    r["gdp"]["components_view"] = {
        "quarter": "Q3", "status": "no_yesterday", "new_quarter": None,
        "rows": [], "bridge_total": 0.7, "components_sum": 0.7,
        "aggregation": 0.0, "today": None, "also_new": [],
        "blend": {}, "headline": 1.8, "na_rows": []}
    html = render_dashboard(r, {}, "2026-08-10")
    gdp = html[html.index('letter-spacing:.01em">GDP<'):]
    assert "What changed today" not in gdp
    assert "\u25bc0.17 today" in gdp
    assert "Where Q3 growth comes from" in gdp


def test_gdp_card_survives_malformed_components_view():
    r = _results()
    r["gdp"]["components_view"] = {
        "quarter": "Q3", "status": "ok", "rows": [
            {"label": "X", "contribution": 1.0,
             "releases": [{"amount": 0.04}]}],
        "bridge_total": 0.7, "headline": 1.8}
    html = render_dashboard(r, {}, "2026-08-10")
    assert "1.8%" in html
    assert "Where Q3 growth comes from" not in html


def _gdp_with(change, status):
    r = _results()
    r["gdp"]["headline"]["change"] = change
    r["gdp"]["components_view"] = {
        "quarter": "Q3", "status": status, "new_quarter": "Q4 2026" if status == "new_quarter" else None,
        "rows": [], "bridge_total": 0.7, "components_sum": 0.7,
        "aggregation": 0.0, "today": None, "also_new": [],
        "blend": {}, "headline": 1.8, "na_rows": []}
    html = render_dashboard(r, {}, "2026-08-10")
    return html[html.index('letter-spacing:.01em">GDP<'):]


def test_today_chip_hidden_for_zero_change():
    assert " today</span>" not in _gdp_with(-0.003, "ok").split("Where Q3")[0]
    assert "\u25bc0.17 today" in _gdp_with(-0.17, "ok")


def test_today_chip_hidden_for_new_quarter():
    assert "0.17 today" not in _gdp_with(-0.17, "new_quarter")


def _weekly(notices=()):
    return {"week_of": "2026-11-16", "notices": list(notices), "rows": [
        {"id": "ppi", "day": "Wed", "date": "2026-11-18", "time": "8:30",
         "label": "PPI, m/m", "last": "0.2%", "consensus": "0.2%", "nowcast": None,
         "actual": None, "direction": None, "unconfirmed": False,
         "is_today": True, "is_past": False}]}


def test_dashboard_places_block_after_notices_before_fed():
    r = _results()
    r["inflation"]["warnings"] = ["stale input"]
    r["fed"] = {"gauge_file": "g.png", "as_of": "2026-08-10"}
    html = render_dashboard(r, {}, "2026-08-10", email=True, weekly_releases=_weekly(["Housing starts date unconfirmed"]))
    i_notice = html.index("Data and model notices")
    i_block = html.index("This week's releases")
    i_fed = html.index("Fed decision monitor")
    assert i_notice < i_block
    assert html.count("Data and model notices") == 1
    assert "stale input" in html and "Housing starts date unconfirmed" in html
    assert i_block < i_fed
    assert i_block < html.index("Inflation")


def test_dashboard_weekly_notices_alone_make_notices_block():
    html = render_dashboard(_results(), {}, "2026-08-10", weekly_releases=_weekly(["n1"]))
    assert "Data and model notices" in html and "n1" in html


def test_dashboard_survives_malformed_view():
    html = render_dashboard(_results(), {}, "2026-08-10", weekly_releases={"rows": "bad"})
    assert "This week&#x27;s releases</div>" not in html
    assert "Macro Nowcast" in html
    assert "This week&#x27;s releases unavailable today" in html


def test_malformed_view_keeps_valid_notices():
    html = render_dashboard(_results(), {}, "2026-08-10",
                            weekly_releases={"rows": "bad", "notices": ["keep me"]})
    assert "keep me" in html
    assert "This week&#x27;s releases unavailable today" in html
    assert "Macro Nowcast" in html


def test_dashboard_without_weekly_releases_unchanged():
    assert "This week's releases" not in render_dashboard(_results(), {}, "2026-08-10")
