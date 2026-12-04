"""Tests for the global-dashboard brief section of the daily email."""
import json
from datetime import datetime, timedelta, timezone

from runner import global_brief as gb
from runner.email_render import render_dashboard
from runner.report import build_text_report

NOW = datetime(2026, 11, 10, 14, 45, tzinfo=timezone.utc)


def _brief(**over):
    brief = {
        "version": 1,
        "generated_at": "2026-11-10T07:20-05:00",
        "as_of": "2026-11-10",
        "lookback_days": 1,
        "cb": {
            "recent": [{
                "iso3": "BRA", "country": "Brazil", "cb_code": "BCB",
                "cb_name": "Banco Central do Brasil", "meeting_date": "2026-11-09",
                "actual_bps": 0, "consensus_bps": -25,
                "consensus_gap_bps": 25,
                "rate": 13.75, "flag": "hawkish surprise of 25bp vs expected",
                "detail": "hold; expected cut 25bp",
            }],
            "today": [],
            "upcoming": [{
                "iso3": "USA", "country": "United States", "cb_code": "FED",
                "cb_name": "Federal Reserve", "meeting_date": "2026-11-12",
                "days_away": 2, "expected_bps": 25, "expected": "hike 25bp",
                "expected_basis": "market", "expected_source": "CME FedWatch",
                "expected_prob": 91.4,
            }, {
                "iso3": "AUS", "country": "Australia", "cb_code": "RBA",
                "cb_name": "Reserve Bank of Australia", "meeting_date": "2026-11-13",
                "days_away": 3, "expected_bps": None, "expected": None,
                "expected_basis": None, "expected_source": None, "expected_prob": None,
            }],
        },
        "data": [{
            "iso3": "GBR", "country": "United Kingdom", "tier": 1,
            "metric": "cpi_yoy", "label": "CPI YoY", "period": "Oct 2026",
            "value": 3.8, "prev": 3.2, "delta": 0.6,
        }],
        "headlines": [{
            "title": "Ceasefire collapses <as> fighting resumes", "url": "https://x/1",
            "sources": ["BBC", "NYT"], "countries": ["UKR"], "topic": "conflict",
            "published": "2026-11-09T22:00+00:00",
        }],
        "active_countries": ["BRA", "GBR", "UKR", "USA"],
        "iso2": {"BRA": "BR", "GBR": "GB", "UKR": "UA", "USA": "US"},
    }
    brief.update(over)
    return brief


def _write(tmp_path, brief):
    p = tmp_path / "global_brief.json"
    p.write_text(json.dumps(brief))
    return p


def test_load_fresh_brief(tmp_path):
    view = gb.load_brief(_write(tmp_path, _brief()), now=NOW)
    assert view["status"] == "ok"
    assert round(view["age_hours"], 1) == 2.4


def test_load_flags_stale_missing_and_invalid(tmp_path):
    old = (NOW - timedelta(hours=40)).isoformat()
    assert gb.load_brief(_write(tmp_path, _brief(generated_at=old)), now=NOW)["status"] == "stale"
    assert gb.load_brief(tmp_path / "nope.json", now=NOW)["status"] == "missing"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert gb.load_brief(bad, now=NOW)["status"] == "invalid"
    assert gb.load_brief(_write(tmp_path, _brief(version=99)), now=NOW)["status"] == "invalid"


def test_html_card_shows_only_active_items_and_escapes():
    html = gb.html_card(gb.view_from_brief(_brief(), age_hours=2.0))
    assert "Banco Central do Brasil" in html and "Federal Reserve" in html
    # no commentary bubbles, topic tags or activity counter
    for noise in ("hawkish surprise", "potential surprise", "countries active", "conflict"):
        assert noise not in html.lower()
    assert "United Kingdom" in html and "3.80%" in html
    assert "&lt;as&gt;" in html and "<as>" not in html
    assert 'href="https://x/1"' in html
    for tag in ("<style", "display:flex", "display:grid"):
        assert tag not in html


def test_html_card_quiet_day():
    empty = _brief(cb={"recent": [], "today": [], "upcoming": []}, data=[],
                   headlines=[], active_countries=[])
    html = gb.html_card(gb.view_from_brief(empty, age_hours=1.0))
    assert "Quiet" in html


def test_stale_card_hides_old_content():
    view = gb.view_from_brief(_brief(), age_hours=40.0)
    assert view["status"] == "stale"
    html = gb.html_card(view)
    assert "Federal Reserve" not in html and "not refreshed" in html


def test_text_section_lists_items():
    text = gb.text_section(gb.view_from_brief(_brief(), age_hours=2.0))
    assert "GLOBAL" in text and "Brazil" in text and "FED" in text
    assert "United Kingdom CPI YoY Oct 2026: 3.80%" in text
    assert "Ceasefire collapses" in text


def test_email_and_text_report_put_section_last():
    view = gb.view_from_brief(_brief(), age_hours=2.0)
    html = render_dashboard({}, {"inflation": "x", "labor": "y", "gdp": "z"},
                            "2026-11-10", email=True, global_brief=view)
    assert "Banco Central do Brasil" in html
    assert html.index("Banco Central do Brasil") > html.index("GDP")  # bottom card
    text = build_text_report({}, {"inflation": "x"}, "2026-11-10", global_brief=view)
    assert text.index("GLOBAL") > text.index("SUMMARY")
    assert text.index("GLOBAL") < text.index("FULL REPORT")


def test_email_unchanged_without_brief():
    a = render_dashboard({}, {"inflation": "x"}, "2026-11-10")
    b = render_dashboard({}, {"inflation": "x"}, "2026-11-10", global_brief=None)
    assert a == b


def test_card_has_flags_colors_and_decision_scorecard():
    html = gb.html_card(gb.view_from_brief(_brief(), age_hours=2.0))
    for flag in ("\U0001F1E7\U0001F1F7", "\U0001F1EC\U0001F1E7", "\U0001F1FA\U0001F1E6"):
        assert flag in html  # BR, GB, UA
    assert "Actual" in html and "Consensus" in html and "Gap" in html
    assert "+25bp" in html  # hawkish gap vs consensus


def test_flag_helper_handles_missing_codes():
    assert gb.flag_emoji("US") == "\U0001F1FA\U0001F1F8"
    assert gb.flag_emoji(None) == "" and gb.flag_emoji("X") == ""


def test_data_row_shows_consensus_when_present():
    brief = _brief()
    brief["data"][0].update(consensus=3.6, surprise=0.2)
    html = gb.html_card(gb.view_from_brief(brief, age_hours=2.0))
    assert "3.60%" in html and "+0.20pp" in html
    text = gb.text_section(gb.view_from_brief(brief, age_hours=2.0))
    assert "cons 3.60%" in text


def _ecb_brief():
    drivers = [
        {"iso3": "EMU", "code": "EA", "country": "Euro Area", "cpi_yoy": 4.0, "cpi_period": "Oct 2026",
         "gdp_yoy": 1.3, "gdp_period": "Q3 2026", "unemployment": None},
        {"iso3": "DEU", "code": "DE", "country": "Germany", "cpi_yoy": 2.8, "cpi_period": "Oct 2026",
         "gdp_yoy": 1.1, "gdp_period": "Q3 2026", "unemployment": 4.1,
         "unemployment_period": "Oct 2026"},
        {"iso3": "FRA", "code": "FR", "country": "France", "cpi_yoy": 3.7, "cpi_period": "Oct 2026",
         "gdp_yoy": -0.2, "gdp_period": "Q3 2026", "unemployment": 8.3,
         "unemployment_period": "Oct 2026"},
    ]
    ecb = {"iso3": "EMU", "country": "Euro Area", "cb_code": "ECB",
           "cb_name": "European Central Bank", "meeting_date": "2026-11-14", "days_away": 4,
           "expected_bps": 0, "expected": "hold", "expected_basis": "survey",
           "expected_source": "ECB SMA", "expected_prob": None, "drivers": drivers}
    return _brief(cb={"recent": [], "today": [], "upcoming": [ecb]})


def test_upcoming_rows_show_the_expected_move_not_a_model_call():
    html = gb.html_card(gb.view_from_brief(_brief(), age_hours=2.0))
    assert "Expected" in html and "hike 25bp" in html and "market 91%" in html
    assert "no market or survey" in html  # RBA: nothing to anchor on
    for gone in ("Our call", "conf.", "we called"):
        assert gone not in html
    text = gb.text_section(gb.view_from_brief(_brief(), age_hours=2.0))
    assert "FED (United States) Thu Nov 12: expected hike 25bp (market 91%)" in text
    assert "RBA (Australia) Fri Nov 13: no market or survey expectation" in text
    assert "called" not in text and "conf" not in text


def test_old_v1_rows_render_without_a_call():
    old = _brief(cb={"recent": [], "today": [], "upcoming": [{
        "iso3": "USA", "country": "United States", "cb_code": "FED", "cb_name": "Federal Reserve",
        "meeting_date": "2026-11-12", "days_away": 2, "call_bps": 0, "call": "hold",
        "confidence": 76, "consensus_bps": 0}]})
    html = gb.html_card(gb.view_from_brief(old, age_hours=2.0))
    assert "76%" not in html and "Our call" not in html


def test_ecb_row_lists_member_drivers():
    view = gb.view_from_brief(_ecb_brief(), age_hours=2.0)
    html = gb.html_card(view)
    assert html.count("European Central Bank") == 1
    for bit in ("Inflation", "EA 4.0", "DE 2.8", "FR 3.7", "GDP", "FR -0.2", "Unemployment", "FR 8.3"):
        assert bit in html
    text = gb.text_section(view)
    assert "    Inflation (Oct 2026): EA 4.0 \u00b7 DE 2.8 \u00b7 FR 3.7" in text
    assert "    Unemployment (Oct 2026): DE 4.1 \u00b7 FR 8.3" in text


def test_feed_warnings_are_shown():
    brief = _brief(warnings=["Fed market pricing refresh failed (exit 2)"])
    html = gb.html_card(gb.view_from_brief(brief, age_hours=2.0))
    assert "Fed market pricing refresh failed (exit 2)" in html
    text = gb.text_section(gb.view_from_brief(brief, age_hours=2.0))
    assert "  ! Fed market pricing refresh failed (exit 2)" in text


def test_quiet_day_still_shows_feed_warnings():
    quiet = _brief(cb={"recent": [], "today": [], "upcoming": []}, data=[], headlines=[],
                   active_countries=[], warnings=["Fed market pricing refresh failed (exit 2)"])
    html = gb.html_card(gb.view_from_brief(quiet, age_hours=1.0))
    assert "Quiet" in html and "refresh failed" in html
    text = gb.text_section(gb.view_from_brief(quiet, age_hours=1.0))
    assert "Quiet day" in text and "refresh failed" in text
