"""Tests for the 'This week's releases' email block."""
import re
from pathlib import Path

from runner.email_render import render_dashboard
from runner.email_weekly_releases import render_weekly_block

FIXTURE = Path(__file__).parent / "fixtures" / "weekly_releases_block.html"


def _row(id, day, date, time, label, last=None, cons=None, nowcast=None, actual=None,
         direction=None, unconfirmed=False, is_today=False, is_past=False):
    return {"id": id, "day": day, "date": date, "time": time, "label": label,
            "last": last, "consensus": cons, "nowcast": nowcast, "actual": actual,
            "direction": direction, "unconfirmed": unconfirmed,
            "is_today": is_today, "is_past": is_past}


VIEW = {
    "week_of": "2026-11-16",
    "rows": [
        _row("cpi", "Tue", "2026-11-17", "8:30", "CPI, m/m", "0.3%", "0.3%", "0.36%",
             "0.4%", "up", is_past=True),
        _row("core", "Tue", "2026-11-17", "8:30", "Core CPI, m/m", "0.3%", "0.3%",
             "0.28%", "0.3%", None, is_past=True),
        _row("ppi", "Wed", "2026-11-18", "8:30", "PPI, m/m", "0.2%", "0.2%", None,
             None, is_today=True),
        _row("retail", "Thu", "2026-11-19", "8:30", "Retail sales, m/m", "0.8%", "0.2%"),
        _row("claims", "Thu", "2026-11-19", "8:30", "Initial claims", "200K", "198K",
             "203K"),
        _row("hs", "Fri", "2026-11-20", "8:30", "Housing starts", "1.22M", "1.25M",
             unconfirmed=True),
        _row("umich", "Fri", "2026-11-20", "10:00", "UMich sentiment, prelim", "53.6",
             "54.0", actual="52.9", direction="down"),
    ],
    "notices": [],
}


def test_block_is_email_safe():
    html = render_weekly_block(VIEW)
    assert html
    assert not re.search(r"display:\s*flex|@media|<style", html)


def test_golden_snapshot():
    assert render_weekly_block(VIEW) == FIXTURE.read_text()


def test_copy():
    html = render_weekly_block(VIEW)
    assert "This week's releases" in html
    assert "Week of Nov 16 · times ET · actuals fill in as they come out" in html
    for h in ("Day", "Release", "Last", "Cons.", "Nowcast", "Actual"):
        assert f">{h}</th>" in html
    assert "† date not yet confirmed by the publisher" in html
    assert "Housing starts †" in html


def test_no_footnote_when_all_confirmed():
    v = {**VIEW, "rows": [r for r in VIEW["rows"] if not r["unconfirmed"]]}
    html = render_weekly_block(v)
    assert "†" not in html


def test_day_only_on_first_row_of_day():
    html = render_weekly_block(VIEW)
    for d in ("Tue", "Wed", "Thu", "Fri"):
        assert html.count(f">{d}<") == 1


def test_missing_nowcast_dot():
    html = render_weekly_block(VIEW)
    assert html.count(">·<") == 4  # ppi, retail, hs, umich


def test_empty_week_line():
    html = render_weekly_block({"week_of": "2026-11-23", "rows": [], "notices": []})
    assert "No major US releases this week" in html
    assert "<th" not in html


def test_actual_neutral_with_arrow():
    html = render_weekly_block(VIEW)
    assert "▲" in html and "▼" in html
    assert "#dc2626" not in html.lower() and "#059669" not in html.lower()


def test_row_tints():
    html = render_weekly_block(VIEW)
    assert "#f7f8ff" in html and "#fafafa" in html and "#4338ca" in html


def test_html_escaped():
    v = {"week_of": "2026-11-16", "notices": [],
         "rows": [_row("x", "Mon", "2026-11-16", "8:30", "A <b>&", last="<l>", cons="<c>",
                       nowcast="<n>", actual="<a>")]}
    html = render_weekly_block(v)
    assert "A &lt;b&gt;&amp;" in html
    for t in ("l", "c", "n", "a"):
        assert f"&lt;{t}&gt;" in html and f"<{t}>" not in html
