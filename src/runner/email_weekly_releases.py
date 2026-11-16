"""'This week's releases' section (email-safe HTML).

Formats the view built by ``shared.release_calendar.weekly.build_week_view`` into a table
with inline styles only (no flex, no <style>, no media queries). Actuals stay in neutral
ink; a triangle shows the side of consensus they landed on.
"""
from __future__ import annotations

import html as _html
from datetime import date

from runner.email_render import FAINT, HAIR, INK, MUTED

TODAY_BG = "#f7f8ff"
PAST_BG = "#fafafa"
NOWCAST_INK = "#4338ca"
ARROW = {"up": "▲", "down": "▼"}


def _e(s) -> str:
    return _html.escape(str(s), quote=False)


def _th(label: str, left: bool = False) -> str:
    return (f'<th align="{"left" if left else "right"}" style="font-size:10px;'
            f'letter-spacing:.06em;text-transform:uppercase;color:{FAINT};'
            f'font-weight:600;padding:4px;border-bottom:1px solid {HAIR};'
            f'text-align:{"left" if left else "right"}">{label}</th>')


def _row_html(row: dict, show_day: bool) -> str:
    bg = TODAY_BG if row.get("is_today") else PAST_BG if row.get("is_past") else ""
    base = (f"padding:5px 4px;border-bottom:1px solid #f1f5f9;"
            f"{f'background:{bg};' if bg else ''}")
    num = f"{base}text-align:right;white-space:nowrap"

    day = _e(row["day"]) if show_day else ""
    label = _e(row["label"]) + (" †" if row.get("unconfirmed") else "")
    time = (f' <span style="font-size:10.5px;color:{FAINT}">{_e(row["time"])}</span>'
            if row.get("time") else "")

    def cell(v, color=INK):
        return (f'<td align="right" style="{num};color:{color}">{_e(v) if v else ""}</td>')

    nowcast = row.get("nowcast")
    nc = (f'<td align="right" style="{num};color:{NOWCAST_INK}">{_e(nowcast)}</td>'
          if nowcast else f'<td align="right" style="{num};color:{FAINT}">·</td>')

    actual = row.get("actual")
    arrow = ARROW.get(row.get("direction"))
    act_txt = ""
    if actual:
        act_txt = _e(actual) + (f" {arrow}" if arrow else "")
    act = (f'<td align="right" style="{num};color:{INK};font-weight:600">{act_txt}</td>')

    return (
        '<tr>'
        f'<td align="left" width="44" style="{base}color:{MUTED};font-size:11.5px">{day}</td>'
        f'<td align="left" style="{base}">{label}{time}</td>'
        f'{cell(row.get("last"), FAINT)}{cell(row.get("consensus"))}{nc}{act}'
        '</tr>')


def render_weekly_block(view: dict) -> str:
    rows = view["rows"]
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    try:
        week = date.fromisoformat(view["week_of"]).strftime("%b %-d")
    except (ValueError, TypeError):
        week = str(view.get("week_of", ""))

    body, prev_day = [], None
    for row in rows:
        body.append(_row_html(row, row["date"] != prev_day))
        prev_day = row["date"]

    head = (f'<div style="font-size:15px;font-weight:700;color:{INK}">'
            "This week's releases</div>"
            f'<div style="font-size:11px;color:{FAINT};margin:2px 0 8px">'
            f'Week of {_e(week)} · times ET · actuals fill in as they come out</div>')
    if not rows:
        content = (f'<div style="font-size:12.5px;color:{MUTED};padding:6px 0">'
                   "No major US releases this week</div>")
    else:
        header = ("<tr>" + _th("Day", True) + _th("Release", True) + _th("Last")
                  + _th("Cons.") + _th("Nowcast") + _th("Actual") + "</tr>")
        content = ('<table role="presentation" width="100%" cellpadding="0" '
                   'cellspacing="0" style="border-collapse:collapse;font-size:12.5px;'
                   f'color:{INK}">{header}{"".join(body)}</table>')
        if any(r.get("unconfirmed") for r in rows):
            content += (f'<div style="font-size:11px;color:{MUTED};margin-top:6px">'
                        "† date not yet confirmed by the publisher</div>")
    return (f'<div style="background:#fff;border:1px solid {HAIR};border-radius:10px;'
            f'padding:14px 16px;margin:16px 0 0">{head}{content}</div>')
