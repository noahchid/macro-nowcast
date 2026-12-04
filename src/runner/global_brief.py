"""
global_brief.py — "Global" section of the daily email
=====================================================
The global macro dashboard (private macro-research, built by global-brief.yml)
publishes a small JSON brief as the `global-brief` release asset in the private
data repo; the daily workflow downloads it to results/global_brief.json before
the nowcast runs.

The brief is event-driven: it lists only central banks with recent/today/
upcoming decisions, data prints first seen since the last email, and a few
politics/conflict headlines. For upcoming decisions it shows the expected move
from fresh market pricing or a survey, never the macro model's own call. The
ECB row adds member-country drivers. A missing or stale brief yields a one-line
note instead of the section — it never blocks or degrades the email.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

from shared.paths import ROOT

BRIEF_PATH = ROOT / "results" / "global_brief.json"
SUPPORTED_VERSION = 1
MAX_AGE_HOURS = 36  # one missed local run is tolerated; two are not
MAX_DATA_ROWS = 8
ACCENT = "#7c3aed"

# Higher CPI / unemployment is "bad" (red), higher GDP is "good" (green).
_HIGHER_IS_BAD = {"cpi_yoy": True, "unemployment": True, "gdp_yoy": False}


def view_from_brief(brief: dict, age_hours: float) -> dict:
    status = "ok" if age_hours <= MAX_AGE_HOURS else "stale"
    return {"status": status, "brief": brief, "age_hours": age_hours}


def load_brief(path: Path = BRIEF_PATH, now: datetime | None = None) -> dict:
    """Return {"status": ok|stale|missing|invalid, "brief", "age_hours"}."""
    now = now or datetime.now(timezone.utc)
    path = Path(path)
    if not path.exists():
        return {"status": "missing", "brief": None, "age_hours": None}
    try:
        brief = json.loads(path.read_text(encoding="utf-8"))
        if brief.get("version") != SUPPORTED_VERSION:
            raise ValueError(f"unsupported brief version {brief.get('version')!r}")
        generated = datetime.fromisoformat(brief["generated_at"])
        if generated.tzinfo is None:
            generated = generated.replace(tzinfo=timezone.utc)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"status": "invalid", "brief": None, "age_hours": None, "error": str(exc)}
    age = (now - generated).total_seconds() / 3600
    return view_from_brief(brief, age)


# ── formatting helpers ─────────────────────────────────────────────────────

def _bp(v, plus=True) -> str:
    if v is None:
        return "n/a"
    v = int(v)
    return f"{'+' if plus and v > 0 else ''}{v}bp"


def _action(bps) -> str:
    if bps is None:
        return "n/a"
    bps = int(bps)
    return f"hike {bps}bp" if bps > 0 else (f"cut {-bps}bp" if bps < 0 else "hold")


def _day(iso: str) -> str:
    try:
        return date.fromisoformat(str(iso)[:10]).strftime("%a %b %-d")
    except ValueError:
        return str(iso)


def _cb_label(row: dict) -> str:
    name = row.get("cb_name") or row.get("cb_code") or ""
    country = row.get("country")
    if country and country not in name and row.get("cb_code") != "ECB":
        return f"{name} ({country})"
    return name


def _expected_basis(row: dict) -> str:
    """'market 91%' or 'survey': where an upcoming row's expected move comes from."""
    basis = row.get("expected_basis") or "consensus"
    prob = row.get("expected_prob")
    return f"{basis} {float(prob):.0f}%" if prob is not None else basis


def _upcoming_detail(row: dict) -> str:
    if row.get("expected_bps") is None:
        return "no market or survey expectation"
    return f"expected {_action(row['expected_bps'])} ({_expected_basis(row)})"


_DRIVER_LINES = (("cpi_yoy", "cpi_period", "Inflation"),
                 ("gdp_yoy", "gdp_period", "GDP growth"),
                 ("unemployment", "unemployment_period", "Unemployment"))


def _driver_lines(row: dict) -> list[tuple[str, str, str]]:
    """[(label, period, 'EA 4.0 · DE 2.8')] from a shared bank's member data."""
    out = []
    for key, period_key, label in _DRIVER_LINES:
        vals = [(d.get("code") or d.get("iso3"), d[key], d.get(period_key))
                for d in row.get("drivers") or [] if d.get(key) is not None]
        if not vals:
            continue
        periods = {p for _, _, p in vals if p}
        period = periods.pop() if len(periods) == 1 else ""
        out.append((label, period, " \u00b7 ".join(f"{c} {float(v):.1f}" for c, v, _ in vals)))
    return out


# Section / semantic colours (email-safe hex, readable on white).
SECTION_COLORS = {"cb": "#7c3aed", "data": "#0369a1", "headlines": "#be123c"}
HIKE, CUT, HOLD = "#dc2626", "#059669", "#475569"


def flag_emoji(iso2) -> str:
    """Regional-indicator flag (renders in Gmail/Apple Mail; letters elsewhere)."""
    if not iso2 or len(str(iso2)) != 2 or not str(iso2).isalpha():
        return ""
    return "".join(chr(0x1F1E6 + ord(ch) - ord("A")) for ch in str(iso2).upper())


def _action_color(bps) -> str:
    if bps is None:
        return HOLD
    return HIKE if int(bps) > 0 else (CUT if int(bps) < 0 else HOLD)


def _gap_color(bps) -> str:
    """Positive gap = more hawkish than expected (red); negative = dovish (green)."""
    if bps is None or int(bps) == 0:
        return HOLD
    return HIKE if int(bps) > 0 else CUT


def _unavailable_reason(view: dict) -> str | None:
    status = view.get("status")
    if status == "missing":
        return "Global brief unavailable — the local dashboard has not published one."
    if status == "invalid":
        return "Global brief unreadable — skipped."
    if status == "stale":
        brief = view.get("brief") or {}
        return (f"Global brief not refreshed since {brief.get('as_of', 'n/a')} "
                f"({view.get('age_hours', 0):.0f}h old) — the local dashboard run was missed.")
    return None


# ── HTML ───────────────────────────────────────────────────────────────────

def html_card(view: dict | None) -> str:
    from runner.email_render import (FAINT, HAIR, INK, MUTED, UP, DOWN,
                                     _card, _delta_chip, _esc, _num)
    if not view:
        return ""
    reason = _unavailable_reason(view)
    if reason:
        return (f'<div style="font-size:12px;color:{MUTED};background:#fff;border:1px dashed {HAIR};'
                f'border-radius:10px;padding:10px 14px;margin:0 0 16px">{_esc(reason)}</div>')

    brief = view["brief"]
    cb = brief.get("cb") or {}
    data = brief.get("data") or []
    heads = brief.get("headlines") or []
    iso2 = brief.get("iso2") or {}

    def flag(iso3):
        f = flag_emoji(iso2.get(iso3))
        return f"{f}&nbsp;" if f else ""

    def label(text, color):
        return (f'<div style="margin:16px 0 6px;border-left:3px solid {color};padding-left:8px;'
                f'font-size:11px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;'
                f'color:{color}">{_esc(text)}</div>')

    def chip(text, color):
        return (f'<span style="display:inline-block;background:{color}1a;color:{color};'
                f'font-size:12px;font-weight:700;padding:2px 8px;border-radius:6px;'
                f'white-space:nowrap">{_esc(text)}</span>')

    def row(left, right):
        return (f'<tr><td style="border-top:1px solid {HAIR};padding:8px 8px 8px 0;font-size:13px;'
                f'color:{INK};vertical-align:top">{left}</td>'
                f'<td style="border-top:1px solid {HAIR};padding:8px 0;font-size:12px;color:{MUTED};'
                f'text-align:right;vertical-align:top">{right}</td></tr>')

    def table(rows):
        return ('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
                f'style="border-collapse:collapse">{"".join(rows)}</table>')

    def stat(label_text, value_html):
        return (f'<td style="padding:0 0 0 14px;text-align:right;vertical-align:top;white-space:nowrap">'
                f'<div style="font-size:9px;letter-spacing:.07em;text-transform:uppercase;color:{FAINT}">'
                f'{_esc(label_text)}</div><div style="margin-top:2px">{value_html}</div></td>')

    def stats(cells):
        return ('<table role="presentation" align="right" cellpadding="0" cellspacing="0" '
                f'style="border-collapse:collapse"><tr>{"".join(cells)}</tr></table>')

    def gap_html(bps):
        if bps is None:
            return f'<span style="color:{FAINT}">\u2014</span>'
        color = _gap_color(bps)
        return f'<b style="color:{color};font-size:13px">{_esc(_bp(bps) if bps else "0bp")}</b>'

    def name_cell(r, sub):
        return (f'{flag(r.get("iso3"))}<b>{_esc(_cb_label(r))}</b><br>'
                f'<span style="color:{FAINT};font-size:11px">{_esc(sub)}</span>')

    warn_html = "".join(
        f'<div style="font-size:12px;color:#b45309;margin:8px 0 0">\u26a0 {_esc(w)}</div>'
        for w in brief.get("warnings") or [])
    inner = ""
    cb_rows = []
    for r in cb.get("recent") or []:
        actual = r.get("actual_bps")
        actual_html = (chip(_action(actual), _action_color(actual)) if actual is not None
                       else f'<span style="color:{FAINT};font-size:12px">pending</span>')
        cons = r.get("consensus_bps")
        cons_html = (f'<span style="color:{INK};font-size:13px">{_esc(_action(cons))}</span>'
                     if cons is not None else f'<span style="color:{FAINT}">\u2014</span>')
        right = stats([stat("Actual", actual_html), stat("Consensus", cons_html),
                       stat("Gap", gap_html(r.get("consensus_gap_bps")))])
        cb_rows.append(row(name_cell(r, f'decided {_day(r.get("meeting_date"))}'), right))
    for bucket, when in (("today", lambda r: "decision today"),
                         ("upcoming", lambda r: f'{_day(r.get("meeting_date"))} \u00b7 in {r.get("days_away")}d')):
        for r in cb.get(bucket) or []:
            exp = r.get("expected_bps")
            note = _expected_basis(r) if exp is not None else "no market or survey"
            exp_html = ((chip(_action(exp), _action_color(exp)) if exp is not None
                         else f'<span style="color:{FAINT}">\u2014</span>')
                        + f'<div style="font-size:11px;color:{FAINT};margin-top:2px">{_esc(note)}</div>')
            cb_rows.append(row(name_cell(r, when(r)), stats([stat("Expected", exp_html)])))
            lines = _driver_lines(r)
            if lines:
                body = "<br>".join(
                    f'<b style="color:{INK}">{_esc(label)}</b>'
                    + (f' <span style="color:{FAINT}">{_esc(period)}</span>' if period else "")
                    + f'&nbsp; {_esc(vals)}' for label, period, vals in lines)
                cb_rows.append(f'<tr><td colspan="2" style="padding:0 0 8px 0;font-size:11px;'
                               f'line-height:1.6;color:{MUTED}">{body}</td></tr>')
    if cb_rows:
        inner += label("Central banks", SECTION_COLORS["cb"]) + table(cb_rows)

    if data:
        rows = []
        for p in data[:MAX_DATA_ROWS]:
            bad = _HIGHER_IS_BAD.get(p.get("metric"), True)
            cells = [stat("Actual", f'<b style="color:{INK};font-size:13px">'
                                    f'{_num(p.get("value"), ".2f", "%")}</b>')]
            if p.get("consensus") is not None:
                surprise = p.get("surprise")
                s_color = MUTED if not surprise else ((UP if bad else DOWN) if surprise > 0 else (DOWN if bad else UP))
                cells += [stat("Consensus", f'<span style="color:{INK};font-size:13px">'
                                            f'{_num(p.get("consensus"), ".2f", "%")}</span>'),
                          stat("Gap", f'<b style="color:{s_color};font-size:13px">'
                                      f'{_num(surprise, ".2f", "pp", plus=True)}</b>')]
            cells.append(stat("vs prior", _delta_chip(p.get("delta"), "pp", UP if bad else DOWN)))
            left = (f'{flag(p.get("iso3"))}<b>{_esc(p.get("country"))}</b><br>'
                    f'<span style="color:{FAINT};font-size:11px">{_esc(p.get("label"))} \u00b7 '
                    f'{_esc(p.get("period"))}</span>')
            rows.append(row(left, stats(cells)))
        more = len(data) - MAX_DATA_ROWS
        inner += label("New data", SECTION_COLORS["data"]) + table(rows)
        if more > 0:
            inner += f'<div style="font-size:11px;color:{FAINT};margin-top:4px">+{more} more on the dashboard</div>'

    if heads:
        items = []
        for h in heads:
            flags = " ".join(flag_emoji(iso2.get(i)) or _esc(i) for i in h.get("countries") or [])
            meta = _esc(", ".join(h.get("sources") or [])) + (f" \u00b7 {flags}" if flags else "")
            link = (f'<a href="{_esc(h["url"])}" style="color:{INK};text-decoration:none">'
                    f'{_esc(h.get("title"))}</a>') if h.get("url") else _esc(h.get("title"))
            items.append(f'<tr><td style="border-top:1px solid {HAIR};'
                         f'padding:7px 0;font-size:13px">{link}'
                         f'<div style="font-size:11px;color:{FAINT};margin-top:3px">{meta}</div></td></tr>')
        inner += label("Headlines", SECTION_COLORS["headlines"]) + table(items)

    if not inner:
        inner = (f'<div style="margin-top:8px;font-size:13px;color:{MUTED}">Quiet day — no central-bank '
                 'decisions, new data prints or major political headlines since the last email.</div>')

    try:
        stamp = datetime.fromisoformat(brief["generated_at"]).strftime("%a %-I:%M %p")
    except (KeyError, TypeError, ValueError):
        stamp = "n/a"
    footer = (f'<div style="margin-top:12px;font-size:11px;color:{FAINT}">Global dashboard \u00b7 '
              f'{_esc(stamp)}</div>')
    return _card("global", "GLOBAL", "", ACCENT, warn_html + inner + footer)


# ── plain text ─────────────────────────────────────────────────────────────

def text_section(view: dict | None) -> str:
    if not view:
        return ""
    reason = _unavailable_reason(view)
    if reason:
        return f"GLOBAL\n  {reason}"
    brief = view["brief"]
    cb = brief.get("cb") or {}
    lines = ["GLOBAL"] + [f"  ! {w}" for w in brief.get("warnings") or []]

    def drivers(r):
        for label, period, vals in _driver_lines(r):
            lines.append(f"    {label}{f' ({period})' if period else ''}: {vals}")

    for r in cb.get("recent") or []:
        actual = _action(r["actual_bps"]) if r.get("actual_bps") is not None else "pending"
        gap = _bp(r["consensus_gap_bps"]) if r.get("consensus_gap_bps") is not None else "n/a"
        lines.append(f"  {r.get('cb_code')} ({r.get('country')}) decided {r.get('meeting_date')}: "
                     f"actual {actual} | consensus {_action(r.get('consensus_bps'))} | gap {gap}")
    for r in cb.get("today") or []:
        lines.append(f"  {r.get('cb_code')} ({r.get('country')}) decides TODAY: {_upcoming_detail(r)}")
        drivers(r)
    for r in cb.get("upcoming") or []:
        lines.append(f"  {r.get('cb_code')} ({r.get('country')}) {_day(r.get('meeting_date'))}: "
                     f"{_upcoming_detail(r)}")
        drivers(r)
    for p in (brief.get("data") or [])[:MAX_DATA_ROWS]:
        delta = "" if p.get("delta") is None else f" ({p['delta']:+.2f}pp)"
        cons = ""
        if p.get("consensus") is not None:
            cons = f" | cons {p['consensus']:.2f}%"
            if p.get("surprise") is not None:
                cons += f" | gap {p['surprise']:+.2f}pp"
        lines.append(f"  {p.get('country')} {p.get('label')} {p.get('period')}: "
                     f"{p.get('value'):.2f}%{cons}{delta}")
    for h in brief.get("headlines") or []:
        lines.append(f"  * {h.get('title')} ({', '.join(h.get('sources') or [])})")
    if len(lines) == 1 + len(brief.get("warnings") or []):
        lines.append("  Quiet day — nothing new since the last email.")
    return "\n".join(lines)
