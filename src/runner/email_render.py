"""
email_render.py — Unified macro-nowcast email dashboard
========================================================
Renders ONE cohesive, email-client-robust HTML dashboard from the structured
per-system daily results. Design constraints (deliberate, for deliverability):

  * Table-based layout only — no flexbox/grid (Outlook's Word engine and many
    webmail clients drop them).
  * All CSS inline — <style> blocks and media queries are stripped by Gmail and
    others.
  * Single fluid column capped at 640px — renders the same on desktop/mobile
    without media queries.
  * Progressive enhancement (border-radius, subtle borders) degrades cleanly.

The rich per-system HTML reports are still written to results/reports/ for the
archive; the email itself is this uniform dashboard so all three systems share
one visual language.
"""
from __future__ import annotations

import html as _html
import logging
import math
from datetime import date

# --- palette ---------------------------------------------------------------
INK = "#0f172a"
MUTED = "#64748b"
FAINT = "#94a3b8"
HAIR = "#e2e8f0"
TRACK = "#eef2f7"
PAGE = "#eef1f5"
CARD = "#ffffff"
UP = "#dc2626"
DOWN = "#059669"
GOOD = "#059669"
WARN_BG = "#fffbeb"
WARN_BD = "#f59e0b"
WARN_TX = "#92400e"
ERR_BG = "#fef2f2"
ERR_BD = "#dc2626"
ERR_TX = "#b91c1c"

ACCENT = {"inflation": "#b45309", "labor": "#2563eb", "gdp": "#0f766e"}
SANS = ("-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,"
        "sans-serif")


def _finite(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _num(v, fmt=".2f", suffix="", plus=False):
    if not _finite(v):
        return "n/a"
    spec = f"{'+' if plus else ''}{fmt}"
    return f"{float(v):{spec}}{suffix}"


def _ci(ci, fmt=".2f", suffix=""):
    if not ci or not _finite(ci[0]) or not _finite(ci[1]):
        return ""
    return f"{float(ci[0]):{fmt}}{suffix} \u2013 {float(ci[1]):{fmt}}{suffix}"


def _esc(s) -> str:
    return _html.escape(str(s))


def _delta_chip(delta, suffix="pp", higher_is=UP):
    if not _finite(delta):
        return ""
    color = higher_is if float(delta) > 0 else (DOWN if higher_is == UP else UP)
    if abs(float(delta)) < 5e-3:
        color = MUTED
    arrow = "\u25b2" if float(delta) > 0 else ("\u25bc" if float(delta) < 0 else "\u2022")
    return (f'<span style="color:{color};font-weight:700;font-size:12px">'
            f'{arrow} {_num(delta, ".2f", suffix, plus=True)}</span>')


def _bar(label, pct, color=INK):
    p = max(0, min(100, round(float(pct) * 100))) if _finite(pct) else 0
    right = 100 - p
    fill = (f'<td style="background:{color};height:8px;line-height:8px;'
            f'font-size:0;width:{p}%;border-radius:6px">&nbsp;</td>') if p else ""
    rest = (f'<td style="line-height:8px;font-size:0;width:{right}%">&nbsp;</td>'
            if right else "")
    return (
        '<tr>'
        f'<td style="font-size:12px;color:{MUTED};padding:4px 10px 4px 0;'
        f'white-space:nowrap">{_esc(label)}</td>'
        '<td style="padding:4px 0;width:100%">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        f'style="border-collapse:collapse;background:{TRACK};border-radius:6px">'
        f'<tr>{fill}{rest}</tr></table></td>'
        f'<td style="font-size:12px;font-weight:700;color:{INK};text-align:right;'
        f'padding:4px 0 4px 10px;white-space:nowrap">{p}%</td>'
        '</tr>'
    )


def _bars_block(title, rows):
    body = "".join(_bar(lbl, pct, col) for lbl, pct, col in rows if _finite(pct))
    if not body:
        return ""
    return (
        f'<div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
        f'color:{FAINT};margin:14px 0 6px">{_esc(title)}</div>'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        f'style="border-collapse:collapse">{body}</table>'
    )


def _tile(label, value, sub=""):
    return (
        '<td width="50%" valign="top" style="padding:6px">'
        f'<div style="background:#f8fafc;border:1px solid {HAIR};border-radius:10px;'
        'padding:14px 16px">'
        f'<div style="font-size:10px;letter-spacing:.07em;text-transform:uppercase;'
        f'color:{FAINT}">{_esc(label)}</div>'
        f'<div style="font-size:30px;line-height:1.05;font-weight:800;color:{INK};'
        f'margin-top:4px">{value}</div>'
        f'<div style="margin-top:6px;font-size:12px;color:{MUTED}">{sub}</div>'
        '</div></td>'
    )


def _tiles_row(tiles):
    cells = "".join(tiles)
    return ('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            f'style="border-collapse:collapse"><tr>{cells}</tr></table>')


def _movers_table(header, rows):
    if not rows:
        return ""
    trs = []
    for label, delta, dsfx, contrib, higher_is in rows:
        trs.append(
            f'<tr><td style="border-top:1px solid {HAIR};padding:6px 8px 6px 0;'
            f'font-size:13px;color:{INK}">{_esc(label)}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:6px 0;text-align:right;'
            f'white-space:nowrap">{_delta_chip(delta, dsfx, higher_is)}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:6px 0 6px 10px;'
            f'text-align:right;white-space:nowrap;color:{MUTED};font-size:12px">'
            f'{_num(contrib, ".2f", "pp", plus=True) if _finite(contrib) else ""}</td></tr>')
    return (
        f'<div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
        f'color:{FAINT};margin:14px 0 4px">{_esc(header)}</div>'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="border-collapse:collapse">'
        f'<tr><td style="font-size:10px;color:{FAINT};text-transform:uppercase;'
        'letter-spacing:.05em;padding-bottom:2px">Driver</td>'
        f'<td style="font-size:10px;color:{FAINT};text-transform:uppercase;'
        'text-align:right;padding-bottom:2px">\u0394 today</td>'
        f'<td style="font-size:10px;color:{FAINT};text-transform:uppercase;'
        'text-align:right;padding-bottom:2px;padding-left:10px">to head</td></tr>'
        + "".join(trs) + '</table>')




def _mini_table(title, headers, rows, note=""):
    """Small email-safe table for detail blocks."""
    if not rows:
        return ""
    head = "".join(
        f'<th style="font-size:10px;color:{FAINT};text-transform:uppercase;'
        f'letter-spacing:.05em;text-align:{align};padding:0 0 4px">{_esc(label)}</th>'
        for label, align in headers
    )
    body = "".join(rows)
    note_html = (f'<div style="font-size:10px;color:{FAINT};margin-top:6px">{note}</div>'
                 if note else "")
    return (
        f'<div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
        f'color:{FAINT};margin:14px 0 4px">{_esc(title)}</div>'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        f'style="border-collapse:collapse"><tr>{head}</tr>{body}</table>{note_html}'
    )


def _inflation_group_detail(result):
    if result is None or not getattr(result, "group_subtotals", None):
        return ""
    labels = {
        "shelter": "Shelter",
        "supercore_services": "Supercore services",
        "core_goods": "Core goods",
        "food": "Food",
        "energy": "Energy",
    }
    rows = []
    for key, label in labels.items():
        val = result.group_subtotals.get(key)
        if not _finite(val):
            continue
        rows.append(
            f'<tr><td style="border-top:1px solid {HAIR};padding:5px 8px 5px 0;'
            f'font-size:12px;color:{INK}">{_esc(label)}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 0;text-align:right;'
            f'font-size:12px;font-weight:700;color:{INK};white-space:nowrap">'
            f'{_num(val, ".2f", "%")}</td></tr>'
        )
    return _mini_table(
        "Group subtotals",
        [("Group", "left"), ("YoY", "right")],
        rows,
    )


def _inflation_inputs_detail(result, news):
    freshness = getattr(result, "data_freshness", {}) if result is not None else {}
    data_changes = getattr(news, "data_changes", []) if news is not None else []
    change_map = {dc.series: dc for dc in data_changes}
    preferred = [
        ("oil_wti", "WTI oil"),
        ("gasoline_retail", "Retail gasoline"),
        ("jet_fuel", "Jet fuel"),
        ("nat_gas", "Natural gas"),
        ("electricity_price", "Electricity"),
        ("icsa", "Initial claims"),
    ]
    rows = []
    for key, label in preferred:
        dt = freshness.get(key)
        dc = change_map.get(key)
        if dt is None and dc is None:
            continue
        date_txt = str(dt)[:10] if dt is not None else "n/a"
        delta_txt = ""
        if dc is not None and _finite(dc.pct_change):
            delta_txt = _delta_chip(dc.pct_change, "%", higher_is=UP)
        rows.append(
            f'<tr><td style="border-top:1px solid {HAIR};padding:5px 8px 5px 0;'
            f'font-size:12px;color:{INK}">{_esc(label)}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 8px 5px 0;'
            f'font-size:12px;color:{MUTED};white-space:nowrap">{_esc(date_txt)}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 0;text-align:right;'
            f'font-size:12px;white-space:nowrap">{delta_txt}</td></tr>'
        )
    return _mini_table(
        "Fresh input data",
        [("Series", "left"), ("Last obs", "left"), ("Δ", "right")],
        rows,
        note="Δ is the raw data move vs the prior available snapshot where detected.",
    )


def _inflation_component_detail(result, news):
    """Full CPI basket table: one row per configured item."""
    items = getattr(news, "items", []) if news is not None else []
    if not items:
        return ""
    total_weight = sum((getattr(it, "weight", 0.0) or 0.0) for it in items) or 1.0
    rows = []
    for it in sorted(items, key=lambda x: x.weight, reverse=True):
        fc = getattr(it, "today_fc", None)
        wt = getattr(it, "weight", None)
        contrib = (float(fc) * float(wt) / total_weight) if _finite(fc) and _finite(wt) else None
        daily = bool(getattr(it, "is_daily_updated", False))
        delta = getattr(it, "delta", None)
        delta_cell = _delta_chip(delta, "pp", UP) if _finite(delta) and abs(float(delta)) >= 0.005 else ""
        marker = (f'<span style="display:inline-block;width:7px;height:7px;background:{ACCENT["inflation"]};'
                  f'border-radius:99px;margin-right:5px;vertical-align:middle"></span>' if daily
                  else '<span style="display:inline-block;width:12px"></span>')
        rows.append(
            f'<tr><td style="border-top:1px solid {HAIR};padding:5px 8px 5px 0;'
            f'font-size:12px;color:{INK}">{marker}{_esc(it.item_label)}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 0;text-align:right;'
            f'font-size:12px;font-weight:700;color:{INK};white-space:nowrap">{_num(fc, ".2f", "%")}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 0 5px 8px;text-align:right;'
            f'font-size:12px;color:{MUTED};white-space:nowrap">{_num((wt or 0)*100, ".1f", "%") if _finite(wt) else ""}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 0 5px 8px;text-align:right;'
            f'font-size:12px;color:{MUTED};white-space:nowrap">{_num(contrib, ".2f", "%")}</td>'
            f'<td style="border-top:1px solid {HAIR};padding:5px 0 5px 8px;text-align:right;'
            f'font-size:12px;white-space:nowrap">{delta_cell}</td></tr>'
        )
    return _mini_table(
        "Full CPI basket detail",
        [("Component", "left"), ("Fcst", "right"), ("Wt", "right"),
         ("Contrib", "right"), ("Δ", "right")],
        rows,
        note=(f'<span style="display:inline-block;width:7px;height:7px;background:{ACCENT["inflation"]};'
              'border-radius:99px;vertical-align:middle"></span> updated with daily/high-frequency data; '
              'Contrib is approximate basket contribution to headline YoY.'),
    )

def _pill(text, color):
    return (f'<span style="display:inline-block;background:{color}1a;color:{color};'
            f'font-size:11px;font-weight:700;padding:3px 10px;border-radius:999px;'
            f'white-space:nowrap">{_esc(text)}</span>')


def _card(system, title, period, accent, inner):
    return (
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        f'style="border-collapse:separate;background:{CARD};border:1px solid {HAIR};'
        f'border-top:3px solid {accent};border-radius:12px;margin:0 0 16px">'
        '<tr><td style="padding:16px 18px">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0">'
        '<tr><td style="vertical-align:middle">'
        f'<span style="font-size:15px;font-weight:800;color:{INK};'
        f'letter-spacing:.01em">{_esc(title)}</span></td>'
        f'<td style="text-align:right;vertical-align:middle">{period}</td>'
        '</tr></table>'
        f'{inner}'
        '</td></tr></table>'
    )


def _fail_card(name, err, accent):
    last = (err.strip().splitlines()[-1] if err else "unknown error")
    inner = (f'<div style="margin-top:8px;font-size:13px;color:{ERR_TX}">'
             f'This system failed to produce a nowcast.</div>'
             f'<div style="margin-top:8px;background:{ERR_BG};border:1px solid {ERR_BD}33;'
             f'border-radius:8px;padding:10px 12px;font-family:ui-monospace,Menlo,'
             f'Consolas,monospace;font-size:11px;color:{ERR_TX};white-space:pre-wrap">'
             f'{_esc(last)}</div>')
    return _card(name, name.upper(), _pill("unavailable", ERR_TX), accent, inner)


def _inflation_card(res):
    h = res.get("headline", {})
    accent = ACCENT["inflation"]
    period = _pill(f"CPI {h.get('target_month', 'n/a')}", accent)
    cal = "OOS-calibrated 90% CI" if h.get("calibrated") else "bootstrap 90% CI"

    news = res.get("news")
    hd = getattr(news, "headline_delta", None)
    cd = getattr(news, "core_delta", None)

    head_sub = (f'{_delta_chip(hd)}<br><span style="color:{FAINT};font-size:11px">'
                f'{_ci(h.get("headline_ci"), ".2f", "%")}</span>')
    core_sub = (f'{_delta_chip(cd)}<br><span style="color:{FAINT};font-size:11px">'
                f'{_ci(h.get("core_ci"), ".2f", "%")}</span>')
    tiles = _tiles_row([
        _tile("Headline CPI YoY", _num(h.get("headline"), ".2f", "%"), head_sub),
        _tile("Core CPI YoY", _num(h.get("core"), ".2f", "%"), core_sub),
    ])

    probs = h.get("threshold_probs") or {}
    bar_rows = []
    for key, lbl in (("prob_gt_2.50", "CPI > 2.5%"), ("prob_gt_3.00", "CPI > 3.0%"),
                     ("prob_gt_3.50", "CPI > 3.5%"), ("prob_gt_4.00", "CPI > 4.0%")):
        if key in probs and _finite(probs[key]):
            bar_rows.append((lbl, probs[key], accent))
    bars = _bars_block("Threshold probabilities", bar_rows)

    movers = ""
    items = getattr(news, "items", None) or []
    top = [it for it in items if _finite(getattr(it, "contribution", None))
           and abs(it.contribution) >= 5e-4][:5]
    if top:
        movers = _movers_table("What changed today", [
            (it.item_label, it.delta, "pp", it.contribution, UP) for it in top])

    result = res.get("result")
    groups = _inflation_group_detail(result)
    inputs = _inflation_inputs_detail(result, news)
    components = _inflation_component_detail(result, news)

    footer = f'<div style="margin-top:12px;font-size:11px;color:{FAINT}">{cal}</div>'
    return _card("inflation", "Inflation", period, accent,
                 tiles + bars + movers + groups + inputs + components + footer)


def _labor_card(res):
    h = res.get("headline", {})
    accent = ACCENT["labor"]
    period = _pill(res.get("date", ""), accent)

    regime = str(h.get("regime", "n/a"))
    rcolor = {"expansion": GOOD, "softening": WARN_BD,
              "contraction": ERR_TX}.get(regime.lower(), MUTED)
    regime_line = (
        f'<div style="margin:2px 0 10px">{_pill(regime.title(), rcolor)}'
        f'<span style="color:{MUTED};font-size:12px;margin-left:8px">'
        f'regime score {_num(h.get("regime_score"), ".2f")}</span></div>')

    has_models = h.get("nfp_forecast") is not None
    if has_models:
        cal = "OOS-calibrated 90% CI" if h.get("calibrated") else "bootstrap 90% CI"
        nfp_sub = (f'<span style="color:{FAINT};font-size:11px">'
                   f'{_ci(h.get("nfp_ci"), "+,.0f", "K")}</span>')
        unemp_sub = (f'<span style="color:{FAINT};font-size:11px">'
                     f'{_ci(h.get("unemployment_ci"), ".1f", "%")}</span>')
        claims_sub = (f'<span style="color:{FAINT};font-size:11px">'
                      f'{_ci(h.get("claims_ci"), ",.0f")}</span>')
        tiles = _tiles_row([
            _tile("Nonfarm payrolls", _num(h.get("nfp_forecast"), "+,.0f", "K"), nfp_sub),
            _tile("Unemployment", _num(h.get("unemployment_forecast"), ".1f", "%"), unemp_sub),
        ])
        tiles += _tiles_row([
            _tile("Initial claims", _num(h.get("claims_forecast"), ",.0f"), claims_sub),
            _tile("Regime score", _num(h.get("regime_score"), ".2f"),
                  f'<span style="color:{FAINT};font-size:11px">0 = weak \u00b7 1 = strong</span>'),
        ])
        probs = res.get("nfp_probs") or {}
        bar_rows = []
        for key, lbl in (("gt_0", "NFP > 0K"), ("gt_100", "NFP > 100K"),
                         ("gt_200", "NFP > 200K")):
            if key in probs and _finite(probs[key]):
                bar_rows.append((lbl, probs[key], accent))
        bars = _bars_block("Payroll probabilities", bar_rows)
        footer = f'<div style="margin-top:12px;font-size:11px;color:{FAINT}">{cal}</div>'
        inner = regime_line + tiles + bars + footer
    else:
        inner = regime_line + (f'<div style="font-size:12px;color:{MUTED}">'
                               'Model forecasts unavailable this run.</div>')
    return _card("labor", "Labor", period, accent, inner)


def _gdp_today_change(res):
    """The forecast's change today, or None when hidden (under 0.005, or a new quarter)."""
    chg = res.get("headline", {}).get("change")
    cv_status = (res.get("components_view") or {}).get("status")
    if _finite(chg) and abs(float(chg)) >= 0.005 and cv_status != "new_quarter":
        return float(chg)
    return None


def _gdp_models_row(h):
    models = []
    for lbl, key in (("Bridge", "bridge"), ("Factor", "factor"), ("Kalman", "kalman")):
        if _finite(h.get(key)):
            models.append(
                f'<td width="33%" style="padding:6px 4px;text-align:center">'
                f'<div style="background:#f8fafc;border:1px solid {HAIR};border-radius:8px;'
                f'padding:8px 4px"><div style="font-size:10px;color:{FAINT};'
                f'text-transform:uppercase;letter-spacing:.05em">{lbl}</div>'
                f'<div style="font-size:17px;font-weight:700;color:{INK};margin-top:2px">'
                f'{_num(h.get(key), ".1f", "%")}</div></div></td>')
    if not models:
        return ""
    return (
        f'<div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
        f'color:{FAINT};margin:14px 0 4px">Model components</div>'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0">'
        f'<tr>{"".join(models)}</tr></table>')


def _gdp_prob_bars(res, accent):
    probs = (res.get("result").probabilities if res.get("result") is not None
             else {}) or {}
    bar_rows = []
    for key, lbl in (("gt_0", "GDP > 0%"), ("gt_1", "GDP > 1%"),
                     ("gt_2", "GDP > 2%"), ("gt_3", "GDP > 3%")):
        if key in probs and _finite(probs[key]):
            bar_rows.append((lbl, probs[key], accent))
    return _bars_block("Growth probabilities", bar_rows)


def _gdp_forecast_card(res):
    """Today's card: the forecast tile and the bridge ``components_view`` block."""
    h = res.get("headline", {})
    accent = ACCENT["gdp"]
    period = _pill(h.get("target_quarter", "n/a"), accent)
    cal = "OOS-calibrated 90% CI" if h.get("calibrated") else "bootstrap 90% CI"

    now_sub = (f'<span style="color:{FAINT};font-size:11px">'
               f'{_ci(h.get("nowcast_ci"), ".1f", "%")}</span>')
    chg = _gdp_today_change(res)
    if chg is not None:
        arrow = "\u25b2" if chg > 0 else "\u25bc"
        now_sub += (f' <span style="color:{FAINT};font-size:11px">'
                    f'{arrow}{abs(chg):.2f} today</span>')
    prec = h.get("prob_lt_0")
    rec_sub = '<span style="color:%s;font-size:11px">recession-quarter odds</span>' % FAINT
    tiles = _tiles_row([
        _tile("Real GDP QoQ SAAR", _num(h.get("nowcast"), ".1f", "%"), now_sub),
        _tile("P(GDP < 0%)", _num((prec or 0) * 100, ".0f", "%") if _finite(prec) else "n/a",
              rec_sub),
    ])

    from runner.email_gdp_components import render_components_block
    try:
        components = render_components_block(res.get("components_view"))
    except Exception:  # corrupt attribution state must never break the card
        components = ""

    footer = f'<div style="margin-top:12px;font-size:11px;color:{FAINT}">{cal}</div>'
    return _card("gdp", "GDP", period, accent,
                 tiles + _gdp_models_row(h) + components + _gdp_prob_bars(res, accent) + footer)


# --- Layout A: forecast and nowcast tiles ------------------------------------
NOWCAST_TINT = "#f0fdfa"
NOWCAST_BORDER = "#99f6e4"


def _m1(x) -> str:
    """One decimal with a typographic minus (the nowcast view's number style)."""
    v = round(float(x), 1)
    return f"{abs(v):.1f}" if v == 0 else f"{v:.1f}".replace("-", "\u2212")


def _range_text(ci) -> str:
    if not ci or len(ci) != 2 or not _finite(ci[0]) or not _finite(ci[1]):
        return ""
    return f"90% range {_m1(ci[0])} to {_m1(ci[1])}"


def _today_text(chg) -> str:
    if not _finite(chg) or abs(float(chg)) < 0.005:
        return ""
    arrow = "\u25b2" if float(chg) > 0 else "\u25bc"
    return f"{arrow}{abs(float(chg)):.2f} today"


def _pair_tile(title, value, today, lines, bg, border):
    chip = (f' <span style="font-size:11px;font-weight:400;color:{FAINT};'
            f'white-space:nowrap">{today}</span>') if today else ""
    subs = "".join(f'<div style="margin-top:4px;font-size:11px;color:{FAINT}">{ln}</div>'
                   for ln in lines if ln)
    return (
        f'<td width="49%" valign="top" style="background:{bg};border:1px solid {border};'
        'border-radius:10px;padding:12px 14px">'
        f'<div style="font-size:11px;color:{MUTED}">{_esc(title)}</div>'
        f'<div style="font-size:24px;line-height:1.15;font-weight:800;color:{INK};'
        f'margin-top:4px">{value}{chip}</div>'
        f'{subs}</td>')


def _gdp_layout_a_card(res):
    """Layout A (module ``_gdp_card``); raises on a missing or malformed nowcast."""
    from runner.email_gdp_components import render_nowcast_block

    h = res.get("headline", {})
    view, now = res["nowcast_view"], res["nowcast"]
    if not isinstance(now, dict) or not _finite(now.get("value")):
        raise ValueError("nowcast headline has no value")
    block = render_nowcast_block(view)  # validates the view; raises when malformed

    accent = ACCENT["gdp"]
    period = _pill(h.get("target_quarter", "n/a"), accent)

    prec = h.get("prob_lt_0")
    f_line = " \u00b7 ".join(x for x in (
        _range_text(h.get("nowcast_ci")),
        f"P(&lt;0) {float(prec) * 100:.0f}%" if _finite(prec) else "") if x)
    f_value = f'{_m1(h["nowcast"])}%' if _finite(h.get("nowcast")) else "n/a"
    forecast = _pair_tile("Forecast \u00b7 what BEA will print", f_value,
                          _today_text(_gdp_today_change(res)), [f_line], "#f8fafc", HAIR)

    labels = {r["key"]: r["label"] for r in view["rows"] if "key" in r}
    excluded = ""
    if now.get("status") == "partial" and now.get("missing"):
        excluded = ("excludes " + ", ".join(_esc(labels.get(k, k)) for k in now["missing"])
                    + " (n/a)")
    tq = now.get("target_quarter")
    other_q = (f"for {_esc(tq)}" if tq and tq != h.get("target_quarter") else "")
    nowcast = _pair_tile("Nowcast \u00b7 data so far", f'{_m1(now["value"])}%',
                         _today_text(now.get("change")),
                         [_range_text(now.get("ci")), excluded, other_q],
                         NOWCAST_TINT, NOWCAST_BORDER)
    tiles = ('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
             'style="border-collapse:separate;margin-top:8px"><tr>'
             f'{forecast}<td width="2%" style="font-size:0;line-height:0">&nbsp;</td>'
             f'{nowcast}</tr></table>')

    return _card("gdp", "GDP", period, accent,
                 tiles + _gdp_models_row(h) + block + _gdp_prob_bars(res, accent))


def _gdp_card(res):
    """The GDP card.

    With ``res['nowcast_view']`` (``gdp.nowcast_hf.attribution.build_view`` output) and
    ``res['nowcast']`` it renders Layout A: a forecast tile and a nowcast tile side by side,
    the bridge/factor/Kalman row, the nowcast's component rows with their footer lines, and
    the growth probabilities. ``res['nowcast']`` is the nowcast headline (Task 18 fills it):

      * ``value``: the nowcast, % SAAR (required, finite);
      * ``change``: today's change in pp, or None (no comparison / new quarter);
      * ``ci``: the 90% range ``(low, high)``, or None;
      * ``status``: ``'complete'`` or ``'partial'``;
      * ``missing``: row keys left out of a partial headline (shown by their labels);
      * ``target_quarter``: e.g. ``'2026-Q4'``; noted on the tile when it is not the
        forecast's quarter.

    Without a nowcast view, or when the view or headline is malformed or rendering it
    raises, the card is today's forecast card, byte for byte.
    """
    if res.get("nowcast_view") is not None:
        try:
            return _gdp_layout_a_card(res)
        except Exception:  # noqa: BLE001 - a broken nowcast must never break the card
            logging.getLogger(__name__).warning(
                "GDP card: nowcast view unusable, showing the forecast card", exc_info=True)
    return _gdp_forecast_card(res)


def _glance(results):
    inf = results.get("inflation", {}).get("headline", {})
    lab = results.get("labor", {}).get("headline", {})
    gdp = results.get("gdp", {}).get("headline", {})
    chips = []
    if _finite(inf.get("headline")):
        chips.append(("CPI", _num(inf.get("headline"), ".1f", "%")))
    if _finite(lab.get("nfp_forecast")):
        chips.append(("NFP", _num(lab.get("nfp_forecast"), "+,.0f", "K")))
    if _finite(gdp.get("nowcast")):
        chips.append(("GDP", _num(gdp.get("nowcast"), ".1f", "%")))
    if not chips:
        return ""
    cells = "".join(
        f'<td style="padding:0 18px 0 0;white-space:nowrap">'
        f'<span style="color:#94a3b8;font-size:11px;text-transform:uppercase;'
        f'letter-spacing:.06em">{k}</span>&nbsp;'
        f'<span style="color:#fff;font-size:15px;font-weight:800">{v}</span></td>'
        for k, v in chips)
    return ('<table role="presentation" cellpadding="0" cellspacing="0" '
            f'style="margin-top:10px"><tr>{cells}</tr></table>')


def render_dashboard(results: dict, errors: dict, today_str: str, email: bool = False,
                     global_brief: dict | None = None,
                     weekly_releases: dict | None = None) -> str:
    try:
        pretty = date.fromisoformat(today_str).strftime("%A, %B %-d, %Y")
    except ValueError:
        pretty = today_str

    header = (
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        f'style="background:{INK};border-radius:14px 14px 0 0">'
        '<tr><td style="padding:22px 22px 18px">'
        '<div style="color:#93a4bd;font-size:11px;letter-spacing:.14em;'
        'text-transform:uppercase">Macro Nowcast</div>'
        f'<div style="color:#fff;font-size:20px;font-weight:800;margin-top:3px">'
        f'{_esc(pretty)}</div>'
        f'{_glance(results)}'
        '</td></tr></table>')

    blocks = []

    if errors:
        items = "".join(
            f'<li style="margin:2px 0"><b>{_esc(name)}</b>: '
            f'{_esc(err.strip().splitlines()[-1] if err else "unknown error")}</li>'
            for name, err in errors.items())
        blocks.append(
            f'<div style="background:{ERR_BG};border:1px solid {ERR_BD}55;'
            f'border-radius:10px;padding:12px 14px;margin:16px 0 0;color:{ERR_TX}">'
            f'<b>Degraded run \u2014 {len(errors)} system(s) failed</b>'
            f'<ul style="margin:6px 0 0;padding-left:18px;font-size:13px">{items}</ul></div>')

    warnings = []
    for res in results.values():
        warnings += res.get("warnings") or []
    weekly_block = ""
    if weekly_releases:
        notices = weekly_releases.get("notices") if isinstance(weekly_releases, dict) else None
        if isinstance(notices, list):
            warnings += [str(n) for n in notices]
        try:
            from runner.email_weekly_releases import render_weekly_block
            weekly_block = render_weekly_block(weekly_releases)
        except Exception:  # a malformed view must never break the dashboard
            import traceback
            print("weekly releases block failed:\n" + traceback.format_exc(), flush=True)
            warnings.append("This week's releases unavailable today")
    if warnings:
        items = "".join(f'<li style="margin:2px 0">{_esc(w)}</li>' for w in warnings)
        blocks.append(
            f'<div style="background:{WARN_BG};border:1px solid {WARN_BD}66;'
            f'border-radius:10px;padding:12px 14px;margin:16px 0 0;color:{WARN_TX}">'
            f'<b>Data and model notices</b>'
            f'<ul style="margin:6px 0 0;padding-left:18px;font-size:13px">{items}</ul></div>')
    if weekly_block:
        blocks.append(weekly_block)

    cards = ['<div style="height:16px;line-height:16px;font-size:0">&nbsp;</div>']
    if "fed" in results:
        from fed.render import html_card
        cards.append(html_card(results["fed"], email=email))
    elif "fed" in errors:
        cards.append(_fail_card("fed", errors["fed"], "#475569"))
    builders = {"inflation": _inflation_card, "labor": _labor_card, "gdp": _gdp_card}
    for name in ("inflation", "labor", "gdp"):
        if name in results:
            cards.append(builders[name](results[name]))
        else:
            cards.append(_fail_card(name, errors.get(name, "unknown error"), ACCENT[name]))
    if global_brief:
        from runner.global_brief import html_card as global_card
        cards.append(global_card(global_brief))

    footer = (
        f'<div style="text-align:center;color:{FAINT};font-size:11px;'
        'padding:6px 0 4px">Generated by macro-nowcast \u00b7 point estimates with '
        '90% intervals \u00b7 not investment advice</div>')

    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light only">'
        f'<title>Macro Nowcast {_esc(today_str)}</title></head>'
        f'<body style="margin:0;padding:0;background:{PAGE};font-family:{SANS}">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        f'style="background:{PAGE}"><tr><td align="center" style="padding:20px 12px">'
        '<table role="presentation" width="640" cellpadding="0" cellspacing="0" '
        'style="width:100%;max-width:640px">'
        f'<tr><td>{header}</td></tr>'
        f'<tr><td>{"".join(blocks)}</td></tr>'
        f'<tr><td>{"".join(cards)}</td></tr>'
        f'<tr><td>{footer}</td></tr>'
        '</table></td></tr></table></body></html>'
    )
