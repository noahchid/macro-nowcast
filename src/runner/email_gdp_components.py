"""GDP card sections, email-safe HTML (tables and inline styles only: no flex, no
<style>, no media queries).

* ``render_components_block``: "Where Qn growth comes from", the forecast's bridge rows,
  from ``gdp.nowcast.attribution.build_components_view``.
* ``render_nowcast_block``: "Nowcast by component", the nowcast's rows (Layout A), from
  ``gdp.nowcast_hf.attribution.build_view``. The same row markup (a row shows only today's
  new releases), the view's three footer lines, then a collapsed "Data behind each
  component" section mapping each row to the inputs its model used (``<details>``:
  collapsed in Apple Mail, shown open where a client ignores it).
"""
from __future__ import annotations

import html as _html

from runner.email_render import ERR_BD, FAINT, GOOD, HAIR, INK, MUTED, _finite

TINT = "#f7f8ff"
RELEASE_INK = "#4338ca"
WEEKLY_INK = "#0f766e"
NOWCAST_LABEL = "Nowcast by component, pp · today's change"
SOURCES_LABEL = "Data behind each component"
HIDE_BELOW = 0.005


def _e(s) -> str:
    return _html.escape(str(s), quote=False)


def _sgn(x) -> str:
    return f"{float(x):+.2f}".replace("-", "−")


def _shown(x) -> bool:
    return _finite(x) and abs(float(x)) >= HIDE_BELOW


def _color(x) -> str:
    return GOOD if float(x) > 0 else ERR_BD


def _bar(pct: int, color: str, right: bool) -> str:
    align = ' align="right"' if right else ""
    return (f'<table role="presentation" width="{pct}%"{align} cellpadding="0" '
            'cellspacing="0" style="border-collapse:collapse"><tr>'
            f'<td style="background:{color};height:10px;line-height:10px;'
            'font-size:0;border-radius:2px">&nbsp;</td></tr></table>')


def _row_html(row: dict, max_abs: float) -> str:
    c = row.get("contribution")
    bg = f"background:{TINT};" if row.get("tinted") else ""
    cell = f"padding:5px 4px;border-bottom:1px solid #f1f5f9;vertical-align:middle;{bg}"

    lines = [f'<div>{_e(row.get("label", ""))}</div>']
    if row.get("indicator_text"):
        lines.append(f'<div style="color:{MUTED};font-size:11.5px">'
                     f'{_e(row["indicator_text"])}</div>')
    rels = [r for r in row.get("releases") or [] if _shown(r.get("amount"))]
    rev = row.get("revisions")
    rev_txt = f"revisions {_sgn(rev)}" if _shown(rev) else ""
    for i, r in enumerate(rels):
        txt = f'● {_e(r["name"])}, {_e(r["month"])} {_sgn(r["amount"])}'
        if rev_txt and i == len(rels) - 1:
            txt += f" · {rev_txt}"
            rev_txt = ""
        lines.append(f'<div style="color:{RELEASE_INK};font-size:11px;'
                     f'margin-top:2px">{txt}</div>')
    if rev_txt:
        lines.append(f'<div style="color:{FAINT};font-size:11px">{rev_txt}</div>')
    if _shown(row.get("markets")):
        lines.append(f'<div style="color:{FAINT};font-size:11px">'
                     f'markets &amp; claims {_sgn(row["markets"])}</div>')
    if _shown(row.get("model_update")):
        lines.append(f'<div style="color:{FAINT};font-size:11px">'
                     f'model update {_sgn(row["model_update"])}</div>')

    neg = pos = ""
    if _finite(c):
        cf = float(c)
        pct = 0 if max_abs <= 0 else round(100 * abs(cf) / max_abs)
        if cf != 0:
            pct = max(2, pct)
        if cf < 0:
            neg = _bar(pct, ERR_BD, True)
        elif cf > 0:
            pos = _bar(pct, GOOD, False)
        num = (f'<span style="color:{_color(cf) if cf else MUTED}">{_sgn(cf)}</span>')
    else:
        num = f'<span style="color:{FAINT}">n/a</span>'
    ch = row.get("change")
    sub = (f'<div style="font-size:11px;color:{_color(ch)}">{_sgn(ch)}</div>'
           if _shown(ch) else '<div style="font-size:11px">&nbsp;</div>')

    return (
        '<tr>'
        f'<td width="42%" style="{cell}">{"".join(lines)}</td>'
        f'<td width="26%" style="{cell}">{neg}</td>'
        f'<td width="26%" style="{cell}">{pos}</td>'
        f'<td style="{cell}text-align:right;white-space:nowrap">{num}{sub}</td>'
        '</tr>')


def _footer1(view: dict) -> str:
    status = view.get("status")
    if status == "no_yesterday":
        return "No comparison with yesterday available"
    if status == "new_quarter":
        return f"New quarter: {_e(view.get('new_quarter') or '')}"
    t = view.get("today")
    if not t:
        return ""
    parts = []
    for r in t.get("releases") or []:
        n = r.get("rows") or 1
        name = str(r["name"])
        name = name[:1].lower() + name[1:]
        parts.append(f'{_e(name)} {_sgn(r["amount"])}' + (f" ({n} rows)" if n > 1 else ""))
    for key, lbl in (("markets", "markets &amp; claims"), ("revisions", "revisions"),
                     ("model_update", "model update")):
        if _shown(t.get(key)):
            parts.append(f"{lbl} {_sgn(t[key])}")
    if _shown(t.get("aggregation")):
        parts.append(f'aggregation {_sgn(t["aggregation"])}')
    out = "Bridge today: " + (" · ".join(parts) if parts else "no material change")
    if _finite(t.get("bridge_change")):
        out += f' → {_sgn(t["bridge_change"])}'
    if _finite(t.get("headline_change")):
        out += f' · Headline {_sgn(t["headline_change"])}'
    return out


def _footer3(view: dict) -> str:
    out = f'Bridge total {_sgn(view["bridge_total"])}' if _finite(
        view.get("bridge_total")) else "Bridge total n/a"
    if _shown(view.get("aggregation")) and _finite(view.get("components_sum")):
        out += (f' (components {_sgn(view["components_sum"])} · '
                f'aggregation {_sgn(view["aggregation"])})')
    if _finite(view.get("headline")):
        out += f' · headline {float(view["headline"]):.1f}%'
        b = view.get("blend") or {}
        bl = [f"{lbl} {b[k]}%" for k, lbl in
              (("bridge", "bridge"), ("factor", "factor"), ("kalman", "Kalman"))
              if b.get(k) is not None]
        if bl:
            out += " blends " + " · ".join(bl)
    return out


def _rows_table(rows: list) -> str:
    vals = [abs(float(r["contribution"])) for r in rows
            if _finite(r.get("contribution"))]
    max_abs = max(vals) if vals else 0.0
    body = "".join(_row_html(r, max_abs) for r in rows)
    return ('<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            f'style="border-collapse:collapse;font-size:12.5px;color:{INK}">{body}</table>')


def render_components_block(view) -> str:
    if not view:
        return ""
    foot = []
    f1 = _footer1(view)
    if f1:
        foot.append(f1)
    if view.get("also_new"):
        foot.append("Also new, not in the bridge rows: "
                    + ", ".join(_e(x) for x in view["also_new"]))
    if view.get("na_rows"):
        foot.append("n/a today: " + ", ".join(_e(x) for x in view["na_rows"])
                    + " (excluded; bridge total rescales the rest)")
    foot.append(_footer3(view))

    label = (f'Where {_e(view.get("quarter", ""))} growth comes from · '
             "bridge model, pp · today's change")
    return (
        f'<div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
        f'color:{FAINT};margin:14px 0 6px">{label}</div>'
        + _rows_table(view.get("rows") or [])
        + f'<div style="font-size:11px;color:{MUTED};margin-top:8px;line-height:1.5">'
        + "<br>".join(foot) + "</div>")


def _check_nowcast_view(view) -> None:
    if not isinstance(view, dict):
        raise ValueError("nowcast view is not a dict")
    for key in ("rows", "status", "footer"):
        if key not in view:
            raise ValueError(f"nowcast view has no {key!r}")
    if not isinstance(view["rows"], list) or not isinstance(view["footer"], dict):
        raise ValueError("nowcast view rows/footer malformed")
    for row in view["rows"]:
        if not isinstance(row, dict) or "label" not in row or "contribution" not in row:
            raise ValueError("nowcast view row malformed")


def _sources_block(rows: list) -> str:
    """Collapsed map of each component to the inputs its model used today: monthly in
    grey, weekly/daily in teal. Empty when no row carries ``sources``."""
    trs = []
    for row in rows:
        src = row.get("sources") or {}
        monthly, hf, note = src.get("monthly") or [], src.get("high_frequency") or [], src.get("note")
        if not (monthly or hf or note):
            continue
        parts = []
        if note:
            parts.append(f'<span style="color:{FAINT}">{_e(note)}</span>')
        if monthly:
            parts.append(f'<span style="color:{MUTED}">{_e(", ".join(monthly))}</span>')
        if hf:
            parts.append(f'<span style="color:{WEEKLY_INK}">{_e(", ".join(hf))}</span>')
        trs.append(f'<tr><td width="34%" style="padding:3px 4px;vertical-align:top;color:{INK}">'
                   f'{_e(row.get("label", ""))}</td>'
                   f'<td style="padding:3px 4px;vertical-align:top">{" · ".join(parts)}</td></tr>')
    if not trs:
        return ""
    return (f'<details style="margin-top:8px;font-size:11px">'
            f'<summary style="color:{MUTED};cursor:pointer">{_e(SOURCES_LABEL)}</summary>'
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            'style="border-collapse:collapse;font-size:11px;margin-top:4px">'
            + "".join(trs) + "</table></details>")


def render_nowcast_block(view) -> str:
    """The nowcast's component rows and footer lines; raises ValueError on a malformed
    view (the card then falls back to the forecast card). Footer line 1 is the day's
    attribution (or the view's status note), line 2 the rows-sum line when the view has
    it (ruling R16), line 3 the backtest line when the view has it."""
    _check_nowcast_view(view)
    f = view["footer"]
    foot = [x for x in (f.get("today") or view.get("status_note"), f.get("rows_sum"),
                        f.get("backtest")) if x]
    return (
        f'<div style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
        f'color:{FAINT};margin:14px 0 6px">{_e(NOWCAST_LABEL)}</div>'
        + _rows_table(view["rows"])
        + f'<div style="font-size:11px;color:{MUTED};margin-top:8px;line-height:1.5">'
        + "<br>".join(_e(x) for x in foot) + "</div>"
        + _sources_block(view["rows"]))
