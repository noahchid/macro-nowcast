"""
report.py — Combined macro nowcast report (text + HTML)
========================================================
Builds ONE report from the per-system daily results:

  1. Top banner with any system errors (degraded-run mode)
  2. Data-freshness warnings, surfaced prominently
  3. Summary: each system's headline numbers + calibrated 90% CIs
  4. Full per-system sections (reusing each system's own formatters —
     the text/html the systems already produced is embedded verbatim)
"""
from __future__ import annotations

import re
import html as html_lib

import numpy as np


SEP = "=" * 66
THIN = "-" * 66


def _fmt(v, fmt=".2f", suffix=""):
    if v is None:
        return "n/a"
    try:
        if not np.isfinite(v):
            return "n/a"
    except TypeError:
        return str(v)
    return f"{v:{fmt}}{suffix}"


def _ci(ci, fmt=".2f", suffix=""):
    if not ci or ci[0] is None or ci[1] is None:
        return ""
    try:
        if not (np.isfinite(ci[0]) and np.isfinite(ci[1])):
            return ""
    except TypeError:
        return ""
    return f"[{ci[0]:{fmt}}{suffix} .. {ci[1]:{fmt}}{suffix}]"


def _summary_lines(results: dict, errors: dict) -> list[str]:
    lines = []

    inf = results.get("inflation")
    lines.append("  INFLATION (CPI YoY)")
    if inf:
        h = inf["headline"]
        cal = "OOS-calibrated 90% CI" if h.get("calibrated") else "bootstrap 90% CI"
        lines.append(f"    Target month:   {h.get('target_month', 'n/a')}")
        lines.append(f"    Headline:       {_fmt(h.get('headline'), '.2f', '%')}  "
                     f"{_ci(h.get('headline_ci'), '.2f', '%')}  ({cal})")
        lines.append(f"    Core:           {_fmt(h.get('core'), '.2f', '%')}  "
                     f"{_ci(h.get('core_ci'), '.2f', '%')}")
        probs = h.get("threshold_probs") or {}
        p3 = probs.get("prob_gt_3.00")
        if p3 is not None and np.isfinite(p3):
            lines.append(f"    P(CPI > 3.0%):  {p3:.0%}")
    else:
        lines.append(f"    UNAVAILABLE — system error (see banner above)")

    lines.append("")
    lab = results.get("labor")
    lines.append("  LABOR")
    if lab:
        h = lab["headline"]
        lines.append(f"    Regime:         {h.get('regime', 'n/a')} "
                     f"(score {_fmt(h.get('regime_score'), '.2f')})")
        if h.get("nfp_forecast") is not None:
            cal = "OOS-calibrated 90% CI" if h.get("calibrated") else "bootstrap 90% CI"
            lines.append(f"    NFP:            {_fmt(h.get('nfp_forecast'), '+,.0f', 'K')}  "
                         f"{_ci(h.get('nfp_ci'), '+,.0f', 'K')}  ({cal})")
            lines.append(f"    Claims:         {_fmt(h.get('claims_forecast'), ',.0f')}  "
                         f"{_ci(h.get('claims_ci'), ',.0f')}")
            lines.append(f"    Unemployment:   {_fmt(h.get('unemployment_forecast'), '.1f', '%')}  "
                         f"{_ci(h.get('unemployment_ci'), '.1f', '%')}")
    else:
        lines.append(f"    UNAVAILABLE — system error (see banner above)")

    lines.append("")
    gdp = results.get("gdp")
    lines.append("  GDP (QoQ SAAR)")
    if gdp:
        h = gdp["headline"]
        cal = "OOS-calibrated 90% CI" if h.get("calibrated") else "bootstrap 90% CI"
        lines.append(f"    Target quarter: {h.get('target_quarter', 'n/a')}")
        lines.append(f"    Nowcast:        {_fmt(h.get('nowcast'), '.1f', '%')}  "
                     f"{_ci(h.get('nowcast_ci'), '.1f', '%')}  ({cal})")
        p_rec = h.get("prob_lt_0")
        if p_rec is not None and np.isfinite(p_rec):
            lines.append(f"    P(GDP < 0%):    {p_rec:.0%}")
    else:
        lines.append(f"    UNAVAILABLE — system error (see banner above)")

    return lines


def build_text_report(results: dict, errors: dict, today_str: str) -> str:
    """Combined plain-text report."""
    lines = [SEP, f"  MACRO NOWCAST  --  {today_str}", SEP, ""]

    # 1. Error banner (degraded runs)
    if errors:
        lines.append("  !! SYSTEM ERRORS — DEGRADED REPORT !!")
        for name, err in errors.items():
            first = err.strip().splitlines()[-1] if err else "unknown error"
            lines.append(f"  !! {name}: {first}")
        lines.append("")

    # 2. Freshness warnings, surfaced at the top
    warnings = []
    for res in results.values():
        warnings += res.get("warnings") or []
    if warnings:
        lines.append("  !! DATA FRESHNESS WARNINGS")
        for w in warnings:
            lines.append(f"  !! {w}")
        lines.append("")

    # 3. Summary
    lines.append("  SUMMARY")
    lines.append(THIN)
    lines += _summary_lines(results, errors)
    lines += ["", SEP, ""]

    # 4. Per-system sections (verbatim system reports)
    for name in ("inflation", "labor", "gdp"):
        header = f"  {name.upper()} — FULL REPORT"
        lines += ["", SEP, header, SEP, ""]
        if name in results:
            lines.append(results[name]["text"])
        else:
            lines.append(f"  {name} failed — traceback:\n")
            lines.append(errors.get(name, "unknown error"))

    return "\n".join(lines)


def _extract_body(html: str) -> str:
    """Inner <body> content of a per-system HTML report (the systems emit
    full documents; the combined report embeds their bodies)."""
    m = re.search(r"<body[^>]*>(.*)</body>", html, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else html


def build_html_report(results: dict, errors: dict, today_str: str) -> str:
    """Combined HTML report (email-friendly, reuses system HTML bodies)."""
    parts = [f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Macro Nowcast {today_str}</title></head>
<body style="margin:0;padding:16px;background:#f5f5f5;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif">
<div style="max-width:720px;margin:0 auto">
<h1 style="font-size:20px;margin:0 0 12px">Macro Nowcast &mdash; {today_str}</h1>"""]

    if errors:
        items = "".join(
            f"<li><b>{html_lib.escape(name)}</b>: "
            f"{html_lib.escape(err.strip().splitlines()[-1] if err else 'unknown error')}</li>"
            for name, err in errors.items())
        parts.append(
            f'<div style="background:#fdecea;border:2px solid #c0392b;border-radius:6px;'
            f'padding:10px 14px;margin:0 0 12px;color:#c0392b">'
            f'<b>SYSTEM ERRORS &mdash; DEGRADED REPORT</b><ul style="margin:6px 0 0">{items}</ul></div>')

    warnings = []
    for res in results.values():
        warnings += res.get("warnings") or []
    if warnings:
        items = "".join(f"<li>{html_lib.escape(str(w))}</li>" for w in warnings)
        parts.append(
            f'<div style="background:#fef9e7;border:2px solid #b9770e;border-radius:6px;'
            f'padding:10px 14px;margin:0 0 12px;color:#7d6608">'
            f'<b>DATA FRESHNESS WARNINGS</b><ul style="margin:6px 0 0">{items}</ul></div>')

    summary = "\n".join(_summary_lines(results, errors))
    parts.append(
        f'<div style="background:#fff;border-radius:6px;padding:12px 16px;margin:0 0 16px;'
        f'box-shadow:0 1px 2px rgba(0,0,0,.08)"><h2 style="font-size:15px;margin:0 0 8px">Summary</h2>'
        f'<pre style="margin:0;font-size:12px;line-height:1.5">'
        f'{html_lib.escape(summary)}</pre></div>')

    for name in ("inflation", "labor", "gdp"):
        parts.append(f'<h2 style="font-size:16px;margin:20px 0 8px;text-transform:uppercase">{name}</h2>')
        if name in results:
            parts.append(
                f'<div style="background:#fff;border-radius:6px;padding:4px 8px;'
                f'box-shadow:0 1px 2px rgba(0,0,0,.08)">{_extract_body(results[name]["html"])}</div>')
        else:
            tb = (errors.get(name) or "unknown error").replace("<", "&lt;")
            parts.append(
                f'<div style="background:#fdecea;border-radius:6px;padding:10px 14px">'
                f'<b>{name} failed</b><pre style="font-size:11px;white-space:pre-wrap">{tb}</pre></div>')

    parts.append("</div></body></html>")
    return "\n".join(parts)
