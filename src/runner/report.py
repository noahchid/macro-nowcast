"""
report.py — Combined macro nowcast report (text + HTML)
========================================================
Builds ONE report from the per-system daily results:

  1. Top banner with any system errors (degraded-run mode)
  2. Data-freshness warnings, surfaced prominently
  3. Summary: each system's headline numbers + calibrated 90% CIs

The plain-text report is the email's multipart/alternative fallback; the HTML
email is a single cohesive dashboard rendered by runner/email_render from the
same structured results (no per-system HTML is embedded any more, so all three
systems share one visual language and the layout is Outlook/Gmail-safe).
"""
from __future__ import annotations

import numpy as np

from runner.email_render import render_dashboard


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


def build_text_report(results: dict, errors: dict, today_str: str,
                      global_brief: dict | None = None) -> str:
    """Combined plain-text report (email multipart/alternative fallback)."""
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
        lines.append("  !! DATA AND MODEL NOTICES")
        for w in warnings:
            lines.append(f"  !! {w}")
        lines.append("")

    if "fed" in results:
        from fed.render import text_section
        lines += [text_section(results["fed"]), ""]

    # 3. Summary
    lines.append("  SUMMARY")
    lines.append(THIN)
    lines += _summary_lines(results, errors)
    lines.append("")

    # Global dashboard brief sits below the US systems.
    if global_brief:
        from runner.global_brief import text_section as global_text
        lines += [global_text(global_brief), ""]
    lines += [SEP, ""]

    # 4. Per-system full text sections (verbatim system reports)
    for name in ("inflation", "labor", "gdp"):
        header = f"  {name.upper()} — FULL REPORT"
        lines += ["", SEP, header, SEP, ""]
        if name in results:
            lines.append(results[name]["text"])
        else:
            lines.append(f"  {name} failed — traceback:\n")
            lines.append(errors.get(name, "unknown error"))

    return "\n".join(lines)


def build_html_report(results: dict, errors: dict, today_str: str,
                      global_brief: dict | None = None,
                      weekly_releases: dict | None = None) -> str:
    """Combined HTML email — one cohesive, client-robust dashboard rendered
    from structured per-system results (see runner/email_render). The rich
    per-system HTML reports are still written to disk for the archive."""
    return render_dashboard(results, errors, today_str, global_brief=global_brief,
                            weekly_releases=weekly_releases)
