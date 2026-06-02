"""
nowcast_report.py — Labor Market Report Generation
=====================================================
Generates regime-signal-focused TXT and HTML reports.

Primary output is the regime assessment (trend, Sahm, composite score).
Model-based forecasts are included as secondary/experimental section.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from labor.nowcast.regime_signal import LaborRegimeSignal


REGIME_LABELS = {
    "expansion": "EXPANSION",
    "softening": "SOFTENING",
    "deteriorating": "DETERIORATING",
    "recession_warning": "RECESSION WARNING",
}


def format_regime_report(signal: LaborRegimeSignal, run_date: str = None) -> str:
    """Generate plain-text daily regime report."""
    if run_date is None:
        run_date = date.today().strftime("%Y-%m-%d")

    regime_label = REGIME_LABELS.get(signal.regime, signal.regime.upper())
    score_bar = "#" * int(signal.regime_score * 20) + "." * (20 - int(signal.regime_score * 20))

    lines = [
        f"{'=' * 60}",
        f" LABOR MARKET SIGNAL — {regime_label}",
        f" Run date: {run_date}",
        f" Regime score: [{score_bar}] {signal.regime_score:.2f}",
        f"{'=' * 60}",
        f"",
        f" CLAIMS",
        f"   Latest:          {signal.claims_latest:>10,.0f}",
        f"   4-week MA:       {signal.claims_4wma:>10,.0f}",
        f"   13-week MA:      {signal.claims_13wma:>10,.0f}",
        f"   3-month trend:   {signal.claims_3m_change_pct:>+9.1f}%  ({signal.claims_trend})",
        f"   Year-over-year:  {signal.claims_yoy_pct:>+9.1f}%",
        f"",
        f" UNEMPLOYMENT",
        f"   Current rate:    {signal.unemployment_current:>9.1f}%",
        f"   Trend:           {signal.unemployment_trend:>10s}",
        f"   Sahm indicator:  {signal.sahm_indicator:>9.3f}pp",
    ]

    if signal.sahm_threshold_distance > 0:
        lines.append(f"   Distance to trigger: {signal.sahm_threshold_distance:>6.3f}pp")
    else:
        lines.append(f"   *** SAHM RULE TRIGGERED ***")

    lines += [
        f"",
        f" PAYROLLS",
        f"   Latest print:    {signal.nfp_latest:>+9,.0f}K",
        f"   3-month avg:     {signal.nfp_3m_avg:>+9,.0f}K",
        f"   12-month avg:    {signal.nfp_12m_avg:>+9,.0f}K  (baseline expectation)",
        f"   Trend:           {signal.nfp_trend:>10s}",
        f"   vs 12m baseline: {signal.nfp_breadth:>+9,.0f}K",
    ]

    if signal.flags:
        lines += [
            f"",
            f"{'-' * 60}",
            f" ALERTS:",
        ]
        for flag in signal.flags:
            lines.append(f"   * {flag}")

    lines.append(f"\n{'=' * 60}")
    return "\n".join(lines)


def format_regime_html(signal: LaborRegimeSignal, run_date: str = None) -> str:
    """Generate HTML regime report."""
    if run_date is None:
        run_date = date.today().strftime("%Y-%m-%d")

    regime_label = REGIME_LABELS.get(signal.regime, signal.regime.upper())
    regime_color = {
        "expansion": "#2e7d32",
        "softening": "#f9a825",
        "deteriorating": "#e65100",
        "recession_warning": "#b71c1c",
    }.get(signal.regime, "#333")

    flags_html = ""
    if signal.flags:
        flags_html = "<h2>Alerts</h2><ul>"
        for f in signal.flags:
            flags_html += f"<li>{f}</li>"
        flags_html += "</ul>"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Labor Market Signal</title>
<style>
body {{ font-family: -apple-system, monospace; max-width: 700px; margin: 2em auto; }}
h1 {{ font-size: 1.4em; }}
.regime {{ font-size: 1.6em; font-weight: bold; color: {regime_color}; margin: 0.5em 0; }}
.score {{ font-family: monospace; color: #666; }}
table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
.alert {{ background: #fff3e0; border-left: 4px solid #e65100; padding: 8px 12px; margin: 4px 0; }}
</style></head><body>
<h1>Labor Market Signal</h1>
<p>Run date: {run_date}</p>
<p class="regime">{regime_label}</p>
<p class="score">Score: {signal.regime_score:.2f} / 1.00</p>

<h2>Claims</h2>
<table>
<tr><td>Latest</td><td>{signal.claims_latest:,.0f}</td></tr>
<tr><td>4-week MA</td><td>{signal.claims_4wma:,.0f}</td></tr>
<tr><td>13-week MA</td><td>{signal.claims_13wma:,.0f}</td></tr>
<tr><td>3-month trend</td><td>{signal.claims_3m_change_pct:+.1f}% ({signal.claims_trend})</td></tr>
<tr><td>Year-over-year</td><td>{signal.claims_yoy_pct:+.1f}%</td></tr>
</table>

<h2>Unemployment</h2>
<table>
<tr><td>Current rate</td><td>{signal.unemployment_current:.1f}%</td></tr>
<tr><td>Trend</td><td>{signal.unemployment_trend}</td></tr>
<tr><td>Sahm indicator</td><td>{signal.sahm_indicator:.3f}pp</td></tr>
<tr><td>Distance to trigger</td><td>{signal.sahm_threshold_distance:.3f}pp</td></tr>
</table>

<h2>Payrolls</h2>
<table>
<tr><td>Latest print</td><td>{signal.nfp_latest:+,.0f}K</td></tr>
<tr><td>3-month avg</td><td>{signal.nfp_3m_avg:+,.0f}K</td></tr>
<tr><td>12-month avg (baseline)</td><td>{signal.nfp_12m_avg:+,.0f}K</td></tr>
<tr><td>Trend</td><td>{signal.nfp_trend}</td></tr>
</table>

{flags_html}
</body></html>"""
