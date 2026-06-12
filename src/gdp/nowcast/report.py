"""
nowcast_report.py — GDP Nowcast Report Generation
===================================================
Generates human-readable TXT and HTML reports.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from gdp.nowcast.news_decomposition import NewsItem, format_news
from gdp.nowcast.probability import format_probability_table


def format_daily_report(
    headline: float,
    bridge_forecast: float,
    factor_forecast: float,
    ci_lower: float,
    ci_upper: float,
    headline_change: float,
    target_quarter: str,
    component_forecasts: dict,
    component_configs: dict,
    news: list,
    probabilities: dict,
    freshness: dict,
    run_date: str = None,
    kalman_forecast: float = None,
    interval_label: str = None,
) -> str:
    """Generate plain-text daily nowcast report."""
    if run_date is None:
        run_date = date.today().strftime("%Y-%m-%d")

    change_str = f"{headline_change:+.2f}pp" if headline_change != 0 else "unchanged"

    lines = [
        f"{'=' * 60}",
        f" GDP NOWCAST — {target_quarter}",
        f" Run date: {run_date}",
        f"{'=' * 60}",
        f"",
        f" Bridge:   {bridge_forecast:.1f}%  |  Factor:  {factor_forecast:.1f}%  |  "
        + (f"Kalman: {kalman_forecast:.1f}%  |  " if kalman_forecast is not None and kalman_forecast == kalman_forecast else "")
        + f"Ensemble: {headline:.1f}%",
        f" 90% CI: [{ci_lower:.1f}% — {ci_upper:.1f}%]"
        + (f"  ({interval_label})" if interval_label else ""),
        f" vs yesterday: {change_str}",
        f"",
        f"{'-' * 60}",
        f"Component Attribution (Bridge Model):",
    ]

    for key, fc in component_forecasts.items():
        cfg = component_configs.get(key, {})
        label = cfg.get("label", key) if isinstance(cfg, dict) else getattr(cfg, "label", key)
        weight = cfg.get("weight", 0) if isinstance(cfg, dict) else getattr(cfg, "weight", 0)
        weight_pct = f"{weight * 100:.0f}%" if abs(weight) < 1 else f"{weight:.0f}%"
        lines.append(f"  {label:35s} {fc:+.1f}pp  ({weight_pct})")

    lines.append("")
    lines.append(format_probability_table(probabilities))
    lines.append("")
    lines.append(format_news(news, headline_change))
    lines.append("")

    if freshness:
        lines.append("Data Freshness:")
        for series, last_date in sorted(freshness.items()):
            age = (date.today() - date.fromisoformat(str(last_date)[:10])).days
            lines.append(f"  {series:25s} {str(last_date)[:10]}  ({age} days old)")

    lines.append(f"\n{'=' * 60}")
    return "\n".join(lines)


def format_html_report(
    headline: float,
    target_quarter: str,
    component_forecasts: dict,
    component_configs: dict,
    probabilities: dict,
    run_date: str = None,
    ci_lower: float = None,
    ci_upper: float = None,
    interval_label: str = None,
) -> str:
    """Generate simple HTML report."""
    if run_date is None:
        run_date = date.today().strftime("%Y-%m-%d")

    rows = ""
    for key, fc in component_forecasts.items():
        cfg = component_configs.get(key, {})
        label = cfg.get("label", key) if isinstance(cfg, dict) else getattr(cfg, "label", key)
        weight = cfg.get("weight", 0) if isinstance(cfg, dict) else getattr(cfg, "weight", 0)
        rows += f"<tr><td>{label}</td><td>{fc:+.2f}%</td><td>{weight*100:.0f}%</td></tr>\n"

    prob_rows = ""
    labels = {"lt_0": "P(GDP < 0%)", "gt_0": "P(GDP > 0%)", "gt_2": "P(GDP > 2%)", "gt_3": "P(GDP > 3%)"}
    for key, label in labels.items():
        if key in probabilities:
            prob_rows += f"<tr><td>{label}</td><td>{probabilities[key]:.0%}</td></tr>\n"

    ci_html = ""
    if ci_lower is not None and ci_upper is not None \
            and ci_lower == ci_lower and ci_upper == ci_upper:
        label = f" <em>({interval_label})</em>" if interval_label else ""
        ci_html = f"<p>90% CI: [{ci_lower:.1f}% — {ci_upper:.1f}%]{label}</p>"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GDP Nowcast — {target_quarter}</title>
<style>
body {{ font-family: monospace; max-width: 700px; margin: 2em auto; }}
h1 {{ font-size: 1.4em; }}
table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
.headline {{ font-size: 1.8em; font-weight: bold; }}
</style></head><body>
<h1>GDP Nowcast — {target_quarter}</h1>
<p>Run date: {run_date}</p>
<p class="headline">Ensemble: {headline:.1f}%</p>
{ci_html}
<h2>Component Attribution</h2>
<table><tr><th>Component</th><th>Contribution</th><th>Weight</th></tr>
{rows}</table>
<h2>Probabilities</h2>
<table><tr><th>Threshold</th><th>Probability</th></tr>
{prob_rows}</table>
</body></html>"""
