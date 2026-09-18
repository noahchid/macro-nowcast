"""
nowcast_report.py — Human-Readable Daily Nowcast Report
=========================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from inflation.nowcast.daily_engine import NowcastResult
from inflation.nowcast.news_decomposition import NewsDecomposition
from inflation.nowcast.probability import format_probability_table, format_probability_html
from inflation.nowcast.forecast_tracker import ForecastRecap


# CPI release calendar (from release_signal.py)
from inflation.data.calendar import CPI_RELEASES


def _next_release_info(nowcast):
    month = nowcast.next_unpublished_month
    if month is None:
        return 'Next unpublished CPI: schedule unavailable'
    key = month.strftime('%Y-%m')
    path = nowcast.forecast_path.get(key, {})
    text = f'Next unpublished CPI: {month.strftime("%B %Y")} (release {CPI_RELEASES.get(key, "TBD")})'
    if path and pd.notna(path.get('headline')) and pd.notna(path.get('core')):
        text += f" — headline {path['headline']:.2f}%, core {path['core']:.2f}%"
    return text


def format_daily_report(
    nowcast: NowcastResult,
    news: NewsDecomposition,
    macro: pd.DataFrame,
    recap: ForecastRecap | None = None,
    freshness_warnings: list[str] | None = None,
) -> str:
    """Generate the full daily nowcast report."""
    today = nowcast.date
    target = nowcast.target_month
    target_str = target.strftime("%B %Y")

    # Find next CPI release date
    ref_key = target.strftime("%Y-%m")
    release_date = CPI_RELEASES.get(ref_key, "TBD")
    if release_date != "TBD":
        release_dt = pd.Timestamp(release_date)
        days_to = (release_dt - today).days
        release_info = f"{release_date}  ({days_to} days)"
    else:
        release_info = "TBD"

    sep = "=" * 66
    thin = "-" * 66

    lines = [
        sep,
        f"  DAILY INFLATION NOWCAST  --  {today.strftime('%Y-%m-%d')} ({today.strftime('%a')})",
        f"  Target: {target_str} CPI (releasing {release_info})",
        f"  {_next_release_info(nowcast)}",
        sep,
        "",
    ]

    # --- Stale-predictor warnings (prominent, in the header) ---
    if freshness_warnings:
        lines.append("  !! DATA FRESHNESS WARNINGS")
        for w in freshness_warnings:
            lines.append(f"  !! {w}")
        lines += ["", thin, ""]

    # --- Headline / Core ---
    lines.append("  TODAY'S NOWCAST")

    # Format interval string if available
    def _interval_str(lower, upper, confidence):
        if lower is not None and upper is not None:
            pct = int(confidence * 100)
            return f"  [{lower:.2f}% — {upper:.2f}%]  ({pct}% CI)"
        return ""

    hl_ci = _interval_str(nowcast.headline_lower, nowcast.headline_upper, nowcast.confidence)
    cr_ci = _interval_str(nowcast.core_lower, nowcast.core_upper, nowcast.confidence)

    if news.is_first_run:
        lines += [
            f"  Headline CPI YoY:   {nowcast.headline:.2f}%   (first run — no comparison)",
            f"  Core CPI YoY:       {nowcast.core:.2f}%",
        ]
    else:
        hl_delta = news.headline_delta
        cr_delta = news.core_delta
        lines += [
            f"  Headline CPI YoY:   {nowcast.headline:.2f}%   "
            f"(yesterday: {news.yesterday_headline:.2f}%,  {_delta_str(hl_delta)})",
            f"  Core CPI YoY:       {nowcast.core:.2f}%   "
            f"(yesterday: {news.yesterday_core:.2f}%,  {_delta_str(cr_delta)})",
        ]

    if hl_ci:
        lines += [
            f"  Headline CI:       {hl_ci}",
            f"  Core CI:           {cr_ci}",
        ]
        if getattr(nowcast, "calibrated", False):
            lines.append("  (intervals from out-of-sample errors)")

    # Market context
    be5 = macro["breakeven_5y"].dropna()
    be10 = macro["breakeven_10y"].dropna()
    clev = macro["exp_cleveland_1y"].dropna()
    if len(clev) > 0:
        lines += [
            "",
            f"  vs Cleveland Fed 1Y: {nowcast.headline - clev.iloc[-1]:+.2f}pp",
            f"  vs 5Y TIPS BE:       {nowcast.headline - be5.iloc[-1]:+.2f}pp" if len(be5) > 0 else "",
        ]

    lines.append("")

    # --- Probability Table ---
    if nowcast.threshold_probs:
        lines += [thin]
        lines += format_probability_table(nowcast.threshold_probs)
        if getattr(nowcast, "calibrated", False):
            lines.append("  (probabilities calibrated on out-of-sample errors)")
        lines.append("")

    # --- News Decomposition ---
    lines += [thin, "  NEWS: WHAT CHANGED SINCE YESTERDAY", thin]

    if news.is_first_run:
        lines.append("  First run — no prior nowcast to compare against.")
    else:
        # Show items that moved
        movers = [item for item in news.items if abs(item.delta) > 0.005]
        unchanged_count = len(news.items) - len(movers)

        if movers:
            lines.append(
                f"  {'Item':<28} {'Delta FC':>9}  {'Contrib':>9}  Driver"
            )
            for item in movers:
                # Find which data drove this change
                driver = _find_driver(item.item_key, news.data_changes)
                lines.append(
                    f"  {item.item_label:<28} {item.delta:>+8.2f}pp  "
                    f"{item.contribution:>+8.3f}pp  {driver}"
                )
        else:
            lines.append("  No significant changes in any item today.")

        if unchanged_count > 0:
            lines.append(f"  [{unchanged_count} items unchanged — monthly predictors only]")

    lines.append("")

    # --- Data Changes ---
    if news.data_changes:
        lines += [thin, "  DATA CHANGES", thin]
        for dc in news.data_changes[:10]:
            lines.append(
                f"  {dc.label:<22} {dc.yesterday_val:>10.2f} -> {dc.today_val:>10.2f}  "
                f"({dc.pct_change:+.1f}%)"
            )
        lines.append("")

    # --- Full Item Breakdown ---
    lines += [thin, "  FULL ITEM BREAKDOWN", thin]
    lines.append(
        f"  {'Item':<28} {'Nowcast':>9}  {'Weight':>7}  {'Contrib':>8}  {'As of':<10}"
    )

    for item in sorted(news.items, key=lambda x: x.weight, reverse=True):
        fc = nowcast.item_nowcasts.get(item.item_key, np.nan)
        is_daily = nowcast.item_is_daily_updated.get(item.item_key, False)
        marker = "*" if is_daily else " "
        as_of_label, _, _ = _item_freshness(
            item.item_key, is_daily, nowcast.data_freshness, today
        )

        if np.isnan(fc):
            lines.append(
                f"  {marker} {item.item_label:<26}      N/A  {item.weight:>6.1%}       N/A  {as_of_label:<10}"
            )
        else:
            contrib = item.contribution if not news.is_first_run else fc * item.weight
            lines.append(
                f"  {marker} {item.item_label:<26} {fc:>8.2f}%  {item.weight:>6.1%}  {contrib:>+7.2f}pp  {as_of_label:<10}"
            )

    market_summary = _market_freshness_summary(nowcast.data_freshness, today)
    if market_summary:
        lines += ["", f"  {market_summary}"]

    # --- Manheim (used vehicles) freshness ---
    manheim_summary = _manheim_freshness_summary(macro, today)
    if manheim_summary:
        lines += [f"  {manheim_summary}"]

    # --- Forecast Recap (post-CPI release) ---
    if recap is not None:
        lines += [thin, f"  FORECAST RECAP: {recap.target_month} CPI", thin]
        lines += [
            f"  Release date:         {recap.release_date}",
            f"  Days tracked:         {recap.n_days_tracked}",
            "",
            f"  {'':28} {'Headline':>10}  {'Core':>10}",
            f"  {'Actual CPI YoY':<28} {recap.actual_headline:>9.2f}%  {recap.actual_core:>9.2f}%",
            f"  {'Final forecast':<28} {recap.final_forecast_headline:>9.2f}%  {recap.final_forecast_core:>9.2f}%",
            f"  {'Error (fc - actual)':<28} {recap.error_headline:>+9.2f}pp  {recap.error_core:>+9.2f}pp",
            "",
            f"  {'First forecast':<28} {recap.first_forecast_headline:>9.2f}%  {recap.first_forecast_core:>9.2f}%",
            f"  {'Drift over period':<28} "
            f"{recap.final_forecast_headline - recap.first_forecast_headline:>+9.2f}pp  "
            f"{recap.final_forecast_core - recap.first_forecast_core:>+9.2f}pp",
        ]
        if recap.convergence_headline:
            lines += ["", "  WEEKLY FORECAST EVOLUTION (headline)"]
            for snap in recap.convergence_headline:
                err = snap["headline"] - recap.actual_headline
                lines.append(
                    f"    {snap['date']}   {snap['headline']:.2f}%   (error {err:+.2f}pp)"
                )

        if recap.item_attribution:
            lines += [
                "",
                "  WHERE THE MISS CAME FROM (top contributors to headline error)",
                f"  {'Item':<28} {'Weight':>7}  {'Forecast':>9}  {'Actual':>8}  {'Error':>8}  {'Contrib':>9}",
            ]
            for a in recap.item_attribution[:8]:
                lines.append(
                    f"  {a.item_label:<28} {a.weight:>6.1%}  {a.forecast:>8.2f}%  "
                    f"{a.actual:>7.2f}%  {a.error:>+7.2f}pp  {a.contribution:>+8.3f}pp"
                )
            total_explained = sum(a.contribution for a in recap.item_attribution)
            lines.append(
                f"  {'Sum of contributions':<28} "
                f"{'':>7}  {'':>9}  {'':>8}  {'':>8}  {total_explained:>+8.3f}pp"
            )
        lines.append("")

    lines += ["", sep, ""]
    return "\n".join(lines)


def format_html_report(
    nowcast: NowcastResult,
    news: NewsDecomposition,
    macro: pd.DataFrame,
    recap: ForecastRecap | None = None,
    freshness_warnings: list[str] | None = None,
) -> str:
    """Generate a mobile-friendly HTML email for the daily nowcast."""
    today = nowcast.date
    target = nowcast.target_month
    target_str = target.strftime("%B %Y")

    ref_key = target.strftime("%Y-%m")
    release_date = CPI_RELEASES.get(ref_key, "TBD")
    if release_date != "TBD":
        release_dt = pd.Timestamp(release_date)
        days_to = (release_dt - today).days
        release_info = f"{release_date} &nbsp;({days_to} days)"
    else:
        release_info = "TBD"

    be5 = macro["breakeven_5y"].dropna()
    clev = macro["exp_cleveland_1y"].dropna()

    def delta_color(v: float) -> str:
        if abs(v) < 0.005:
            return "#888"
        return "#c0392b" if v > 0 else "#27ae60"

    def delta_html(v: float) -> str:
        if abs(v) < 0.005:
            return '<span style="color:#888">unchanged</span>'
        color = delta_color(v)
        return f'<span style="color:{color};font-weight:600">{v:+.2f}pp</span>'

    hl_delta = news.headline_delta if not news.is_first_run else 0.0
    cr_delta = news.core_delta if not news.is_first_run else 0.0

    # Market context rows
    mkt_rows = ""
    if len(clev) > 0:
        vs_clev = nowcast.headline - clev.iloc[-1]
        mkt_rows += (
            f'<tr><td style="color:#666;padding:2px 0">vs Cleveland Fed 1Y</td>'
            f'<td style="text-align:right;padding:2px 0">{delta_html(vs_clev)}</td></tr>'
        )
    if len(be5) > 0:
        vs_be5 = nowcast.headline - be5.iloc[-1]
        mkt_rows += (
            f'<tr><td style="color:#666;padding:2px 0">vs 5Y TIPS Breakeven</td>'
            f'<td style="text-align:right;padding:2px 0">{delta_html(vs_be5)}</td></tr>'
        )

    # News section
    movers = [item for item in news.items if abs(item.delta) > 0.005]
    unchanged_count = len(news.items) - len(movers)

    if news.is_first_run:
        news_html = "<p style='color:#666;margin:8px 0'>First run — no prior nowcast to compare against.</p>"
    elif not movers:
        news_html = (
            f"<p style='color:#888;margin:8px 0'>No significant changes today. "
            f"{unchanged_count} items driven by monthly predictors only.</p>"
        )
    else:
        rows = ""
        for item in movers:
            driver = _find_driver(item.item_key, news.data_changes)
            driver_html = f"<br><small style='color:#888'>{driver}</small>" if driver else ""
            rows += (
                f'<tr style="border-top:1px solid #eee">'
                f'<td style="padding:6px 8px 6px 0">{item.item_label}{driver_html}</td>'
                f'<td style="text-align:right;padding:6px 0;white-space:nowrap">{delta_html(item.delta)}</td>'
                f'<td style="text-align:right;padding:6px 0 6px 8px;white-space:nowrap;color:#555">{item.contribution:+.3f}pp</td>'
                f'</tr>'
            )
        news_html = (
            '<table style="width:100%;border-collapse:collapse;font-size:14px">'
            '<thead><tr style="color:#888;font-size:12px;text-transform:uppercase;letter-spacing:0.05em">'
            '<th style="text-align:left;padding-bottom:4px">Item</th>'
            '<th style="text-align:right;padding-bottom:4px">Forecast &#916;</th>'
            '<th style="text-align:right;padding-bottom:4px;padding-left:8px">Contrib</th>'
            f'</tr></thead><tbody>{rows}</tbody></table>'
        )
        if unchanged_count:
            news_html += f"<p style='color:#aaa;font-size:12px;margin:8px 0 0'>{unchanged_count} items unchanged (monthly predictors only)</p>"

    # Item breakdown table (with freshness column)
    item_rows = ""
    for item in sorted(news.items, key=lambda x: x.weight, reverse=True):
        fc = nowcast.item_nowcasts.get(item.item_key, float("nan"))
        is_daily = nowcast.item_is_daily_updated.get(item.item_key, False)
        dot_html = (
            '<span title="Updated with daily data" style="color:#2980b9;margin-right:4px;font-size:10px">&#9679;</span>'
            if is_daily else
            '<span style="margin-right:14px"></span>'
        )
        fc_html = "N/A" if np.isnan(fc) else f"{fc:.2f}%"
        as_of_label, as_of_color, _ = _item_freshness(
            item.item_key, is_daily, nowcast.data_freshness, today
        )
        item_rows += (
            f'<tr style="border-top:1px solid #eee">'
            f'<td style="padding:5px 0">{dot_html}{item.item_label}</td>'
            f'<td style="text-align:right;padding:5px 0;font-variant-numeric:tabular-nums">{fc_html}</td>'
            f'<td style="text-align:right;padding:5px 0 5px 8px;color:#555;font-variant-numeric:tabular-nums">{item.weight:.1%}</td>'
            f'<td style="text-align:right;padding:5px 0 5px 8px;font-size:11px;color:{as_of_color}">{as_of_label}</td>'
            f'</tr>'
        )

    item_table = (
        '<table style="width:100%;border-collapse:collapse;font-size:13px">'
        '<thead><tr style="color:#888;font-size:11px;text-transform:uppercase;letter-spacing:0.05em">'
        '<th style="text-align:left;padding-bottom:4px">Component</th>'
        '<th style="text-align:right;padding-bottom:4px">Nowcast</th>'
        '<th style="text-align:right;padding-bottom:4px;padding-left:8px">Weight</th>'
        '<th style="text-align:right;padding-bottom:4px;padding-left:8px">As of</th>'
        f'</tr></thead><tbody>{item_rows}</tbody></table>'
        '<p style="font-size:11px;color:#aaa;margin:8px 0 0">&#9679; updated with daily data today</p>'
    )

    market_summary = _market_freshness_summary(nowcast.data_freshness, today)

    # Forecast recap block (shown after CPI release)
    recap_block = ""
    if recap is not None:
        err_hl_color = "#c0392b" if abs(recap.error_headline) > 0.15 else "#27ae60"
        err_cr_color = "#c0392b" if abs(recap.error_core) > 0.15 else "#27ae60"
        drift_hl = recap.final_forecast_headline - recap.first_forecast_headline

        # Weekly evolution rows
        evo_rows = ""
        for snap in recap.convergence_headline:
            err = snap["headline"] - recap.actual_headline
            err_c = "#c0392b" if abs(err) > 0.15 else "#27ae60"
            evo_rows += (
                f'<tr style="border-top:1px solid #eee">'
                f'<td style="padding:4px 0;font-size:13px;color:#555">{snap["date"]}</td>'
                f'<td style="text-align:right;padding:4px 0;font-size:13px;'
                f'font-variant-numeric:tabular-nums">{snap["headline"]:.2f}%</td>'
                f'<td style="text-align:right;padding:4px 0 4px 8px;font-size:13px;'
                f'color:{err_c};font-variant-numeric:tabular-nums">{err:+.2f}pp</td>'
                f'</tr>'
            )

        drift_cr = recap.final_forecast_core - recap.first_forecast_core

        def _stat_row(label: str, actual: float, final: float, err: float,
                      first: float, drift: float, err_color: str) -> str:
            return f"""
    <div style="font-size:11px;color:#886800;text-transform:uppercase;letter-spacing:0.06em;margin:12px 0 6px">{label}</div>
    <div style="display:flex;gap:12px;flex-wrap:wrap">
      <div style="flex:1;min-width:110px;background:#fff;border-radius:6px;padding:12px;border:1px solid #e8e0c0">
        <div style="font-size:10px;color:#888;text-transform:uppercase;margin-bottom:4px">Actual</div>
        <div style="font-size:24px;font-weight:700;color:#1a1a2e">{actual:.2f}%</div>
      </div>
      <div style="flex:1;min-width:110px;background:#fff;border-radius:6px;padding:12px;border:1px solid #e8e0c0">
        <div style="font-size:10px;color:#888;text-transform:uppercase;margin-bottom:4px">Final Forecast</div>
        <div style="font-size:24px;font-weight:700;color:#1a1a2e">{final:.2f}%</div>
        <div style="font-size:11px;color:#888;margin-top:2px">first: {first:.2f}%  &nbsp;drift: {drift:+.2f}pp</div>
      </div>
      <div style="flex:1;min-width:110px;background:#fff;border-radius:6px;padding:12px;border:1px solid #e8e0c0">
        <div style="font-size:10px;color:#888;text-transform:uppercase;margin-bottom:4px">Error</div>
        <div style="font-size:24px;font-weight:700;color:{err_color}">{err:+.2f}pp</div>
      </div>
    </div>"""

        headline_row = _stat_row(
            "Headline CPI YoY",
            recap.actual_headline, recap.final_forecast_headline, recap.error_headline,
            recap.first_forecast_headline, drift_hl, err_hl_color,
        )
        core_row = _stat_row(
            "Core CPI YoY",
            recap.actual_core, recap.final_forecast_core, recap.error_core,
            recap.first_forecast_core, drift_cr, err_cr_color,
        )

        # Item attribution table
        attribution_block = ""
        if recap.item_attribution:
            attrib_rows = ""
            for a in recap.item_attribution[:8]:
                contrib_color = "#c0392b" if abs(a.contribution) > 0.03 else (
                    "#e67e22" if abs(a.contribution) > 0.01 else "#888"
                )
                err_color = "#c0392b" if abs(a.error) > 0.5 else (
                    "#e67e22" if abs(a.error) > 0.2 else "#888"
                )
                attrib_rows += (
                    f'<tr style="border-top:1px solid #eee">'
                    f'<td style="padding:5px 0;font-size:13px">{a.item_label}</td>'
                    f'<td style="text-align:right;padding:5px 0;font-size:12px;color:#888">{a.weight:.1%}</td>'
                    f'<td style="text-align:right;padding:5px 0 5px 8px;font-size:13px;'
                    f'font-variant-numeric:tabular-nums">{a.forecast:.2f}%</td>'
                    f'<td style="text-align:right;padding:5px 0 5px 8px;font-size:13px;'
                    f'font-variant-numeric:tabular-nums">{a.actual:.2f}%</td>'
                    f'<td style="text-align:right;padding:5px 0 5px 8px;font-size:13px;'
                    f'color:{err_color};font-variant-numeric:tabular-nums">{a.error:+.2f}pp</td>'
                    f'<td style="text-align:right;padding:5px 0 5px 8px;font-size:13px;'
                    f'color:{contrib_color};font-weight:600;font-variant-numeric:tabular-nums">'
                    f'{a.contribution:+.3f}pp</td>'
                    f'</tr>'
                )
            total_explained = sum(a.contribution for a in recap.item_attribution)
            attribution_block = f"""
    <div style="font-size:11px;color:#886800;text-transform:uppercase;letter-spacing:0.06em;margin:16px 0 6px">
      Where The Miss Came From
    </div>
    <table style="width:100%;border-collapse:collapse">
      <thead><tr style="color:#aaa;font-size:10px;text-transform:uppercase;letter-spacing:0.05em">
        <th style="text-align:left;padding-bottom:3px">Item</th>
        <th style="text-align:right;padding-bottom:3px">Wt</th>
        <th style="text-align:right;padding-bottom:3px;padding-left:8px">Forecast</th>
        <th style="text-align:right;padding-bottom:3px;padding-left:8px">Actual</th>
        <th style="text-align:right;padding-bottom:3px;padding-left:8px">Error</th>
        <th style="text-align:right;padding-bottom:3px;padding-left:8px">Contrib</th>
      </tr></thead>
      <tbody>{attrib_rows}</tbody>
    </table>
    <div style="font-size:11px;color:#888;margin-top:6px">
      Top {min(8, len(recap.item_attribution))} contributors &nbsp;&middot;&nbsp;
      Sum of contributions: {total_explained:+.3f}pp
      (vs total headline error {recap.error_headline:+.2f}pp)
    </div>"""

        recap_block = f"""
  <div style="background:#fffbf0;margin-top:1px;padding:16px 20px;border-left:2px solid #f0c040;border-right:1px solid #e0e0e0">
    <div style="font-size:11px;color:#886800;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px">
      Forecast Recap &mdash; {recap.target_month} CPI (released {recap.release_date})
    </div>
    <div style="font-size:12px;color:#666;margin-bottom:8px">Tracked {recap.n_days_tracked} days</div>
    {headline_row}
    {core_row}
    {attribution_block}
    <div style="font-size:11px;color:#886800;text-transform:uppercase;letter-spacing:0.06em;margin:12px 0 6px">
      Weekly Forecast Evolution (headline)
    </div>
    <table style="width:100%;border-collapse:collapse">
      <thead><tr style="color:#aaa;font-size:10px;text-transform:uppercase;letter-spacing:0.05em">
        <th style="text-align:left;padding-bottom:3px">Week</th>
        <th style="text-align:right;padding-bottom:3px">Forecast</th>
        <th style="text-align:right;padding-bottom:3px;padding-left:8px">Error</th>
      </tr></thead>
      <tbody>{evo_rows}</tbody>
    </table>
  </div>"""

    # Prediction interval lines for big numbers
    hl_ci_html = ""
    cr_ci_html = ""
    if nowcast.headline_lower is not None and nowcast.headline_upper is not None:
        pct = int(nowcast.confidence * 100)
        ci_note = (
            '<div style="font-size:10px;color:#aaa;margin-top:2px">'
            'intervals from out-of-sample errors</div>'
            if getattr(nowcast, "calibrated", False) else ""
        )
        hl_ci_html = (
            f'<div style="font-size:12px;color:#888;margin-top:4px">'
            f'[{nowcast.headline_lower:.2f}% — {nowcast.headline_upper:.2f}%] {pct}% CI'
            f'</div>{ci_note}'
        )
        cr_ci_html = (
            f'<div style="font-size:12px;color:#888;margin-top:4px">'
            f'[{nowcast.core_lower:.2f}% — {nowcast.core_upper:.2f}%] {pct}% CI'
            f'</div>{ci_note}'
        )

    yesterday_line = ""
    if not news.is_first_run:
        yesterday_line = (
            f'<div style="font-size:13px;color:#888;margin-top:4px">'
            f'Yesterday: Headline {news.yesterday_headline:.2f}% &nbsp;|&nbsp; Core {news.yesterday_core:.2f}%'
            f'</div>'
        )

    mkt_block = f'<table style="margin-top:12px;width:100%">{mkt_rows}</table>' if mkt_rows else ""

    # Probability table
    prob_block = ""
    if nowcast.threshold_probs:
        prob_html = format_probability_html(nowcast.threshold_probs)
        prob_note = (
            '<div style="font-size:10px;color:#aaa;margin-top:8px">'
            'probabilities calibrated on out-of-sample errors</div>'
            if getattr(nowcast, "calibrated", False) else ""
        )
        prob_block = (
            '<div style="background:#fff;margin-top:1px;padding:16px 20px;'
            'border-left:1px solid #e0e0e0;border-right:1px solid #e0e0e0">'
            '<div style="font-size:11px;color:#888;text-transform:uppercase;'
            'letter-spacing:0.08em;margin-bottom:10px">Market Probabilities</div>'
            f'{prob_html}{prob_note}</div>'
        )

    # Stale-predictor warning banner (prominent, directly under the header)
    warning_banner = ""
    if freshness_warnings:
        warning_rows = "".join(
            f'<div style="font-size:13px;color:#7a1f1f;margin-top:4px">&#9888; {w}</div>'
            for w in freshness_warnings
        )
        warning_banner = (
            '<div style="background:#fdecea;border-left:4px solid #c0392b;'
            'padding:12px 20px;border-right:1px solid #e0e0e0">'
            '<div style="font-size:11px;color:#c0392b;font-weight:700;'
            'text-transform:uppercase;letter-spacing:0.08em">Data Freshness Warnings</div>'
            f'{warning_rows}</div>'
        )

    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0;padding:0;background:#f5f5f5;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif">
<div style="max-width:600px;margin:0 auto;padding:16px">

  <div style="background:#1a1a2e;color:#fff;border-radius:8px 8px 0 0;padding:16px 20px">
    <div style="font-size:12px;color:#aaa;letter-spacing:0.08em;text-transform:uppercase">Daily Inflation Nowcast</div>
    <div style="font-size:15px;margin-top:2px">{today.strftime('%A, %B %-d, %Y')}</div>
    <div style="font-size:12px;color:#aaa;margin-top:4px">Target: {target_str} CPI &nbsp;&middot;&nbsp; Release: {release_info}</div>
    <div style="font-size:12px;color:#aaa;margin-top:4px">{_next_release_info(nowcast)}</div>
  </div>

  {warning_banner}

  <div style="background:#fff;padding:20px;border-left:1px solid #e0e0e0;border-right:1px solid #e0e0e0">
    <div style="display:flex;gap:16px;flex-wrap:wrap">
      <div style="flex:1;min-width:140px;background:#f8f9fa;border-radius:8px;padding:16px">
        <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:6px">Headline CPI YoY</div>
        <div style="font-size:32px;font-weight:700;color:#1a1a2e;line-height:1">{nowcast.headline:.2f}%</div>
        <div style="margin-top:6px;font-size:13px">{delta_html(hl_delta)}</div>
        {hl_ci_html}
      </div>
      <div style="flex:1;min-width:140px;background:#f8f9fa;border-radius:8px;padding:16px">
        <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:6px">Core CPI YoY</div>
        <div style="font-size:32px;font-weight:700;color:#1a1a2e;line-height:1">{nowcast.core:.2f}%</div>
        <div style="margin-top:6px;font-size:13px">{delta_html(cr_delta)}</div>
        {cr_ci_html}
      </div>
    </div>
    {yesterday_line}
    {mkt_block}
  </div>

  {prob_block}

  {recap_block}

  <div style="background:#fff;margin-top:1px;padding:16px 20px;border-left:1px solid #e0e0e0;border-right:1px solid #e0e0e0">
    <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:10px">What Changed Today</div>
    {news_html}
  </div>

  <div style="background:#fff;margin-top:1px;padding:16px 20px;border-radius:0 0 8px 8px;border:1px solid #e0e0e0;border-top:none">
    <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:10px">Component Breakdown</div>
    {item_table}
    <div style="font-size:11px;color:#aaa;margin-top:10px">{market_summary}</div>
  </div>

  <div style="text-align:center;font-size:11px;color:#bbb;margin-top:12px;padding-bottom:8px">
    fed-inflation-forecast &nbsp;&middot;&nbsp; {today.strftime('%Y-%m-%d')}
  </div>

</div>
</body>
</html>"""


def _delta_str(delta: float) -> str:
    """Format a delta value."""
    if abs(delta) < 0.005:
        return "unchanged"
    return f"{delta:+.2f}pp"


ITEM_DAILY_PREDICTORS = {
    "energy": ["oil_wti", "gasoline_retail", "nat_gas"],
    "airfares": ["jet_fuel"],
    "transport_services": ["oil_wti"],
}


def _item_freshness(item_key: str, is_daily: bool, data_freshness: dict,
                    today: pd.Timestamp) -> tuple[str, str, int]:
    """
    Returns (label, color, age_days) describing how fresh this item's data is.
    Daily items show their predictor's last date; monthly items show 'monthly'.
    """
    if not is_daily:
        return ("monthly", "#bbb", -1)

    series = ITEM_DAILY_PREDICTORS.get(item_key, [])
    dates = [data_freshness[s] for s in series if s in data_freshness]
    if not dates:
        return ("today", "#27ae60", 0)

    last = max(dates)
    age = (today - last).days
    color = "#27ae60" if age <= 1 else ("#e67e22" if age <= 5 else "#c0392b")
    label = last.strftime("%b %-d")
    return (label, color, age)


def _find_driver(item_key: str, data_changes: list) -> str:
    """Find the data change most likely driving an item's forecast change."""
    item_series_map = ITEM_DAILY_PREDICTORS

    relevant = item_series_map.get(item_key, [])
    for dc in data_changes:
        if dc.series in relevant:
            return f"{dc.label}: {dc.yesterday_val:.2f}->{dc.today_val:.2f} ({dc.pct_change:+.1f}%)"

    return ""


def _market_freshness_summary(data_freshness: dict, today: pd.Timestamp) -> str:
    """One-line summary of market data freshness (for footer)."""
    market_series = ["breakeven_5y", "breakeven_10y", "fwd_5y5y"]
    dates = [data_freshness[s] for s in market_series if s in data_freshness]
    if not dates:
        return ""
    last = max(dates)
    age = (today - last).days
    return f"Market data as of {last.strftime('%Y-%m-%d')} ({age}d)"


def _manheim_freshness_summary(macro: pd.DataFrame, today: pd.Timestamp) -> str:
    """One-line summary of Manheim (used-vehicles predictor) freshness.

    If the Manheim data is stale beyond MANHEIM_STALE_THRESHOLD_MONTHS, emit a
    visible note that used-vehicles is running on the AR(1) fallback.
    """
    if "manheim_yoy" not in macro.columns:
        return ""
    s = macro["manheim_yoy"].dropna()
    if s.empty:
        return ""
    try:
        from inflation.data.external_loaders import manheim_staleness
    except Exception:
        return ""
    last_month = pd.Timestamp(s.index[-1])
    age, is_stale = manheim_staleness(last_month, run_date=today)
    base = f"Manheim data as of {last_month.strftime('%Y-%m')} ({age} month(s) old)"
    if is_stale:
        return (f"{base}\n  Used Vehicles: Manheim {age} months stale "
                "— AR(1) fallback in use")
    return base
