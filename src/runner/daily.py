#!/usr/bin/env python3
"""
daily.py — Unified daily macro nowcast (single entry point)
============================================================
Runs every system's daily nowcast in sequence, each inside its own
try/except: one system failing produces a degraded combined report with
an error banner, never a dead run.

Outputs:
  signals/{system}.json                          (per-signal MacroSignal)
  results/reports/{date}_macro_nowcast.txt/.html (combined report)
  per-system report files (written by the systems themselves)

Usage:
    python src/runner/daily.py              # fetch latest high-freq data
    python src/runner/daily.py --no-fetch   # cached data only
    python src/runner/daily.py --date 2026-06-11
"""
import sys
import argparse
import math
import traceback
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from shared.paths import REPORTS_DIR, SIGNALS_DIR  # noqa: E402


def _run_gdp(fetch, run_date, today, results: dict, errors: dict) -> None:
    # Per the GDP integration spec the yesterday-nowcast history I/O is owned
    # here: load yesterday's row, pass it in, persist the returned state.
    print("\n[gdp] running daily nowcast...", flush=True)
    try:
        from shared.paths import DATA_PROC
        from gdp.interface import daily_nowcast as gdp_daily
        from gdp.nowcast.news_decomposition import load_yesterday_nowcast, save_nowcast
        from gdp.nowcast.attribution import load_previous_attribution_state
        gdp_history = DATA_PROC / "gdp_daily_nowcast_history.csv"
        attribution_path = DATA_PROC / "gdp_attribution_state.json"
        yesterday = load_yesterday_nowcast(gdp_history, before_date=today)
        yesterday_attribution = load_previous_attribution_state(
            attribution_path, today.strftime("%Y-%m-%d"))
        results["gdp"] = gdp_daily(fetch=fetch, run_date=run_date,
                                   yesterday=yesterday, seed=42,
                                   persist_history=False,
                                   yesterday_attribution=yesterday_attribution)
        tn = results["gdp"]["today_nowcast"]
        save_nowcast({k: v for k, v in tn.items() if k not in ("date", "headline")},
                     tn["headline"], tn["date"],
                     path=DATA_PROC / "gdp_daily_nowcast.csv",
                     history_path=gdp_history)
        # Own containment: a state write failure must not fail GDP.
        try:
            state = results["gdp"].get("attribution_state")
            if state:
                from gdp.nowcast.attribution import save_attribution_state
                save_attribution_state(state, attribution_path)
        except Exception:
            print("[gdp] WARN: could not save attribution state:\n"
                  + traceback.format_exc(), flush=True)
    except SystemExit as e:
        errors["gdp"] = f"SystemExit: {e}"
        print(f"[gdp] ERROR (SystemExit {e})", flush=True)
    except Exception:
        errors["gdp"] = traceback.format_exc()
        print(f"[gdp] ERROR:\n{errors['gdp']}", flush=True)


ET = ZoneInfo("America/New_York")


def _refresh_release_calendar(fetch: bool) -> tuple[dict, list[str]]:
    """Refresh the official release calendar, then drop the Fed monitor's cached copy
    so this run's monitor and market pricing read the refreshed FOMC dates.
    ``fetch=False`` makes no requests and writes nothing. Never raises."""
    try:
        from shared.release_calendar.store import refresh_store
        store, warnings = refresh_store(fetch=fetch)
    except Exception:
        print("[calendar] ERROR:\n" + traceback.format_exc(), flush=True)
        warnings = ["Release calendar refresh failed; using last saved dates"]
        try:
            from shared.release_calendar.store import load_store
            store = load_store()
        except Exception:
            store = {"schema_version": 1, "sources": {}}
    try:
        from fed.monitor import reset_store_cache
        reset_store_cache()
    except Exception:
        print("[calendar] WARN: could not reset the Fed calendar cache:\n"
              + traceback.format_exc(), flush=True)
    return store, warnings


def _attach_calendar_warnings(results: dict, warnings: list[str]) -> None:
    """Calendar notices ride on the Fed result, or on results['calendar'] without one."""
    if not warnings:
        return
    target = results["fed"] if "fed" in results else results.setdefault("calendar", {})
    target.setdefault("warnings", []).extend(warnings)


def _attach_release_nowcast(results: dict, official_values: dict) -> None:
    """Release-to-release CPI m/m (``desk.cpi_nowcast``) onto the inflation result for the
    weekly CPI rows. A failure is one warning line; the weekly block still builds."""
    inflation = results.get("inflation")
    if not isinstance(inflation, dict) or inflation.get("result") is None:
        return
    try:
        from desk.cpi_nowcast import release_nowcast, release_signals
        nowcast = release_nowcast(inflation["result"], official_values)
        inflation["release_nowcast"] = nowcast
        inflation["release_signals"] = release_signals(nowcast) if nowcast else []
    except Exception:
        print("[calendar] WARN: release-to-release CPI nowcast failed:\n"
              + traceback.format_exc(), flush=True)
        _attach_calendar_warnings(results, ["Release-to-release CPI nowcast unavailable today"])


def _build_weekly(fetch: bool, today: pd.Timestamp, results: dict, store: dict) -> dict | None:
    """The "This week's releases" view from the already-refreshed calendar ``store``.
    Runs after the Fed monitor (the FOMC row reads results['fed']). The snapshot is
    saved only on a fetching run for today. Never raises: on failure it logs, adds
    one warning and returns None."""
    print("\n[calendar] building this week's releases...", flush=True)
    try:
        from inflation.data.release_calendar import load_state
        from shared.paths import DATA_PROC
        from shared.release_calendar.nasdaq import fetch_week, load_release_list
        from shared.release_calendar.official_values import fetch_official
        from shared.release_calendar.weekly import build_week_view, load_snapshot, save_snapshot
        day = today.date()
        is_today = day == date.today()
        clock = datetime.now(ET)
        now = clock if is_today else datetime.combine(day, clock.time(), ET)
        fed_rates = None
        try:
            from fed.live import load_series
            fed_rates = load_series(DATA_PROC, day)[0]["rate"]
        except Exception:
            print("[calendar] WARN: Fed target series unavailable:\n"
                  + traceback.format_exc(), flush=True)
        monday = day - timedelta(days=day.weekday())
        release_list = load_release_list()
        rows, nasdaq_error = fetch_week(monday, fetch=fetch)
        official_values, official_error = fetch_official(release_list, fetch=fetch, today=day)
        _attach_release_nowcast(results, official_values)
        view, state = build_week_view(day, now, store, load_state(), rows, nasdaq_error,
                                      release_list, results, load_snapshot(), fed_rates=fed_rates,
                                      official_values=official_values, official_error=official_error)
        if fetch and is_today:
            save_snapshot(state)
        print(f"[calendar] week of {view.get('week_of')}: {len(view.get('rows') or [])} releases, "
              f"{len(view.get('notices') or [])} notices", flush=True)
        return view
    except Exception:
        print("[calendar] ERROR:\n" + traceback.format_exc(), flush=True)
        _attach_calendar_warnings(results, ["This week's releases could not be built; see the daily run log"])
        return None


DESK_UNAVAILABLE = "Release desk unavailable today"


def _build_desk(fetch: bool, today: pd.Timestamp, results: dict) -> None:
    """The release desk (private site): records for this week's CPI and FOMC events, then the
    static site. Runs after ``_build_weekly`` (which puts the release-to-release CPI nowcast on
    the inflation result). Records are saved only on a fetching run for today in CI
    (``desk.build.ci_save_allowed``); a past run date is a replay (no previews, no render).
    Never raises: the desk's notices (no values) join the calendar warnings; a crash is one notice."""
    print("\n[desk] building release desk...", flush=True)
    try:
        from desk.build import build_desk, ci_save_allowed
        day = today.date()
        is_today = day == date.today()
        clock = datetime.now(ET)
        now = clock if is_today else datetime.combine(day, clock.time(), ET)
        inflation = results.get("inflation")
        nowcast = inflation.get("release_nowcast") if isinstance(inflation, dict) else None
        notices = build_desk(now, results=results, release_nowcast=nowcast, fetch=fetch,
                             save=fetch and is_today and ci_save_allowed(), replay=not is_today)
    except Exception as exc:
        # Type only: a traceback could carry record values into the public CI log.
        print(f"[desk] ERROR: {type(exc).__name__}", flush=True)
        notices = [DESK_UNAVAILABLE]
    _attach_calendar_warnings(results, notices)


NOWCAST_UNAVAILABLE = "GDP nowcast unavailable today"


def _forecast_for_view(gdp: dict | None) -> dict | None:
    """Footer line 2's forecast: the GDP headline and its effective bridge/factor/Kalman blend."""
    if not gdp or gdp.get("headline", {}).get("nowcast") is None:
        return None
    audit = getattr(gdp.get("result"), "ensemble_audit", None) or {}
    return {"value": float(gdp["headline"]["nowcast"]),
            "weights": dict(audit.get("effective_weights") or {})}


def _run_gdp_nowcast(fetch, run_date, today, results: dict, errors: dict) -> None:
    """The weekly-data GDP nowcast (``gdp.nowcast_hf``), beside the forecast.

    On success ``results['gdp']`` gains ``nowcast`` (the headline dict documented in
    ``email_render._gdp_card``) and ``nowcast_view``, so the card renders Layout A; without a
    GDP result both go to ``results['gdp_nowcast']``. Sources are refreshed and the signal,
    history and attribution state written only when ``fetch`` and the run date is today (a
    past-dated rerun must not stamp today's fetch with an old date). The view is checked by
    rendering the nowcast block once, so a malformed view is a failure here, where the reader
    is told, not only a log line in the card. Any failure (``SystemExit`` included) adds the
    ``NOWCAST_UNAVAILABLE`` notice (to GDP's warnings, else ``errors['gdp_nowcast']``), sets
    neither ``nowcast`` nor ``nowcast_view``, and leaves the forecast result as it was: the
    card falls back to the forecast card.
    """
    print("\n[gdp_nowcast] running weekly-data nowcast...", flush=True)
    gdp = results.get("gdp")
    persist = bool(fetch) and today.date() == date.today()
    try:
        from gdp.data.advance_gdp import load_advance_release_dates
        from gdp.nowcast_hf import attribution as att
        from gdp.nowcast_hf.compute import compute_nowcast, days_to_release
        from gdp.nowcast_hf.config import NOWCAST_CONFIG_PATH, load_nowcast_config
        from gdp.nowcast_hf.fit import load_gate
        from gdp.nowcast_hf.publish import publish
        from runner.email_gdp_components import render_nowcast_block

        run_day = today.date()
        output = compute_nowcast(run_day, fetch=persist)
        head = output.headline
        if not math.isfinite(float(head.value)):
            raise ValueError(f"no nowcast headline (rows missing: {', '.join(head.missing)})")
        cfg = load_nowcast_config(NOWCAST_CONFIG_PATH)
        state = att.build_state(output, cfg)
        attribution, note = att.safe_attribute(state, att.load_previous_state(run_day.isoformat()), cfg)
        try:
            release_dates = load_advance_release_dates()
        except (OSError, KeyError, ValueError):
            release_dates = None
        days = days_to_release(run_day, output.target_quarter, release_dates)
        view = att.build_view(output, attribution, cfg, load_gate(),
                              att.backtest_line(days, att.load_backtest_table()),
                              forecast=_forecast_for_view(gdp))
        render_nowcast_block(view)  # raises on a malformed view: fail here, with the notice
        nowcast = {"value": float(head.value), "change": view["headline_change"],
                   "ci": tuple(output.ci) if output.ci is not None else None,
                   "status": head.status, "missing": list(head.missing),
                   "target_quarter": "{0.year}-Q{0.quarter}".format(
                       pd.Timestamp(output.target_quarter).to_period("Q"))}
        notes = [note] if note else []
        if output.stale_sources:
            print(f"[gdp_nowcast] stale sources: {output.stale_sources}", flush=True)
        print(f"[gdp_nowcast] {nowcast['target_quarter']} {head.value:.2f}% ({head.status}), "
              f"{'persisting' if persist else 'not persisting'}", flush=True)
    except (Exception, SystemExit) as exc:  # SystemExit: a loader may sys.exit(), as _run_gdp's do
        if isinstance(exc, SystemExit):
            print(f"[gdp_nowcast] ERROR (SystemExit {exc})", flush=True)
        else:
            print("[gdp_nowcast] ERROR:\n" + traceback.format_exc(), flush=True)
        if gdp is not None:
            gdp.setdefault("warnings", []).append(NOWCAST_UNAVAILABLE)
        else:
            errors["gdp_nowcast"] = NOWCAST_UNAVAILABLE
        return

    target = gdp if gdp is not None else results.setdefault("gdp_nowcast", {})
    target["nowcast"], target["nowcast_view"] = nowcast, view
    target.setdefault("warnings", []).extend(notes)
    if not persist:
        return
    # Own containment: a write failure must not drop today's card.
    try:
        publish(output)
        att.save_state(state)
    except Exception:
        print("[gdp_nowcast] WARN: could not save signal/history/state:\n"
              + traceback.format_exc(), flush=True)


def main(fetch: bool = True, run_date: str | None = None) -> dict:
    today = pd.Timestamp(run_date) if run_date else pd.Timestamp(date.today())
    today_str = today.strftime("%Y-%m-%d")
    print(f"{'=' * 66}\nMACRO NOWCAST DAILY RUN  --  {today_str}\n{'=' * 66}", flush=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    errors: dict = {}

    # --- Inflation ---
    print("\n[inflation] running daily nowcast...", flush=True)
    try:
        from inflation.interface import daily_nowcast as inflation_daily
        results["inflation"] = inflation_daily(fetch=fetch, run_date=run_date)
    except SystemExit as e:  # the pipelines sys.exit() on missing inputs
        errors["inflation"] = f"SystemExit: {e}"
        print(f"[inflation] ERROR (SystemExit {e})", flush=True)
    except Exception:
        errors["inflation"] = traceback.format_exc()
        print(f"[inflation] ERROR:\n{errors['inflation']}", flush=True)

    # --- Labor ---
    print("\n[labor] running daily nowcast...", flush=True)
    try:
        from labor.interface import daily_nowcast as labor_daily
        results["labor"] = labor_daily(fetch=fetch, run_date=run_date)
    except SystemExit as e:
        errors["labor"] = f"SystemExit: {e}"
        print(f"[labor] ERROR (SystemExit {e})", flush=True)
    except Exception:
        errors["labor"] = traceback.format_exc()
        print(f"[labor] ERROR:\n{errors['labor']}", flush=True)

    # --- GDP ---
    _run_gdp(fetch, run_date, today, results, errors)
    _run_gdp_nowcast(fetch, run_date, today, results, errors)

    # Official release calendar before the Fed monitor, so it uses this run's FOMC dates.
    print("\n[calendar] refreshing official release calendar...", flush=True)
    calendar_store, calendar_warnings = _refresh_release_calendar(fetch)

    # Reuse macro caches; refresh only the independent futures benchmark here.
    print("\n[fed] building next-decision monitor...", flush=True)
    try:
        from fed.monitor import build_monitor
        from shared.paths import DATA_PROC
        market_warning = None
        if fetch:
            from fed.market import refresh
            market_warning = refresh(DATA_PROC, today.date())
        results["fed"] = build_monitor(results, DATA_PROC, REPORTS_DIR, run_date=today_str)
        if market_warning:
            results["fed"]["warnings"].append(market_warning)
    except Exception:
        errors["fed"] = traceback.format_exc()
        print(f"[fed] ERROR:\n{errors['fed']}", flush=True)

    _attach_calendar_warnings(results, calendar_warnings)
    weekly_view = _build_weekly(fetch, today, results, calendar_store)
    _build_desk(fetch, today, results)

    # Persist operational evidence and surface actionable notices without refitting.
    operations = None
    try:
        from runner.operational_monitor import monitor_run
        operations = monitor_run(results, errors, today_str)
    except Exception:
        for result in results.values():
            result.setdefault("warnings", []).append("Operational monitoring failed; inspect the daily run log")
        print("[monitor] ERROR:\n" + traceback.format_exc(), flush=True)

    # Global-dashboard brief (downloaded by CI from the global-brief release).
    # Optional: a missing/stale brief renders as a one-line note.
    global_view = None
    try:
        from runner.global_brief import load_brief
        global_view = load_brief()
        print(f"\n[global] brief status: {global_view['status']}", flush=True)
    except Exception:
        print("[global] ERROR:\n" + traceback.format_exc(), flush=True)

    # --- Combined report ---
    from runner.report import build_text_report, build_html_report
    text = build_text_report(results, errors, today_str, global_brief=global_view)
    html = build_html_report(results, errors, today_str, global_brief=global_view,
                             weekly_releases=weekly_view)

    txt_path = REPORTS_DIR / f"{today_str}_macro_nowcast.txt"
    html_path = REPORTS_DIR / f"{today_str}_macro_nowcast.html"
    txt_path.write_text(text)
    html_path.write_text(html)
    # Separate CID HTML for mail; archive HTML keeps a relative PNG reference.
    from runner.email_render import render_dashboard
    (REPORTS_DIR / f"{today_str}_macro_nowcast_email.html").write_text(
        render_dashboard(results, errors, today_str, email=True, global_brief=global_view,
                         weekly_releases=weekly_view))

    n_signals = sum(len(r.get("signals", [])) for r in results.values())
    print(f"\nEmitted {n_signals} signals to {SIGNALS_DIR}")
    print(f"Saved: {txt_path}")
    print(f"Saved: {html_path}")
    if errors:
        print(f"\nDEGRADED RUN — failed systems: {', '.join(errors)}", flush=True)

    return {"results": results, "errors": errors, "operations": operations,
            "text_path": txt_path, "html_path": html_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified daily macro nowcast")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached data")
    parser.add_argument("--date", type=str, default=None, help="Run date (YYYY-MM-DD)")
    args = parser.parse_args()
    out = main(fetch=not args.no_fetch, run_date=args.date)
    # exit nonzero only if EVERY system failed (a degraded report still mails)
    sys.exit(1 if all(name in out["errors"] for name in ("inflation", "labor", "gdp")) else 0)
