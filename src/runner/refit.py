#!/usr/bin/env python3
"""
refit.py — Unified source refresh and receipt-gated model refit
===============================================
Refits every system whose REFIT_CADENCE is due. Each system's interface
exposes `refit()` plus a REFIT_CADENCE tag ("monthly" today; "quarterly"
when GDP joins — its refit additionally gates on a fresh BEA vintage).

With --refresh (default), monthly FRED data is fetched ONCE via the
shared batch fetcher (shared/fred.py) and routed per system as
data/processed/{system}_monthly.csv. With --no-refresh, each system
refits from its cached per-system CSV (for offline/manual runs). Daily CI refreshes the source data before fitting.

After the GDP refit a separate, contained ``gdp_nowcast`` step keeps the weekly-data
nowcast's bundle current (``_refit_gdp_nowcast``); it never fails the refit.

Usage:
    python src/runner/refit.py                 # refresh FRED + refit when due
    python src/runner/refit.py --no-refresh    # refit from cached CSVs
    python src/runner/refit.py --systems labor
"""
import sys
import argparse
import inspect
import shutil
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# Systems whose refit failure must NOT fail the run (exit non-zero).
#
# GDP was previously quarantined here because its FRED-fallback decomposition
# violated the component identity in CI (ex-COVID MAE 2.83pp > 1.00pp — BEA is
# unreachable from GitHub runners so the fallback path is what actually runs).
# Root cause: net_exports/inventories used the "...RE1Q156NBEA" *Shares of GDP*
# series instead of the "...RY2Q224SBEA" *contributions to % change* series.
# Fixed 2026-08-06 in gdp/quarterly_update.py (fallback identity now 0.21pp),
# so GDP is de-quarantined and required again like labor + inflation.
OPTIONAL_SYSTEMS = frozenset()


def _interfaces():
    import labor.interface
    import inflation.interface
    import gdp.interface
    return {"labor": labor.interface, "inflation": inflation.interface,
            "gdp": gdp.interface}


def _cold_start_backfill(store, today, which=shutil.which) -> None:
    """One-off history loads for a source whose store file is absent (normally the
    committed series CSVs make this a no-op). Each source is contained."""
    series = store.root / "series"
    if not (series / "dts.csv").exists():
        try:
            from gdp.nowcast_hf.sources.dts import backfill_dts
            print(f"[gdp_nowcast] cold start: DTS backfill wrote {backfill_dts(store, end=today)} rows",
                  flush=True)
        except Exception:
            print("[gdp_nowcast] WARN: DTS backfill failed:\n" + traceback.format_exc(), flush=True)
    if not (series / "census_advance.csv").exists():
        try:
            from gdp.nowcast_hf.sources.census_advance import SOURCE, build_advance_history
            pdfs = which("pdftotext") is not None
            if not pdfs:
                print("[gdp_nowcast] note: pdftotext not found; Census advance history from "
                      "ALFRED only (vintages from 2017-11), without the 2016-17 report PDFs",
                      flush=True)
            hist = build_advance_history(None, None, pdfs=pdfs)
            hist["first_seen"] = hist["available_from"]  # history is not lagged to the fetch date
            print(f"[gdp_nowcast] cold start: Census advance backfill wrote "
                  f"{store.upsert(SOURCE, hist)} rows", flush=True)
        except Exception:
            print("[gdp_nowcast] WARN: Census advance backfill failed:\n" + traceback.format_exc(),
                  flush=True)


def _refit_gdp_nowcast(refresh: bool, force: bool = False, today=None) -> str | None:
    """The nowcast bundle step: cold-start backfills and the target-cache refresh (only with
    ``refresh``), then ``ensure_bundle``. Never raises; returns the error text or None."""
    from datetime import date
    today = today or date.today()
    print(f"\n{'=' * 66}\n[gdp_nowcast] bundle refresh\n{'=' * 66}", flush=True)
    try:
        from gdp.nowcast_hf import fit
        if refresh:
            from gdp.nowcast_hf.config import DATA_DIR
            from gdp.nowcast_hf.store import SeriesStore
            _cold_start_backfill(SeriesStore(DATA_DIR), today)
            try:
                failed = {k: v for k, v in fit.refresh_target_cache().items() if v}
                if failed:
                    print(f"[gdp_nowcast] WARN: target cache kept old copies of {failed}", flush=True)
            except Exception:
                print("[gdp_nowcast] WARN: target cache refresh failed; keeping the old cache:\n"
                      + traceback.format_exc(), flush=True)
        bundle = fit.ensure_bundle(today, force=force)
        print(f"[gdp_nowcast] bundle train_end {str(bundle.train_end)[:10]}, "
              f"fitted_at {bundle.fitted_at}", flush=True)
        return None
    except SystemExit as e:  # a loader may sys.exit() on missing inputs, as the GDP refit's do
        err = f"SystemExit: {e}"
        print(f"[gdp_nowcast] WARN: bundle step failed (non-fatal): {err}", flush=True)
        return err
    except Exception:
        err = traceback.format_exc()
        print(f"[gdp_nowcast] WARN: bundle step failed (non-fatal):\n{err}", flush=True)
        return err


def main(refresh: bool = True, systems: list[str] | None = None,
         force: bool = False, as_of=None) -> dict:
    interfaces = _interfaces()
    systems = systems or list(interfaces)

    frames = {}
    if refresh:
        from shared.fred import fetch_for_systems
        frames = fetch_for_systems(systems)

    from runner.refit_policy import assess_refit, record_refit, prepare_monthly_cache
    errors: dict = {}
    decisions: dict = {}
    for name in systems:
        iface = interfaces[name]
        print(f"\n{'=' * 66}\n[{name}] refit (cadence: {iface.REFIT_CADENCE})\n{'=' * 66}",
              flush=True)
        try:
            # Refresh above always runs. GDP must still fetch/check its own BEA
            # vintage, while monthly systems use auditable successful-fit receipts.
            decision = None
            if name in ("labor", "inflation"):
                decision = assess_refit(name, iface.REFIT_CADENCE, frames.get(name),
                                        as_of=as_of, force=force)
                decisions[name] = decision
                print(f"[{name}] {'refit due' if decision['due'] else 'skip fitting'}: "
                      + ", ".join(decision['reasons']), flush=True)
                if not decision['due']:
                    prepare_monthly_cache(name, frames.get(name))
                    continue
            else:
                decisions[name] = {"due": True, "reasons": ["delegated_vintage_gate"]}
            # Pass force only to interfaces that explicitly advertise it.
            # Catching TypeError here used to mask genuine TypeErrors raised
            # inside a refit and retry the whole operation.
            if "force" in inspect.signature(iface.refit).parameters:
                iface.refit(refresh=refresh, macro_df=frames.get(name), force=force)
            else:
                iface.refit(refresh=refresh, macro_df=frames.get(name))
            if decision is not None:
                record_refit(decision)
        except Exception:
            errors[name] = traceback.format_exc()
            print(f"[{name}] REFIT ERROR:\n{errors[name]}", flush=True)

    # The weekly-data nowcast rides on the GDP refit but never fails it.
    nowcast_error = _refit_gdp_nowcast(refresh, force=force) if "gdp" in systems else None

    required_failures = sorted(n for n in errors if n not in OPTIONAL_SYSTEMS)
    optional_failures = sorted(n for n in errors if n in OPTIONAL_SYSTEMS)
    if optional_failures:
        print(f"\n::warning::optional system refit failed (non-fatal): "
              f"{', '.join(optional_failures)}", flush=True)
    if required_failures:
        print(f"\nREFIT FAILURES (fatal): {', '.join(required_failures)}", flush=True)
    return {"errors": errors, "required_failures": required_failures, "decisions": decisions,
            "gdp_nowcast_error": nowcast_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified macro model refit")
    parser.add_argument("--no-refresh", action="store_true",
                        help="Use cached per-system monthly CSVs")
    parser.add_argument("--systems", type=str, default=None,
                        help="Comma-separated subset (default: all)")
    parser.add_argument("--force", action="store_true",
                        help="Bypass cadence/vintage gates (force full refit)")
    args = parser.parse_args()
    out = main(refresh=not args.no_refresh,
               systems=args.systems.split(",") if args.systems else None,
               force=args.force)
    sys.exit(1 if out["required_failures"] else 0)
