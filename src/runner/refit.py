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

Usage:
    python src/runner/refit.py                 # refresh FRED + refit when due
    python src/runner/refit.py --no-refresh    # refit from cached CSVs
    python src/runner/refit.py --systems labor
"""
import sys
import argparse
import inspect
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

    required_failures = sorted(n for n in errors if n not in OPTIONAL_SYSTEMS)
    optional_failures = sorted(n for n in errors if n in OPTIONAL_SYSTEMS)
    if optional_failures:
        print(f"\n::warning::optional system refit failed (non-fatal): "
              f"{', '.join(optional_failures)}", flush=True)
    if required_failures:
        print(f"\nREFIT FAILURES (fatal): {', '.join(required_failures)}", flush=True)
    return {"errors": errors, "required_failures": required_failures, "decisions": decisions}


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
