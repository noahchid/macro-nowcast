#!/usr/bin/env python3
"""
refit.py — Unified model refit, cadence-tagged
===============================================
Refits every system whose REFIT_CADENCE is due. Each system's interface
exposes `refit()` plus a REFIT_CADENCE tag ("monthly" today; "quarterly"
when GDP joins — its refit additionally gates on a fresh BEA vintage).

With --refresh (default), monthly FRED data is fetched ONCE via the
shared batch fetcher (shared/fred.py) and routed per system as
data/processed/{system}_monthly.csv. With --no-refresh, each system
refits from its cached per-system CSV (this is what the daily CI run
does before the nowcast, mirroring the standalone inflation workflow).

Usage:
    python src/runner/refit.py                 # fetch FRED + refit all
    python src/runner/refit.py --no-refresh    # refit from cached CSVs
    python src/runner/refit.py --systems labor
"""
import sys
import argparse
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _interfaces():
    import labor.interface
    import inflation.interface
    import gdp.interface
    return {"labor": labor.interface, "inflation": inflation.interface,
            "gdp": gdp.interface}


def main(refresh: bool = True, systems: list[str] | None = None) -> dict:
    interfaces = _interfaces()
    systems = systems or list(interfaces)

    frames = {}
    if refresh:
        from shared.fred import fetch_for_systems
        frames = fetch_for_systems(systems)

    errors: dict = {}
    for name in systems:
        iface = interfaces[name]
        print(f"\n{'=' * 66}\n[{name}] refit (cadence: {iface.REFIT_CADENCE})\n{'=' * 66}",
              flush=True)
        try:
            iface.refit(refresh=refresh, macro_df=frames.get(name))
        except Exception:
            errors[name] = traceback.format_exc()
            print(f"[{name}] REFIT ERROR:\n{errors[name]}", flush=True)

    if errors:
        print(f"\nREFIT FAILURES: {', '.join(errors)}", flush=True)
    return {"errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified macro model refit")
    parser.add_argument("--no-refresh", action="store_true",
                        help="Use cached per-system monthly CSVs")
    parser.add_argument("--systems", type=str, default=None,
                        help="Comma-separated subset (default: all)")
    args = parser.parse_args()
    out = main(refresh=not args.no_refresh,
               systems=args.systems.split(",") if args.systems else None)
    sys.exit(1 if out["errors"] else 0)
