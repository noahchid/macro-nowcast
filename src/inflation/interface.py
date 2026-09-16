"""Inflation system interface — entry points for the unified runner.

Contract (shared by all systems, GDP-ready per the 2026-05-29 GDP
integration spec): a module-level REFIT_CADENCE tag and `refit()` /
`daily_nowcast()` functions. The heavy lifting lives in the ported
pipelines (inflation.monthly_update / inflation.daily_update), which
preserve the standalone repo's computation order exactly.
"""
from __future__ import annotations

import pandas as pd

REFIT_CADENCE = "monthly"
SYSTEM = "inflation"


def refit(refresh: bool = True, macro_df: pd.DataFrame | None = None) -> None:
    """Refit all 17 CPI item models + aggregator + OOS calibrators and
    persist the bundle to data/processed/inflation_models.pkl.

    refresh=True fetches monthly FRED data via the system fetcher unless a
    pre-fetched `macro_df` (from the shared FRED batch) is supplied.
    Active external joins (Manheim) and the daily-to-monthly bridge always
    run inside the pipeline.
    """
    from inflation.monthly_update import main
    main(refresh=refresh, macro_df=macro_df)


def daily_nowcast(fetch: bool = True, run_date: str | None = None) -> dict:
    """Run the daily inflation nowcast. Returns a result dict with keys:
    signals (list[MacroSignal], saved to signals/), text, html, warnings,
    headline (summary numbers incl. calibrated CIs + threshold probs),
    result, news, recap.
    """
    from inflation.daily_update import main
    return main(fetch=fetch, run_date=run_date)
