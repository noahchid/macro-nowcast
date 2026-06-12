"""Labor system interface — entry points for the unified runner.

Contract (shared by all systems, GDP-ready per the 2026-05-29 GDP
integration spec): a module-level REFIT_CADENCE tag and `refit()` /
`daily_nowcast()` functions. The heavy lifting lives in the ported
pipelines (labor.monthly_update / labor.daily_update), which preserve
the standalone repo's computation order exactly.
"""
from __future__ import annotations

import pandas as pd

REFIT_CADENCE = "monthly"
SYSTEM = "labor"


def refit(refresh: bool = True, macro_df: pd.DataFrame | None = None) -> None:
    """Refit all labor models (claims, unemployment bridge, NFP ensemble)
    and persist the bundle to data/processed/labor_models.pkl.

    refresh=True fetches monthly FRED data via the system fetcher unless a
    pre-fetched `macro_df` (from the shared FRED batch) is supplied.
    """
    from labor.monthly_update import main
    main(refresh=refresh, macro_df=macro_df)


def daily_nowcast(fetch: bool = True, run_date: str | None = None,
                  with_models: bool = True) -> dict:
    """Run the daily labor nowcast. Returns a result dict with keys:
    signals (list[MacroSignal], saved to signals/), text, html, warnings,
    headline (summary numbers), regime, model_result.
    """
    from labor.daily_update import main
    return main(fetch=fetch, run_date=run_date, with_models=with_models)
