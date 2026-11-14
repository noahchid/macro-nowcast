"""GDP system interface — entry points for the unified runner.

Contract (shared by all systems, per the 2026-05-29 GDP integration spec):
a module-level REFIT_CADENCE tag and `refit()` / `daily_nowcast()`
functions. The heavy lifting lives in the ported pipelines
(gdp.quarterly_update / gdp.daily_update), which preserve the standalone
repo's computation order exactly.

GDP particulars:
  * REFIT_CADENCE = "quarterly" — the runner still calls refit() on its
    monthly cadence, but the pipeline short-circuits via the BEA vintage
    gate (max quarter + row count + last-row hash persisted in the model
    bundle as `last_gdp_vintage`) unless a new GDP vintage landed.
  * BEA stays GDP-local (gdp/data/bea_fetcher.py, invoked inside refit);
    monthly FRED series come from the shared batch (shared/fred.py).
  * The yesterday-nowcast history I/O is owned by the runner: it loads
    yesterday's row, passes it via `yesterday=`, and persists the returned
    `today_nowcast` dict (see runner/daily.py).
  * `seed` is threaded into the engine's residual bootstrap so the emitted
    signal is reproducible (criterion #2: identical given the same seed).
"""
from __future__ import annotations

import pandas as pd

REFIT_CADENCE = "quarterly"
SYSTEM = "gdp"


def refit(refresh: bool = True, macro_df: pd.DataFrame | None = None,
          force: bool = False) -> bool:
    """Refit the GDP models (bridge + factor + Kalman DFM + ensemble weights
    from the expanding-refit real-time trajectory + OOS error store) and
    persist the bundle to data/processed/gdp_models.pkl.

    refresh=True fetches quarterly GDP via BEA (FRED fallback) and monthly
    FRED data via the system fetcher unless a pre-fetched `macro_df` (from
    the shared FRED batch) is supplied. Returns True if a refit ran, False
    if the BEA vintage gate short-circuited (vintage unchanged).
    """
    from gdp.quarterly_update import main
    return main(refresh=refresh, macro_df=macro_df, force=force)


def daily_nowcast(fetch: bool = True, run_date: str | None = None,
                  yesterday: dict | None = None, seed: int = 42,
                  persist_history: bool = False,
                  yesterday_attribution: dict | None = None) -> dict:
    """Run the daily GDP nowcast. Returns a result dict with keys:
    signals (list[MacroSignal], saved to signals/gdp.json), text, html,
    warnings, headline (summary numbers incl. the OOS-calibrated 90% CI),
    result, news, today_nowcast (the state the runner persists to the
    nowcast history and passes back as `yesterday` next run).
    """
    from gdp.daily_update import main
    return main(fetch=fetch, run_date=run_date, yesterday=yesterday,
                seed=seed, persist_history=persist_history,
                yesterday_attribution=yesterday_attribution)
