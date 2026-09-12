"""Adapt legacy labor diagnostics without inventing historical forecast timestamps."""
from __future__ import annotations
import pandas as pd


def adapt_forecasts(frame: pd.DataFrame, target: str | None = None,
                    model: str = 'walkforward', source: str = 'legacy labor diagnostic') -> pd.DataFrame:
    """Legacy ``date`` is target reference period, never the run date.

    These forecasts used revised cached inputs. Matching first releases changes
    the outcome basis only; it does not turn them into vintage-input backtests.
    """
    result = frame.copy()
    if target is not None:
        result['target'] = target
    if 'target' not in result:
        raise ValueError('A target column or explicit target is required')
    result['target_period'] = pd.to_datetime(result['date']).dt.strftime('%Y-%m-%d')
    result['system'] = 'labor'
    result['forecast_date'] = pd.NaT
    result['as_of'] = pd.NaT
    result['provenance'] = 'revised_cache_unknown_as_of'
    for col in ('ci_lower', 'ci_upper'):
        if col not in result:
            result[col] = float('nan')
    result['horizon_bucket'] = 'unknown_as_of'
    result['input_vintage'] = 'revised_cache'
    result['forecast_provenance'] = source
    if 'model' not in result:
        result['model'] = result['policy'] if 'policy' in result else model
    # Keep historical cached actuals visibly separate from new release outcomes.
    result = result.rename(columns={'actual': 'actual_cached'})
    return result
