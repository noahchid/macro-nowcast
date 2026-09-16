"""Capture prospective baseline comparisons without changing the live forecast."""
import hashlib
import pandas as pd
from labor.backtest.payroll_baselines import baselines_from_levels
from shared.signal import _json_safe


def _capture(monthly, target_period, forecast, as_of):
    period = pd.Period(target_period, freq='M').start_time
    levels = monthly['payems_level'] if 'payems_level' in monthly else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    levels = levels.loc[levels.index < period].copy()
    baselines, audit = baselines_from_levels(levels, period)
    return _json_safe({'schema': 'payroll_baseline_shadow/1', 'as_of': str(pd.Timestamp(as_of).date()),
                      'target_period': str(period.date()), 'reported_forecast': forecast,
                      'baselines': baselines,
                      'fixed_blends': {'mean3_25': .75*forecast+.25*baselines['mean3'],
                                       'mean3_50': .5*forecast+.5*baselines['mean3']},
                      'source': 'payems_level from actually retrieved current monthly cache',
                      'source_sha256': hashlib.sha256(levels.to_json(date_format='iso').encode()).hexdigest(),
                      'availability': 'retrieved cache capture; observed/restated eligibility belongs to enclosing archive receipt',
                      'missing_policy': 'retain trailing missing rows conservatively; union-index padding cannot be distinguished from source missing observations',
                      'audit': audit, 'promotion': 'shadow_only; no reported point, interval or probability change'})


def capture_payroll_shadow(monthly, target_period, forecast, as_of):
    """Optional diagnostics must never prevent primary signal emission."""
    try:
        return _capture(monthly, target_period, forecast, as_of)
    except Exception as exc:
        return {'schema': 'payroll_baseline_shadow/1', 'status': 'unavailable',
                'error_type': type(exc).__name__,
                'promotion': 'shadow_only; primary forecasts unchanged'}
