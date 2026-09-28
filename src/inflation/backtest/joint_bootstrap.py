"""Research only: joint item residual bootstrap with horizon propagation (item 40).

Not used in production: on item 28's release-causal panels it made headline
bands narrower and coverage worse (docs/INFLATION_JOINT_BOOTSTRAP.md).

Residuals are sampled as whole calendar months across items, so items that
co-move stay correlated. When a forecast bridges unpublished months, each step's
shock is propagated through the item's own AR coefficients, the same linear
recursion that produces the point path. Exogenous predictors in bridged months
are treated as known.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

MIN_RESIDUALS = 10   # below this an item stays constant, as before
MIN_COMMON = 36      # joint months required before short items are sampled alone


def ar_coefficients(model) -> dict[int, float]:
    """{calendar lag: coefficient} for the item's own lagged target."""
    fit = getattr(model, 'model', None)
    if fit is None:
        return {}
    if getattr(model, '_using_fallback', False):
        specs = {f'{model.key}_ar1': 1}
    else:
        specs = {f"{model.key}_{p['name'][1:]}": int(p.get('lag', 0))
                 for p in model.config.predictors if str(p.get('name', '')).startswith('_ar')}
    if hasattr(fit, 'coefs'):          # shared.ridge_fit.RidgeFitResult
        params = fit.coefs
    elif hasattr(fit, 'params'):       # statsmodels
        params = fit.params
    elif hasattr(fit, 'coef_'):        # sklearn univariate
        params = pd.Series(np.ravel(fit.coef_), index=getattr(model, 'feature_cols', [])[:len(np.ravel(fit.coef_))])
    else:
        return {}
    return {lag: float(params[col]) for col, lag in specs.items() if col in params.index and lag >= 1}


def _residual_frame(models) -> pd.DataFrame:
    columns = {}
    for key, model in models.items():
        resid = getattr(model, 'residuals', None)
        if resid is not None and len(resid.dropna()) >= MIN_RESIDUALS:
            series = resid.dropna().copy()
            series.index = pd.DatetimeIndex(series.index).to_period('M').to_timestamp()
            columns[key] = series[~series.index.duplicated(keep='last')]
    return pd.DataFrame(columns)


def joint_draws(models, points, steps, n_boot, rng, joint=True, propagate=True, min_common=MIN_COMMON):
    """Return ({item: draws}, diagnostics).

    `points` are item point forecasts; `steps` are months from each item's last
    observed value to the target (0: observed, no error).
    """
    frame = _residual_frame(models)
    eligible = list(frame.columns)
    joint_items = sorted(eligible) if joint else []
    while joint_items and len(frame[joint_items].dropna()) < min_common:
        shortest = min(joint_items, key=lambda k: (frame[k].notna().sum(), k))
        joint_items.remove(shortest)
    common = frame[joint_items].dropna() if joint_items else frame.iloc[:0]
    horizon = max([int(s) for s in steps.values() if np.isfinite(s)] + [1])
    shared_rows = rng.integers(0, len(common), size=(n_boot, horizon)) if len(common) else None

    draws, independent = {}, []
    for key in models:
        point = points.get(key, np.nan)
        n_steps = int(steps.get(key, 1))
        if not np.isfinite(point):
            draws[key] = np.full(n_boot, np.nan)
            continue
        if key not in eligible or n_steps <= 0:
            draws[key] = np.full(n_boot, float(point))
            continue
        if key in joint_items:
            shocks = common[key].to_numpy()[shared_rows[:, :n_steps]]
        else:
            values = frame[key].dropna().to_numpy()
            shocks = values[rng.integers(0, len(values), size=(n_boot, n_steps))]
            independent.append(key)
        if propagate:
            phi = ar_coefficients(models[key])
            errors = np.zeros_like(shocks)
            for k in range(n_steps):
                errors[:, k] = shocks[:, k] + sum(c * errors[:, k - lag] for lag, c in phi.items() if k - lag >= 0)
            error = errors[:, -1]
        else:
            error = shocks[:, -1]
        draws[key] = float(point) + error
    info = {'joint_items': joint_items, 'independent_items': sorted(independent),
            'constant_items': sorted(k for k in models if k not in eligible),
            'common_months': int(len(common))}
    return draws, info
