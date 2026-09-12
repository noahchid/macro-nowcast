"""Production fits use available target observations, not evaluation cutoffs."""
from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

POLICY = 'expanding_available_v1'


def fit_available(model, frame: pd.DataFrame, as_of=None) -> bool:
    """Fit through the latest finite, completed target period in the supplied data.

    Monthly labor targets are released after their reference month. Ignore a
    current-month target row even if a caller forward-filled it. A weekly row
    cannot be in the future. Historical callers must supply an as-of snapshot;
    this helper cannot reconstruct release vintages from a revised cache.
    Legacy config.train_end remains an evaluation setting only.
    """
    now = pd.Timestamp(as_of if as_of is not None else datetime.now(ZoneInfo('America/New_York')))
    if now.tzinfo is not None:
        now = now.tz_convert('America/New_York').tz_localize(None)
    cutoff = now.normalize()
    if model.config.frequency == 'monthly':
        cutoff = cutoff.replace(day=1)-pd.Timedelta(days=1)
    if frame.empty or model.config.key not in frame:
        return False
    data = frame.sort_index().loc[:cutoff]
    target = pd.to_numeric(data[model.config.key], errors='coerce')
    available = target[np.isfinite(target)]
    if available.empty:
        return False
    end = available.index.max()
    data = data.loc[:end]
    if not model.fit(data, train_end=end.date().isoformat()):
        return False
    parts = {name: getattr(model, name) for name in ('ols_model', 'ridge_model') if hasattr(model, name)}
    if not parts:
        parts = {'model': model}
    fitted = {}
    for name, part in parts.items():
        residuals = getattr(part, 'residuals', pd.Series(dtype=float)).dropna()
        fitted[name] = {'n': len(residuals),
                        'start': residuals.index.min().date().isoformat() if len(residuals) else None,
                        'end': residuals.index.max().date().isoformat() if len(residuals) else None}
    model.training_metadata = {'policy': POLICY, 'as_of': now.date().isoformat(),
                               'data_start': data.index.min().date().isoformat(),
                               'target_available_through': end.date().isoformat(),
                               'evaluation_cutoff': model.config.train_end,
                               'fitted_samples': fitted}
    print(f"  {model.config.key}: {POLICY}, target through {end.date()}, fitted samples {fitted}")
    return True
