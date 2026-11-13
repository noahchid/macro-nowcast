"""Production unemployment point adjustment: causal shrinkage toward no change.

Selected by the pre-registered release-causal gate (candidate C,
docs/LABOR_UNEMPLOYMENT_BIAS.md). The levels bridge mean-reverts toward the
long-sample unemployment average and has run ~+0.2-0.3 pp high since 2023, so
the emitted point is

    adjusted = L + w * (bridge - L)

where L is the latest released unemployment rate and w is the least-squares
slope through the origin of (first print - L) on (bridge - L) over the
bridge's last 36 released, ex-COVID final receipts, clipped to [0, 1]. Bands
and threshold probabilities come from the pooled OOS calibrator built on the
ADJUSTED forecast's own released errors (config/unemployment_adjusted_errors.csv,
hash-bound to this state), never on the biased bridge's errors.

The weight and receipts are versioned in ``config/unemployment_adjustment.yaml``
and refreshed monthly by refit.yml with
``python -m labor.backtest.unemployment_bias --refresh-production``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from shared.paths import ROOT

METHOD = 'unemployment_shrink_to_last_released_v1'
STATE_PATH = ROOT / 'src/labor/config/unemployment_adjustment.yaml'
WINDOW = 36
MIN_RECEIPTS = 12
STALE_DAYS = 120


def shrinkage_weight(bridge, last, actual, window: int = WINDOW, min_n: int = MIN_RECEIPTS) -> float:
    """Slope through the origin of (actual - L) on (bridge - L), clipped to [0, 1].

    Inputs are chronologically ordered released receipts; only the last
    ``window`` are used. Fewer than ``min_n`` leaves the bridge unchanged (w=1).
    """
    x = (np.asarray(bridge, dtype=float) - np.asarray(last, dtype=float))[-window:]
    y = (np.asarray(actual, dtype=float) - np.asarray(last, dtype=float))[-window:]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < min_n:
        return 1.0
    denom = float(x @ x)
    return float(np.clip((x @ y) / denom, 0.0, 1.0)) if denom > 0 else 0.0


def latest_released(monthly_df: pd.DataFrame, today, column: str = 'unemployment'):
    """Latest finite unemployment print in the supplied (release-available) frame."""
    if column not in monthly_df:
        return np.nan, None
    known = pd.to_numeric(monthly_df[column], errors='coerce')
    known = known[known.index <= pd.Timestamp(today)].dropna()
    if known.empty:
        return np.nan, None
    return float(known.iloc[-1]), str(pd.Timestamp(known.index[-1]).to_period('M'))


@dataclass(frozen=True)
class ShrinkageAdjuster:
    weight: float
    n_receipts: int
    receipts_through: str          # last receipt's target month
    receipts_last_release: str     # release date of the newest receipt
    state_sha256: str
    error_store_sha256: str | None = None
    method: str = METHOD

    def apply(self, forecast: float, last: float) -> float:
        if not (np.isfinite(forecast) and np.isfinite(last)):
            return np.nan
        return float(last + self.weight * (forecast - last))

    def apply_samples(self, samples, last):
        samples = np.asarray(samples, dtype=float)
        if not np.isfinite(last):
            return np.full_like(samples, np.nan)
        return last + self.weight * (samples - last)

    def stale(self, today, days: int = STALE_DAYS) -> bool:
        return (pd.Timestamp(today).normalize() - pd.Timestamp(self.receipts_last_release)).days > days

    def describe(self) -> dict:
        return {'method': self.method, 'weight': self.weight, 'n_receipts': self.n_receipts,
                'receipts_through': self.receipts_through, 'receipts_last_release': self.receipts_last_release,
                'state_sha256': self.state_sha256, 'error_store_sha256': self.error_store_sha256}


def load_adjuster(path: Path = STATE_PATH) -> ShrinkageAdjuster | None:
    """Load and re-derive the weight from the stored receipts (fails closed)."""
    path = Path(path)
    if not path.exists():
        return None
    raw = path.read_bytes()
    state = yaml.safe_load(raw)
    if not isinstance(state, dict) or state.get('method') != METHOD:
        raise ValueError(f'Unexpected unemployment adjustment state in {path.name}')
    receipts = pd.DataFrame(state['receipts'])
    weight = shrinkage_weight(receipts.bridge_forecast, receipts.latest_released, receipts.first_print,
                              window=state.get('window', WINDOW), min_n=state.get('min_receipts', MIN_RECEIPTS))
    if not np.isclose(weight, state['weight'], atol=1e-9):
        raise ValueError('Unemployment adjustment weight does not match its stored receipts')
    return ShrinkageAdjuster(weight=weight, n_receipts=len(receipts),
                             receipts_through=str(receipts.target_period.iloc[-1]),
                             receipts_last_release=str(receipts.release_date.max()),
                             state_sha256=hashlib.sha256(raw).hexdigest(),
                             error_store_sha256=state.get('built_from', {}).get('error_store_sha256'))
