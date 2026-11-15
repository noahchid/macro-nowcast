"""Linear row models for the nowcast: one per GDP component.

A row is ``value = const + sum(coef * feature) + ar_coef * lagged_target``, exactly. The
features are the row's enabled inputs, all at lag 0 (ruling R9); the AR term is the row's
own target (``<row>_growth``) lagged ``ar_lag`` quarters. There is no separate adjuster:
market inputs are ordinary regressors.

Fitting (``fit_row``). Training quarters are those at or before ``train_end``, minus the
COVID quarters, with an observed target. A feature with fewer than 16 non-missing training
quarters is dropped and recorded in ``RowFit.dropped_features`` (ruling R8). If fewer than
16 complete quarters remain, the row falls back to ``ar_only`` (constant + AR, OLS on the
same training quarters). ``ridge_alpha == 0`` is OLS; otherwise ridge on standardized
features (penalty ``alpha`` on standardized slopes, intercept free), mapped back to raw
units. ``max_abs_coef`` clips each slope, then the constant is re-centred on the training
means.

Prediction (``predict_row``). A missing feature at the quarter takes the previous quarter's
panel value once (the bridge's ``max_carry_quarters=1``); still missing -> NaN. The AR value
gets the same carry. The returned dict maps each used feature (and the AR column) to its
value, plus ``"_carried"``: the names that were carried.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gdp.nowcast_hf.config import RowSpec
from gdp.nowcast_hf.features import TARGET_COLUMNS

MIN_QUARTERS = 16
# Same quarters as exclude_quarters in gdp_components.yaml (2020-Q1..Q3).
COVID_QUARTERS = ("2020-01-01", "2020-04-01", "2020-07-01")
CARRIED_KEY = "_carried"


@dataclass
class RowFit:
    key: str
    coefs: dict[str, float]  # "const", each used feature, and the AR term ("_ar<lag>")
    feature_cols: list[str]  # features actually used (excludes const and AR)
    resid: pd.Series
    n_obs: int
    kind: str  # 'main' | 'ar_only'
    dropped_features: list[str] = field(default_factory=list)
    target: str = ""
    ar_lag: int = 1

    @property
    def ar_name(self) -> str:
        return f"_ar{self.ar_lag}"


def _quarter_start(q) -> pd.Timestamp:
    return pd.Period(q, "Q").start_time if not isinstance(q, pd.Timestamp) else q.to_period("Q").start_time


def _solve(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """(const, slopes) by OLS (alpha == 0) or ridge on standardized columns."""
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    if alpha == 0:
        beta = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    else:
        sd = Xc.std(axis=0)
        sd[sd == 0] = 1.0
        Z = Xc / sd
        gamma = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ yc)
        beta = gamma / sd
    return float(ym - xm @ beta), beta


def _fit_with(frame: pd.DataFrame, cols: list[str], alpha: float, cap: float | None):
    X = frame[cols].to_numpy(float)
    y = frame["_y"].to_numpy(float)
    _, beta = _solve(X, y, alpha)
    if cap is not None:
        beta = np.clip(beta, -cap, cap)
    const = float(y.mean() - X.mean(axis=0) @ beta)
    resid = pd.Series(y - const - X @ beta, index=frame.index)
    return const, beta, resid


def fit_row(panel: pd.DataFrame, spec: RowSpec, train_end: pd.Timestamp, exclude_quarters=COVID_QUARTERS) -> RowFit:
    target = TARGET_COLUMNS[spec.key]
    ar_name = f"_ar{spec.ar_lag}"
    data = pd.DataFrame(index=panel.index)
    data["_y"] = panel[target]
    data[ar_name] = panel[target].shift(spec.ar_lag)
    names = [i.name for i in spec.inputs if i.enabled and i.name in panel.columns]
    for n in names:
        data[n] = panel[n]

    excluded = {_quarter_start(q) for q in exclude_quarters}
    keep = (data.index <= pd.Timestamp(train_end)) & ~data.index.isin(excluded)
    train = data[keep & data["_y"].notna() & data[ar_name].notna()]

    dropped = [n for n in names if train[n].notna().sum() < MIN_QUARTERS]
    used = [n for n in names if n not in dropped]
    full = train.dropna(subset=used)

    if len(full) >= MIN_QUARTERS:
        kind, cols, frame, alpha = "main", used + [ar_name], full, spec.ridge_alpha
    else:
        kind, cols, frame, alpha = "ar_only", [ar_name], train, 0.0
        used = []
    if len(frame) == 0:
        return RowFit(spec.key, {}, [], pd.Series(dtype=float), 0, "ar_only", dropped, target, spec.ar_lag)
    const, beta, resid = _fit_with(frame, cols, alpha, spec.max_abs_coef)
    coefs = {"const": const, **dict(zip(cols, map(float, beta)))}
    return RowFit(spec.key, coefs, used, resid, len(frame), kind, dropped, target, spec.ar_lag)


def predict_row(fit: RowFit, panel: pd.DataFrame, quarter) -> tuple[float, dict]:
    """Row value for ``quarter`` and the features used (see the module docstring)."""
    q = _quarter_start(quarter)
    prev = q - pd.offsets.QuarterBegin(startingMonth=1)
    if not fit.coefs:
        return float("nan"), {CARRIED_KEY: []}
    target = panel[fit.target] if fit.target in panel else pd.Series(dtype=float)
    series = {n: panel[n] if n in panel else pd.Series(dtype=float) for n in fit.feature_cols}
    series[fit.ar_name] = target.shift(fit.ar_lag)

    used: dict = {}
    carried: list[str] = []
    ok = True
    for name, s in series.items():
        v = s.get(q, np.nan)
        if pd.isna(v):
            v = s.get(prev, np.nan)
            if pd.notna(v):
                carried.append(name)
        if pd.isna(v):
            ok = False
        else:
            used[name] = float(v)
    used[CARRIED_KEY] = carried
    if not ok:
        return float("nan"), used
    value = fit.coefs["const"]
    for name in [*fit.feature_cols, fit.ar_name]:
        value += fit.coefs[name] * used[name]
    return float(value), used
