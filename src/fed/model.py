"""Regularized three-outcome policy model and shared feature transformations."""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

VERSION = 'fed-direction-v3'
FEATURES = ['core_pce_yoy', 'core_cpi_yoy', 'unemployment_change', 'payrolls_3m',
            'claims_change', 'gdp_saar', 'real_policy', 'policy_momentum',
            'tips_5y', 'tips_change', 'yield2_gap', 'credit', 'days_to_meeting']
CLASSES = ['cut', 'hold', 'hike']


def latest(s):
    s = s.dropna()
    return float(s.iloc[-1]) if len(s) else np.nan


def before(s, days):
    if s.empty:
        return np.nan
    return latest(s.loc[:s.index[-1] - pd.Timedelta(days=days)])


def features(series, days_to_meeting):
    pce, cpi = series['pce'], series['cpi']
    ur, payroll = series['unemployment'], series['payrolls']
    rate, claims, tips = series['rate'], series['claims'], series['tips']
    yoy = lambda s: (latest(s) / latest(s.loc[:s.index[-1] - pd.DateOffset(years=1)]) - 1) * 100 if len(s) else np.nan
    pc = yoy(pce)
    return dict(zip(FEATURES, [pc, yoy(cpi), latest(ur) - before(ur, 85),
        latest(payroll.diff().rolling(3).mean()),
        (latest(claims.rolling(4).mean()) / before(claims.rolling(4).mean(), 91) - 1) * 100,
        latest(series['gdp']), latest(rate) - pc, latest(rate) - before(rate, 90),
        latest(tips), latest(tips) - before(tips, 30), latest(series['yield2']) - latest(rate),
        latest(series['credit']), days_to_meeting]))


def nowcast_features(base, series, results):
    """Same fitted model, substitute nowcasts into matching observed features.

    This is an uncalibrated scenario until paired live outcomes establish value.
    No nowcast can enter the observed-data feature dictionary.
    """
    out, used = dict(base), []
    for system, field, dest in [('inflation', 'core', 'core_cpi_yoy'),
                                 ('gdp', 'nowcast', 'gdp_saar')]:
        value = (results.get(system, {}).get('headline') or {}).get(field)
        period = (results.get(system, {}).get('headline') or {}).get('target_month' if system == 'inflation' else 'target_quarter')
        observed = series.get('cpi' if system == 'inflation' else 'gdp', pd.Series(dtype=float))
        freq = 'M' if system == 'inflation' else 'Q'
        if period and len(observed) and pd.Period(period, freq=freq) < observed.index[-1].to_period(freq):
            continue
        if isinstance(value, (int, float)) and math.isfinite(value):
            out[dest] = float(value)
            used.append(dest)
    lab = results.get('labor', {}).get('headline') or {}
    period = lab.get('target_month') or str(results.get('labor', {}).get('date', ''))[:7]
    target_month = pd.Period(period, freq='M') if period else None
    ur = lab.get('unemployment_forecast')
    if isinstance(ur, (int, float)) and math.isfinite(ur):
        observed = series['unemployment']
        if target_month is None or observed.empty or target_month >= observed.index[-1].to_period('M'):
            anchor = latest(observed.loc[:(target_month-3).end_time]) if target_month else before(observed, 85)
            if math.isfinite(anchor):
                out['unemployment_change'] = ur - anchor
                used.append('unemployment_change')
    nfp = lab.get('nfp_forecast')
    actuals = series['payrolls'].diff().dropna()
    if target_month is not None:
        actuals = actuals.loc[:(target_month-1).end_time]
        if len(series['payrolls']) and target_month < series['payrolls'].index[-1].to_period('M'):
            nfp = None
    if isinstance(nfp, (int, float)) and math.isfinite(nfp) and len(actuals) >= 2:
        out['payrolls_3m'] = (float(actuals.iloc[-2:].sum()) + nfp) / 3
        used.append('payrolls_3m')
    return out, used


def fit(rows, preprocessing="robust", class_weight=None):
    """Fixed regularization, no tuning on evaluation meetings; JSON artifact."""
    x = rows[FEATURES].astype(float).to_numpy()
    medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in x.T])
    x = np.where(np.isfinite(x), x, medians)
    if preprocessing == "robust":
        center = medians
        scale = (np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)) / 1.349
        scale = np.where(scale > 1e-8, scale, 1.)
        clip = 5.
        transformed = np.clip((x-center)/scale, -clip, clip)
    elif preprocessing == "standard":  # frozen v2 comparison in diagnostics
        scaler = StandardScaler().fit(x)
        center, scale, clip = scaler.mean_, scaler.scale_, None
        transformed = scaler.transform(x)
    else:
        raise ValueError("Unknown Fed preprocessing")
    # Each meeting carries equal total weight when several lead times exist.
    weights = 1 / rows.groupby('meeting_date')['meeting_date'].transform('count').to_numpy()
    weights *= len(weights) / weights.sum()
    model = LogisticRegression(C=.1, max_iter=2000, solver='lbfgs', class_weight=class_weight).fit(
        transformed, rows['actual'], sample_weight=weights)
    counts = rows.drop_duplicates('meeting_date').actual.value_counts()
    prior = [(counts.get(c, 0) + 1) / (counts.sum() + 3) for c in CLASSES]
    return {'version': VERSION, 'features': FEATURES, 'classes': list(model.classes_),
            'coef': model.coef_.tolist(), 'intercept': model.intercept_.tolist(),
            'mean': center.tolist(), 'scale': scale.tolist(),
            'preprocessing': preprocessing, 'clip': clip, 'class_weight': class_weight,
            'medians': medians.tolist(), 'prior': prior,
            'trained_through': str(rows.meeting_date.max())[:10],
            'n_meetings': int(rows.meeting_date.nunique()),
            'training_hash': hashlib.sha256((rows.to_csv(index=False) + str((VERSION, preprocessing, class_weight))).encode()).hexdigest()[:16]}


def predict(artifact, values):
    if artifact['version'] != VERSION or artifact['features'] != FEATURES:
        raise ValueError('Fed model feature version mismatch; refit required')
    x = np.array([values.get(k, np.nan) for k in FEATURES], dtype=float)
    x = np.where(np.isfinite(x), x, artifact['medians'])
    x = (x - artifact['mean']) / artifact['scale']
    if artifact.get('clip') is not None:
        x = np.clip(x, -artifact['clip'], artifact['clip'])
    logits = np.asarray(artifact['coef']) @ x + artifact['intercept']
    if len(logits) == 1:  # sklearn binary logistic encoding
        p = 1 / (1 + np.exp(-np.clip(logits[0], -700, 700)))
        probs = [1 - p, p]
    else:
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
    mapped = dict(zip(artifact['classes'], probs))
    return {c: float(.97 * mapped.get(c, 0) + .03 * artifact['prior'][i]) for i, c in enumerate(CLASSES)}


def metrics(rows):
    if len(rows) == 0:
        return {'n': 0}
    probs = rows[[f'p_{c}' for c in CLASSES]].to_numpy()
    targets = np.array([[int(y == c) for c in CLASSES] for y in rows.actual])
    recall = {c: float(np.mean(np.array(CLASSES)[probs.argmax(axis=1)][rows.actual.to_numpy()==c] == c)) if (rows.actual==c).any() else None for c in CLASSES}
    return {'n': len(rows), 'recall': recall, 'support': {c: int((rows.actual==c).sum()) for c in CLASSES}, 'accuracy': float(np.mean(np.array(CLASSES)[probs.argmax(axis=1)] == rows.actual)),
            'brier': float(np.mean(np.sum((probs - targets) ** 2, axis=1))),
            'log_loss': float(-np.mean(np.sum(targets * np.log(np.clip(probs, 1e-12, 1)), axis=1)))}
