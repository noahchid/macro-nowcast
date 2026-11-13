"""Three-state U-3 move model: P(down / flat / up) for the next print.

Research challenger ported from the retired labor repo (commit 6443f26).
The published unemployment rate is rounded to 0.1 pp, so the target is the
rounded month-on-month change of the published rate:

    down: change <= -0.1 pp     flat: change == 0.0 pp     up: change >= +0.1 pp

A standardized multinomial logistic regression maps current-month claims
(levels and changes, partial-month proxies live) and last month's U-3 change
to the three probabilities. With too little history it falls back to the
expanding class frequencies (climatology). Features use the calendar-month
builder in ``unemployment_change_features``; see docs/LABOR_UNEMPLOYMENT_MOVE.md
for the release-causal evaluation. Not a production forecast.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from labor.models.unemployment_change_features import (
    CHANGE_FEATURE_VERSION, MOVE_PREDICTORS, forecast_inputs, training_panel)

DOWN, FLAT, UP = -1, 0, 1
CLASSES = (DOWN, FLAT, UP)
NAMES = {DOWN: 'down', FLAT: 'flat', UP: 'up'}
TICK = 0.1


def label_move(change: float, tick: float = TICK) -> float:
    """Rounded 3-state label; non-finite changes stay missing (never 'flat')."""
    if change is None or not np.isfinite(change):
        return np.nan
    rounded = round(float(change), 1)
    if rounded >= tick - 1e-9:
        return UP
    if rounded <= -tick + 1e-9:
        return DOWN
    return FLAT


def label_moves(changes: pd.Series) -> pd.Series:
    return pd.Series([label_move(v) for v in changes], index=changes.index, dtype=float)


def move_config(config):
    """Copy of the unemployment TargetConfig with the move-model predictors."""
    result = copy.deepcopy(config)
    result.predictors = copy.deepcopy(MOVE_PREDICTORS)
    result.model_type = 'move_logit'
    return result


class UnemploymentMoveModel:
    def __init__(self, config, exclude_covid: bool = True, C: float = 0.5,
                 min_train: int = 60):
        self.config = config
        self._exclude_covid = exclude_covid
        self._C = C
        self._min_train = min_train
        self.model = None
        self.feature_cols: list[str] = []
        self._classes: list[int] = []
        self.class_base_rate: dict[int, float] = {}
        self.class_expected_change: dict[int, float] = {}
        self._using_fallback = False
        self.n_train = 0
        self.train_period: tuple = (None, None)
        self.last_feature_audit: dict = {}

    @property
    def key(self) -> str:
        return self.config.key

    def _set_class_stats(self, delta: pd.Series, labels: pd.Series) -> None:
        for c in CLASSES:
            mask = labels == c
            self.class_base_rate[c] = float(mask.mean()) if len(labels) else 1 / 3
            self.class_expected_change[c] = float(delta[mask].mean()) if mask.any() else TICK * c

    def fit(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        self.feature_version = CHANGE_FEATURE_VERSION
        frame, columns = training_panel(monthly_df, self.key, self.config.predictors,
                                        train_end, self._exclude_covid)
        if len(frame) < self._min_train or not columns:
            return self._fit_fallback(monthly_df, train_end)
        labels = label_moves(frame['_delta'])
        if labels.nunique() < 2:
            return self._fit_fallback(monthly_df, train_end)
        try:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=self._C, max_iter=2000))
            clf.fit(frame[columns].to_numpy(), labels.astype(int).to_numpy())
        except Exception as exc:  # pragma: no cover - defensive, mirrors BridgeModel
            print(f'  WARN: move model fit failed: {exc}')
            return self._fit_fallback(monthly_df, train_end)
        self.model = clf
        self.feature_cols = columns
        self._classes = [int(c) for c in clf.classes_]
        self._set_class_stats(frame['_delta'], labels)
        self._using_fallback = False
        self.n_train = len(frame)
        self.train_period = (frame.index.min(), frame.index.max())
        return True

    def _fit_fallback(self, monthly_df: pd.DataFrame, train_end: str) -> bool:
        """Climatology: training-period class frequencies of the rounded change."""
        frame, _ = training_panel(monthly_df, self.key, [], train_end, self._exclude_covid)
        if len(frame) < 24:
            return False
        labels = label_moves(frame['_delta'])
        self._set_class_stats(frame['_delta'], labels)
        self.model = None
        self.feature_cols = []
        self._classes = list(CLASSES)
        self._using_fallback = True
        self.n_train = len(frame)
        self.train_period = (frame.index.min(), frame.index.max())
        return True

    def _climatology(self) -> dict:
        return {NAMES[c]: self.class_base_rate.get(c, np.nan) for c in CLASSES}

    def move_probabilities(self, monthly_df: pd.DataFrame, forecast_date) -> dict:
        """{'down','flat','up'} for target month ``forecast_date`` (NaN if the
        prior month's level is unreleased; climatology only if fitted so)."""
        if getattr(self, 'feature_version', None) != CHANGE_FEATURE_VERSION:
            raise ValueError('Unemployment change feature schema changed; refit the move model')
        features, audit, anchor = forecast_inputs(monthly_df, self.key, self.config.predictors,
                                                  forecast_date, self.feature_cols)
        self.last_feature_audit = audit
        self.last_anchor = anchor
        if not np.isfinite(anchor):
            return {name: np.nan for name in NAMES.values()}
        if self._using_fallback or self.model is None:
            return self._climatology()
        row = [features.get(c, np.nan) for c in self.feature_cols]
        if not np.isfinite(row).all():
            return {name: np.nan for name in NAMES.values()}
        proba = dict(zip(self._classes, self.model.predict_proba(np.array([row]))[0]))
        return {NAMES[c]: float(proba.get(c, 0.0)) for c in CLASSES}

    def forecast_one(self, monthly_df: pd.DataFrame, forecast_date) -> float:
        """Secondary output: anchor + probability-weighted class mean change."""
        probs = self.move_probabilities(monthly_df, forecast_date)
        if not np.isfinite(list(probs.values())).all():
            return np.nan
        change = sum(probs[NAMES[c]] * self.class_expected_change.get(c, 0.0) for c in CLASSES)
        return float(self.last_anchor + change)

    def summary(self) -> dict:
        return {'key': self.key, 'model_type': 'move_logit', 'using_fallback': self._using_fallback,
                'features': self.feature_cols, 'n_train': self.n_train,
                'train_period': [str(p.date()) if p is not None else None for p in self.train_period],
                'class_base_rate': {NAMES[k]: v for k, v in self.class_base_rate.items()},
                'class_expected_change': {NAMES[k]: v for k, v in self.class_expected_change.items()}}
