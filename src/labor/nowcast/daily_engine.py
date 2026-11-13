"""
daily_nowcast_engine.py — Labor Market Daily Nowcast Engine
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Union
import numpy as np
import pandas as pd
from labor.models.claims_model import ClaimsModel
from labor.models.bridge_model import BridgeModel
from labor.models.ensemble_model import EnsembleNFPModel
from labor.data.transforms import compute_monthly_avg

@dataclass
class NowcastResult:
    date: str
    claims_forecast: float
    claims_ci: tuple = (np.nan, np.nan)
    claims_samples: Optional[np.ndarray] = None
    claims_target_period: Optional[str] = None
    unemployment_forecast: float = np.nan
    unemployment_ci: tuple = (np.nan, np.nan)
    unemployment_samples: Optional[np.ndarray] = None
    nfp_forecast: float = np.nan
    nfp_ci: tuple = (np.nan, np.nan)
    nfp_samples: Optional[np.ndarray] = None
    freshness: dict = field(default_factory=dict)
    input_alignment: dict = field(default_factory=dict)
    nfp_ensemble: dict = field(default_factory=dict)

class DailyNowcastEngine:
    def __init__(self, claims_model: ClaimsModel, unemployment_model: BridgeModel,
                 nfp_model: Union[BridgeModel, EnsembleNFPModel], daily_config: dict,
                 unemployment_adjuster=None):
        self.claims_model = claims_model
        self.unemployment_model = unemployment_model
        self.nfp_model = nfp_model
        self.daily_config = daily_config
        # Optional point adjustment (labor.nowcast.unemployment_adjustment).
        # Applied before the band/probabilities so all three stay consistent.
        self.unemployment_adjuster = unemployment_adjuster

    @staticmethod
    def _current_month_label(today: pd.Timestamp) -> str:
        return today.strftime("%Y-%m")

    @staticmethod
    def _current_week_label(today: pd.Timestamp) -> str:
        iso = today.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"

    @staticmethod
    def _is_thursday(today: pd.Timestamp) -> bool:
        return today.dayofweek == 3

    def compute_nowcast(self, weekly_df: pd.DataFrame, monthly_df: pd.DataFrame,
                        daily_hf: pd.DataFrame, today: pd.Timestamp,
                        n_boot: int = 2000, confidence: float = 0.90,
                        calibrators: dict = None,
                        claims_errors: pd.DataFrame = None) -> NowcastResult:
        """`calibrators` maps target key (icsa/unemployment/nfp) to an
        OOSCalibrator. When present, the headline CI is the signed
        split-conformal interval from out-of-sample errors; the bootstrap
        samples are kept for component-level work."""
        # Observation-date guard; callers must still supply release-available data.
        weekly_df = weekly_df.loc[weekly_df.index <= today].copy() if not weekly_df.empty else weekly_df
        monthly_df = monthly_df.loc[monthly_df.index <= today].copy() if not monthly_df.empty else monthly_df
        daily_hf = daily_hf.loc[daily_hf.index <= today].copy() if not daily_hf.empty else daily_hf
        rng = np.random.default_rng(42)
        alpha = (1 - confidence) / 2
        from labor.claims_runtime import compatible_calibrators
        calibrators = compatible_calibrators(calibrators)

        def _ci(target_key, fc, samples):
            cal = calibrators.get(target_key)
            if cal is not None and np.isfinite(fc):
                lo, hi = cal.interval(fc, level=confidence)
                if np.isfinite(lo) and np.isfinite(hi):
                    return (float(lo), float(hi))
            return (float(np.percentile(samples, alpha * 100)),
                    float(np.percentile(samples, (1 - alpha) * 100)))

        # Claims forecast
        from labor.models.claims_model import FEATURE_VERSION
        claims_target = ClaimsModel.next_target_week(weekly_df, as_of=today)
        claims_fc = np.nan
        claims_samples = np.full(n_boot, np.nan)
        if (claims_target is not None and not pd.isna(claims_target)
                and getattr(self.claims_model, "feature_version", None) == FEATURE_VERSION
                and getattr(self.claims_model, "model", None) is not None):
            claims_fc = self.claims_model.forecast_one(weekly_df, claims_target)
            claims_samples = self.claims_model.bootstrap_samples(claims_fc, n_boot=n_boot, rng=rng)
        claims_period = pd.Timestamp(claims_target).date().isoformat() if claims_target is not None and not pd.isna(claims_target) else None
        claims_ci = _ci("icsa", claims_fc, claims_samples)
        claims_interval = "out-of-sample errors" if "icsa" in calibrators else "in-sample residual bootstrap"
        if claims_errors is not None and claims_period is not None and np.isfinite(claims_fc) and claims_fc > 0:
            from labor import claims_errors as ce
            horizon = (ce.release_date(claims_target) - today.normalize()).days
            window = ce.bucket(horizon)
            errors = ce.matching_errors(claims_errors, window, today) if window else None
            if errors is not None:
                # Separate generator: other targets' draws are unchanged.
                claims_samples = ce.samples(claims_fc, errors, n_boot, np.random.default_rng(43))
                claims_ci = ce.band(claims_fc, errors, confidence)
                claims_interval = f"matching released errors ({window}-day bucket, n={len(errors)})"
            else:
                claims_interval += f" (no matching released errors for horizon {horizon} days)"

        # Only claims proxies are inserted into the current month. Other
        # predictors/targets retain their own periods and explicit missingness.
        current_month_start = today.normalize().replace(day=1)
        bridge_monthly = monthly_df.copy()
        proxies = {}
        for column in ('icsa', 'ccsa'):
            if column not in weekly_df:
                continue
            known = weekly_df[column].dropna()
            current = known.loc[current_month_start:today]
            source = current if len(current) else known.tail(1)
            if source.empty or (today-source.index.max()).days > 21:
                continue
            name = f'{column}_monthly_avg'
            bridge_monthly.loc[current_month_start, name] = float(source.mean())
            proxies[name] = {'target_period': str(current_month_start.to_period('M')),
                             'method': 'partial_month_mean' if len(current) else 'last_week_proxy',
                             'observations': len(source), 'last_week_ending': str(source.index.max().date())}
        bridge_monthly = bridge_monthly.sort_index()

        # Unemployment forecast
        unemp_fc = self.unemployment_model.forecast_one(bridge_monthly, today)
        unemp_samples = self.unemployment_model.bootstrap_samples(unemp_fc, n_boot=n_boot, rng=rng)
        unemp_adjustment = {}
        if self.unemployment_adjuster is not None:
            from labor.nowcast.unemployment_adjustment import latest_released
            last, last_period = latest_released(monthly_df, today)
            raw = unemp_fc
            unemp_fc = self.unemployment_adjuster.apply(raw, last)
            unemp_samples = self.unemployment_adjuster.apply_samples(unemp_samples, last)
            unemp_adjustment = {**self.unemployment_adjuster.describe(),
                                'levels_bridge_forecast': float(raw) if np.isfinite(raw) else None,
                                'latest_released': last if np.isfinite(last) else None,
                                'latest_released_period': last_period}
        unemp_ci = _ci("unemployment", unemp_fc, unemp_samples)

        # NFP forecast
        nfp_fc = self.nfp_model.forecast_one(bridge_monthly, today)
        nfp_samples = self.nfp_model.bootstrap_samples(nfp_fc, n_boot=n_boot, rng=rng)
        nfp_ci = _ci("nfp", nfp_fc, nfp_samples)

        # Freshness
        freshness = {}
        for df_name, df_val in [("weekly", weekly_df), ("daily", daily_hf), ("monthly", monthly_df)]:
            if df_val is not None and not df_val.empty:
                for col in df_val.columns:
                    valid = df_val[col].dropna()
                    if len(valid) > 0:
                        freshness[f"{df_name}/{col}"] = str(valid.index[-1])[:10]

        def audit(model):
            out = {key: dict(item) for key, item in getattr(model, "last_feature_audit", {}).items()}
            for key, item in out.items():
                proxy = proxies.get(key.rsplit("_lag", 1)[0])
                if proxy and item["source_period"] == proxy["target_period"]:
                    item["status"] = proxy["method"]
                    item["source_week_ending"] = proxy["last_week_ending"]
            return out

        return NowcastResult(
            date=today.strftime("%Y-%m-%d"),
            claims_target_period=claims_period,
            claims_forecast=claims_fc, claims_ci=claims_ci, claims_samples=claims_samples,
            unemployment_forecast=unemp_fc, unemployment_ci=unemp_ci, unemployment_samples=unemp_samples,
            nfp_forecast=nfp_fc, nfp_ci=nfp_ci, nfp_samples=nfp_samples,
            freshness=freshness,
            nfp_ensemble=self.nfp_model.forecast_diagnostics() if hasattr(self.nfp_model, "forecast_diagnostics") else {},
            input_alignment={"claims": {"target_period": claims_period,
                             "feature_version": getattr(self.claims_model, "feature_version", None),
                             "features": getattr(self.claims_model, "last_feature_audit", {}),
                             "omitted_predictors": getattr(self.claims_model, "omitted_predictors", []),
                             "interval_method": claims_interval},
                             "claims_proxies": proxies,
                             "unemployment": audit(self.unemployment_model),
                             **({"unemployment_adjustment": unemp_adjustment} if unemp_adjustment else {}),
                             "nfp": {name: audit(getattr(self.nfp_model, name, self.nfp_model))
                                     for name in ('ols_model', 'ridge_model')}})
