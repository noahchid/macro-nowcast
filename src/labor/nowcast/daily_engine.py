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
    unemployment_forecast: float = np.nan
    unemployment_ci: tuple = (np.nan, np.nan)
    unemployment_samples: Optional[np.ndarray] = None
    nfp_forecast: float = np.nan
    nfp_ci: tuple = (np.nan, np.nan)
    nfp_samples: Optional[np.ndarray] = None
    freshness: dict = field(default_factory=dict)

class DailyNowcastEngine:
    def __init__(self, claims_model: ClaimsModel, unemployment_model: BridgeModel,
                 nfp_model: Union[BridgeModel, EnsembleNFPModel], daily_config: dict):
        self.claims_model = claims_model
        self.unemployment_model = unemployment_model
        self.nfp_model = nfp_model
        self.daily_config = daily_config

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
                        calibrators: dict = None) -> NowcastResult:
        """`calibrators` maps target key (icsa/unemployment/nfp) to an
        OOSCalibrator. When present, the headline CI is the signed
        split-conformal interval from out-of-sample errors; the bootstrap
        samples are kept for component-level work."""
        rng = np.random.default_rng(42)
        alpha = (1 - confidence) / 2
        calibrators = calibrators or {}

        def _ci(target_key, fc, samples):
            cal = calibrators.get(target_key)
            if cal is not None and np.isfinite(fc):
                lo, hi = cal.interval(fc, level=confidence)
                if np.isfinite(lo) and np.isfinite(hi):
                    return (float(lo), float(hi))
            return (float(np.percentile(samples, alpha * 100)),
                    float(np.percentile(samples, (1 - alpha) * 100)))

        # Claims forecast
        claims_fc = self.claims_model.forecast_one(weekly_df, today)
        claims_samples = self.claims_model.bootstrap_samples(claims_fc, n_boot=n_boot, rng=rng)
        claims_ci = _ci("icsa", claims_fc, claims_samples)

        # Partial-month bridge for monthly targets
        current_month_start = today.replace(day=1)
        if "icsa" in weekly_df.columns:
            month_claims = weekly_df.loc[weekly_df.index >= str(current_month_start), "icsa"]
            if len(month_claims) > 0:
                partial_avg = float(month_claims.mean())
            else:
                partial_avg = float(weekly_df["icsa"].dropna().iloc[-1])
            bridge_monthly = monthly_df.copy()
            bridge_row_date = current_month_start
            if bridge_row_date not in bridge_monthly.index:
                # Forward-fill from last known month so other predictors aren't NaN
                bridge_monthly.loc[bridge_row_date] = np.nan
                bridge_monthly = bridge_monthly.sort_index()
                bridge_monthly = bridge_monthly.ffill()
            bridge_monthly.loc[bridge_row_date, "icsa_monthly_avg"] = partial_avg
            if "ccsa" in weekly_df.columns:
                month_ccsa = weekly_df.loc[weekly_df.index >= str(current_month_start), "ccsa"]
                if len(month_ccsa) > 0:
                    bridge_monthly.loc[bridge_row_date, "ccsa_monthly_avg"] = float(month_ccsa.mean())
        else:
            bridge_monthly = monthly_df

        # Unemployment forecast
        unemp_fc = self.unemployment_model.forecast_one(bridge_monthly, today)
        unemp_samples = self.unemployment_model.bootstrap_samples(unemp_fc, n_boot=n_boot, rng=rng)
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

        return NowcastResult(
            date=today.strftime("%Y-%m-%d"),
            claims_forecast=claims_fc, claims_ci=claims_ci, claims_samples=claims_samples,
            unemployment_forecast=unemp_fc, unemployment_ci=unemp_ci, unemployment_samples=unemp_samples,
            nfp_forecast=nfp_fc, nfp_ci=nfp_ci, nfp_samples=nfp_samples,
            freshness=freshness)
