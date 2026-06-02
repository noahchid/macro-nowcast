"""Labor system interface — clean entry points for the unified runner."""
from __future__ import annotations
import pandas as pd
from shared.signal import MacroSignal
from shared.paths import DATA_PROC


def monthly_refit(monthly_df: pd.DataFrame, weekly_df: pd.DataFrame,
                  target_configs: dict) -> dict:
    """Refit all labor models. Returns model bundle dict."""
    from labor.models.claims_model import ClaimsModel
    from labor.models.bridge_model import BridgeModel
    from labor.models.ensemble_model import EnsembleNFPModel
    from labor.data.transforms import compute_all_transforms

    monthly_df = compute_all_transforms(monthly_df)

    # Claims
    claims_cfg = target_configs["icsa"]
    claims_model = ClaimsModel(claims_cfg)
    claims_model.fit(weekly_df, train_end=claims_cfg.train_end)

    # Unemployment
    unemp_cfg = target_configs["unemployment"]
    unemp_model = BridgeModel(unemp_cfg)
    unemp_model.fit(monthly_df, train_end=unemp_cfg.train_end)

    # NFP ensemble
    nfp_cfg = target_configs["nfp"]
    nfp_model = EnsembleNFPModel(nfp_cfg)
    nfp_model.fit(monthly_df, train_end=nfp_cfg.train_end)

    return {
        "claims_model": claims_model,
        "unemployment_model": unemp_model,
        "nfp_model": nfp_model,
        "target_configs": target_configs,
    }


def daily_nowcast(monthly_df: pd.DataFrame, weekly_df: pd.DataFrame,
                  daily_df: pd.DataFrame, today: pd.Timestamp,
                  model_bundle: dict = None) -> list[MacroSignal]:
    """Run daily labor nowcast. Returns list of MacroSignal objects."""
    from labor.nowcast.regime_signal import compute_labor_regime

    signals = []

    # Regime signal (always runs)
    regime = compute_labor_regime(weekly_df, monthly_df, today)
    signals.append(MacroSignal(
        schema_version="1.0",
        system="labor",
        date=today.strftime("%Y-%m-%d"),
        target_period=today.strftime("%Y-%m"),
        point_estimate=regime.regime_score,
        ci_lower=0.0, ci_upper=1.0,
        components={
            "regime": regime.regime,
            "regime_score": regime.regime_score,
            "claims_trend": regime.claims_trend,
            "nfp_trend": regime.nfp_trend,
        },
    ))

    # Model forecasts (if bundle provided)
    if model_bundle:
        from labor.nowcast.daily_engine import DailyNowcastEngine
        engine = DailyNowcastEngine(
            model_bundle["claims_model"],
            model_bundle["unemployment_model"],
            model_bundle["nfp_model"],
            {},
        )
        result = engine.compute_nowcast(weekly_df, monthly_df, daily_df, today)
        for system, fc, ci in [
            ("labor_claims", result.claims_forecast, result.claims_ci),
            ("labor_unemployment", result.unemployment_forecast, result.unemployment_ci),
            ("labor_payrolls", result.nfp_forecast, result.nfp_ci),
        ]:
            signals.append(MacroSignal(
                schema_version="1.0", system=system,
                date=today.strftime("%Y-%m-%d"),
                target_period=today.strftime("%Y-%m"),
                point_estimate=fc, ci_lower=ci[0], ci_upper=ci[1],
            ))

    return signals
