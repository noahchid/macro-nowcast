"""Inflation system interface — clean entry points for the unified runner."""
from __future__ import annotations
import pandas as pd
from shared.signal import MacroSignal
from shared.paths import DATA_PROC


def monthly_refit(monthly_df: pd.DataFrame, external_df: pd.DataFrame = None) -> dict:
    """Refit all inflation models. Returns model bundle dict."""
    from inflation.models.model_registry import load_config, build_item_configs
    from inflation.forecast.forecaster import Forecaster

    config = load_config()
    item_configs = build_item_configs(config)

    forecaster = Forecaster(item_configs)
    forecaster.fit(monthly_df, external_df=external_df)

    return {
        "forecaster": forecaster,
        "item_configs": item_configs,
        "config": config,
    }


def daily_nowcast(monthly_df: pd.DataFrame, daily_df: pd.DataFrame,
                  today: pd.Timestamp,
                  model_bundle: dict = None) -> list[MacroSignal]:
    """Run daily inflation nowcast. Returns list of MacroSignal objects."""
    if model_bundle is None:
        from shared.model_io import load_models
        model_bundle = load_models(DATA_PROC / "inflation_models.pkl")

    from inflation.nowcast.daily_engine import DailyNowcastEngine

    engine = DailyNowcastEngine(model_bundle)
    result = engine.compute_nowcast(monthly_df, daily_df, today)

    signals = []
    signals.append(MacroSignal(
        schema_version="1.0",
        system="inflation_headline",
        date=today.strftime("%Y-%m-%d"),
        target_period=today.strftime("%Y-%m"),
        point_estimate=result.headline,
        ci_lower=getattr(result, "headline_lower", 0.0) or 0.0,
        ci_upper=getattr(result, "headline_upper", 0.0) or 0.0,
    ))
    signals.append(MacroSignal(
        schema_version="1.0",
        system="inflation_core",
        date=today.strftime("%Y-%m-%d"),
        target_period=today.strftime("%Y-%m"),
        point_estimate=result.core,
        ci_lower=getattr(result, "core_lower", 0.0) or 0.0,
        ci_upper=getattr(result, "core_upper", 0.0) or 0.0,
    ))
    return signals
