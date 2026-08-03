"""Inflation system interface — clean entry points for the unified runner."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from shared.signal import MacroSignal
from shared.paths import DATA_PROC


def monthly_refit(monthly_df: pd.DataFrame, external_df: pd.DataFrame = None) -> dict:
    """Refit all inflation models. Returns model bundle dict."""
    from inflation.data.transforms import compute_all_residuals
    from inflation.forecast.forecaster import Forecaster
    from inflation.models.aggregator import Aggregator
    from inflation.models.model_registry import (
        load_config,
        build_item_configs,
        build_models,
        fit_all,
        get_train_end,
    )

    config = load_config()
    macro = monthly_df.copy()
    if external_df is not None:
        # Backward compatibility for callers that still pass external columns
        # separately. The production runner now passes one fully-enriched frame.
        for column in external_df.columns:
            macro[column] = external_df[column]
    macro = compute_all_residuals(macro, config)

    item_configs = build_item_configs(config)
    models = build_models(config)
    train_end = get_train_end(config)
    models = fit_all(models, macro, train_end)
    aggregator = Aggregator(item_configs, config.get("groups", {}))

    forecaster = Forecaster(models, aggregator)
    forecast = forecaster.forecast_with_intervals(macro, horizon=18)

    return {
        "items": models,
        "aggregator": aggregator,
        "forecast": forecast,
        "forecaster": forecaster,
        "item_configs": item_configs,
        "config": config,
        "train_end": train_end,
    }


def daily_nowcast(monthly_df: pd.DataFrame, daily_df: pd.DataFrame,
                  today: pd.Timestamp,
                  model_bundle: dict = None) -> list[MacroSignal]:
    """Run daily inflation nowcast. Returns list of MacroSignal objects."""
    if model_bundle is None:
        from shared.model_io import load_models
        model_bundle = load_models(DATA_PROC / "inflation_models.pkl")

    from inflation.nowcast.daily_engine import DailyNowcastEngine

    daily_config_path = Path(__file__).resolve().parent / "config" / "daily_sources.yaml"
    with open(daily_config_path) as config_file:
        daily_config = yaml.safe_load(config_file)

    engine = DailyNowcastEngine(
        model_bundle["items"],
        model_bundle["aggregator"],
        model_bundle["config"],
        daily_config,
    )
    result = engine.compute_nowcast(
        monthly_df,
        daily_df,
        model_bundle.get("forecast", pd.DataFrame()),
        today,
    )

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
