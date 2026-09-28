"""
model_registry.py — Config Parsing and Model Instantiation
"""
from dataclasses import dataclass, field
from pathlib import Path
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "targets.yaml"


@dataclass
class TargetConfig:
    key: str
    label: str
    fred_id: str
    frequency: str
    transform: str
    model_type: str
    refit_cadence: str
    forecast_horizon: int
    train_start: str
    train_end: str
    predictors: list = field(default_factory=list)
    thresholds: list = field(default_factory=list)
    bridge_predictor: str = ""
    ensemble: dict = field(default_factory=dict)
    # Estimation scale and estimator (claims only); defaults keep level OLS.
    model_scale: str = "level"
    estimator: str = "ols"

    @classmethod
    def from_yaml(cls, key: str, d: dict) -> "TargetConfig":
        return cls(
            key=key, label=d.get("label", key), fred_id=d.get("fred_id", ""),
            frequency=d.get("frequency", "monthly"), transform=d.get("transform", "level"),
            model_type=d.get("model_type", "bridge"), refit_cadence=d.get("refit_cadence", "monthly"),
            forecast_horizon=d.get("forecast_horizon", 3),
            train_start=d.get("train_start", "2010-01-01"), train_end=d.get("train_end", "2022-12-01"),
            predictors=d.get("predictors", []), thresholds=d.get("thresholds", []),
            bridge_predictor=d.get("bridge_predictor", ""),
            ensemble=d.get("ensemble", {}),
            model_scale=d.get("model_scale", "level"), estimator=d.get("estimator", "ols"),
        )


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_target_configs(config: dict = None) -> dict[str, TargetConfig]:
    if config is None:
        config = load_config()
    targets = config.get("targets", {})
    return {key: TargetConfig.from_yaml(key, spec) for key, spec in targets.items()}
