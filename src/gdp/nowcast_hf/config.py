"""Nowcast configuration: rows, inputs, weights, and validation against the bridge."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from shared.paths import DATA_PROC

DATA_DIR = DATA_PROC / "gdp_nowcast"
BUNDLE_PATH = DATA_PROC / "gdp_nowcast_models.pkl"

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
NOWCAST_CONFIG_PATH = _CONFIG_DIR / "gdp_nowcast.yaml"
COMPONENTS_CONFIG_PATH = _CONFIG_DIR / "gdp_components.yaml"

BRIDGE_ROWS = (
    "pce_goods", "pce_services", "nonres_fixed_investment",
    "residential_investment", "inventories", "government", "net_exports",
)
CONTRIBUTION_ROWS = ("inventories", "net_exports")
# Bridge predictors an advance indicator deliberately replaces in the nowcast.
REPLACED_BRIDGE_PREDICTORS = {
    "inventories": {"mfg_sales"},
    "net_exports": {"trade_balance_change"},
}
# Groups the owner decided to keep regardless of the gate.
OWNER_KEPT_GROUPS = frozenset(
    {"bridge_monthly", "capex_surveys", "advance_trade", "advance_inventories"}
)
FREQUENCIES = ("monthly", "weekly", "daily")


@dataclass(frozen=True)
class InputSpec:
    name: str
    source: str
    series: str
    frequency: str
    transform: str
    group: str
    display: str
    enabled: bool = True


@dataclass(frozen=True)
class RowSpec:
    key: str
    label: str
    inputs: list[InputSpec] = field(default_factory=list)
    ar_lag: int = 1
    ridge_alpha: float = 0.0
    max_abs_coef: float | None = None


@dataclass(frozen=True)
class NowcastConfig:
    rows: dict[str, RowSpec]
    weights: dict[str, float]
    contributions: tuple[str, ...]


def load_nowcast_config(path: Path | str | None = None) -> NowcastConfig:
    raw = yaml.safe_load(Path(path or NOWCAST_CONFIG_PATH).read_text())
    rows = {}
    for key, r in raw["rows"].items():
        inputs = [InputSpec(**i) for i in r.get("inputs", [])]
        bad = [i.name for i in inputs if i.frequency not in FREQUENCIES]
        if bad:
            raise ValueError(f"{key}: invalid frequency for {bad}")
        rows[key] = RowSpec(
            key=key,
            label=r["label"],
            inputs=inputs,
            ar_lag=r.get("ar_lag", 1),
            ridge_alpha=float(r.get("ridge_alpha", 0.0)),
            max_abs_coef=r.get("max_abs_coef"),
        )
    return NowcastConfig(
        rows=rows,
        weights={k: float(v) for k, v in raw["weights"].items()},
        contributions=tuple(raw["contributions"]),
    )


def _bridge_predictors(components_path: Path | str | None = None) -> dict[str, set[str]]:
    comps = yaml.safe_load(Path(components_path or COMPONENTS_CONFIG_PATH).read_text())["components"]
    return {
        key: {p["name"] for p in c["model"]["predictors"] if p["name"] != "_ar1"}
        for key, c in comps.items()
    }


def validate_nowcast_config(cfg: NowcastConfig, components_path: Path | str | None = None) -> None:
    if set(cfg.rows) != set(BRIDGE_ROWS):
        raise ValueError(f"nowcast rows {sorted(cfg.rows)} are not the bridge rows {sorted(BRIDGE_ROWS)}")
    if tuple(cfg.contributions) != CONTRIBUTION_ROWS:
        raise ValueError(f"contribution rows must be {CONTRIBUTION_ROWS}, got {tuple(cfg.contributions)}")
    bridge = _bridge_predictors(components_path)
    for key, row in cfg.rows.items():
        have = {i.name for i in row.inputs if i.group == "bridge_monthly"}
        missing = bridge.get(key, set()) - REPLACED_BRIDGE_PREDICTORS.get(key, set()) - have
        if missing:
            raise ValueError(f"{key}: bridge predictors missing from nowcast config: {sorted(missing)}")


def enabled_inputs(cfg: NowcastConfig, gate: dict | None = None) -> list[tuple[str, InputSpec]]:
    """(row_key, spec) for enabled inputs, minus gate-dropped groups.

    `gate[group]['keep'] is False` drops every input of that group, except the
    owner-kept groups, which are never dropped.
    """
    out = []
    for key, row in cfg.rows.items():
        for spec in row.inputs:
            if not spec.enabled:
                continue
            if gate and spec.group not in OWNER_KEPT_GROUPS:
                if (gate.get(spec.group) or {}).get("keep") is False:
                    continue
            out.append((key, spec))
    return out
