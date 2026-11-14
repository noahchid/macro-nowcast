"""Display-only config for the GDP component section of the daily email.

Maps bridge components and predictors to human labels and indicator formats.
Nothing here feeds the model; ``gdp_display.yaml`` is deliberately separate
from ``gdp_components.yaml`` (which is hashed into the training signature).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from gdp.models.bridge_model import ComponentConfig

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "gdp_display.yaml"
VALID_FMTS = frozenset({"pct_mom", "diff_k", "level_m", "usd_b"})
MODEL_KINDS = frozenset({"main", "release_fallback", "ar_fallback"})


@dataclass(frozen=True)
class Indicator:
    label: str
    column: str
    fmt: str


@dataclass(frozen=True)
class RowDisplay:
    label: str
    indicators: dict[str, Indicator]

    def indicator(self, kind: str) -> Indicator:
        """Indicator for a model kind, falling back to ``main``."""
        return self.indicators.get(kind) or self.indicators["main"]


@dataclass(frozen=True)
class PredictorSource:
    column: str
    release: str


@dataclass(frozen=True)
class DisplayConfig:
    rows: dict[str, RowDisplay]
    predictors: dict[str, PredictorSource]
    other_inputs: dict[str, str]


def load_display_config(path: Path | None = None) -> DisplayConfig:
    with open(path or DEFAULT_PATH) as f:
        raw = yaml.safe_load(f)
    rows = {
        key: RowDisplay(
            label=r["label"],
            indicators={
                kind: Indicator(label=i["label"], column=i["column"], fmt=i["fmt"])
                for kind, i in r["indicators"].items()
            },
        )
        for key, r in raw["rows"].items()
    }
    predictors = {
        name: PredictorSource(column=p["column"], release=p["release"])
        for name, p in raw["predictors"].items()
    }
    return DisplayConfig(
        rows=rows,
        predictors=predictors,
        other_inputs=dict(raw.get("other_inputs") or {}),
    )


def validate_display_config(
    display: DisplayConfig, component_configs: dict[str, ComponentConfig]
) -> list[str]:
    """Return problems found (empty means OK)."""
    problems: list[str] = []
    for key, row in display.rows.items():
        if "main" not in row.indicators:
            problems.append(f"row {key!r} has no 'main' indicator")
        for kind, ind in row.indicators.items():
            if kind not in MODEL_KINDS:
                problems.append(f"row {key!r} has unknown model kind {kind!r}")
            if ind.fmt not in VALID_FMTS:
                problems.append(f"row {key!r} indicator {kind!r} has unknown fmt {ind.fmt!r}")
    for key, cfg in component_configs.items():
        if key not in display.rows:
            problems.append(f"component {key!r} has no display row")
        for pred in [*cfg.predictors, *cfg.release_fallback_predictors]:
            name = pred["name"] if isinstance(pred, dict) else str(pred)
            if name.startswith("_ar"):
                continue
            if name not in display.predictors:
                problems.append(f"predictor {name!r} (component {key!r}) has no display entry")
    return problems
