"""Exact-sum nowcast headline: the sum of the available rows, never rescaled."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gdp.nowcast_hf.config import NowcastConfig


@dataclass
class HeadlineResult:
    value: float
    status: str  # 'complete' | 'partial' | 'unavailable'
    missing: list[str]
    contributions: dict[str, float]


def _absent(v) -> bool:
    return v is None or bool(np.isnan(v))


def headline(rows: dict[str, float], cfg: NowcastConfig) -> HeadlineResult:
    """Growth rows contribute ``weight * row``; contribution rows (inventories, net
    exports) contribute ``row`` at weight 1.0. A NaN or absent row contributes nothing and
    is listed in ``missing`` (config order); the remaining rows are not rescaled.
    ``value == sum(contributions.values())`` exactly. If all growth rows are missing the
    status is 'unavailable', value is NaN and contributions is empty.
    """
    growth = list(cfg.weights)
    order = growth + [k for k in cfg.contributions if k not in cfg.weights]
    missing = [k for k in order if _absent(rows.get(k))]
    if all(k in missing for k in growth):
        return HeadlineResult(float("nan"), "unavailable", missing, {})
    contributions = {
        k: (cfg.weights[k] * rows[k] if k in cfg.weights else float(rows[k]))
        for k in order if k not in missing
    }
    return HeadlineResult(sum(contributions.values()), "partial" if missing else "complete", missing, contributions)
