"""
probability.py — GDP Threshold Probabilities
==============================================
Computes P(GDP < 0%), P(GDP > 2%), etc. from bootstrap samples.
"""

import numpy as np


# Default GDP thresholds
GDP_THRESHOLDS = {
    "lt_0": ("lt", 0.0),    # Recession signal
    "gt_0": ("gt", 0.0),
    "gt_1": ("gt", 1.0),
    "gt_2": ("gt", 2.0),    # Trend growth
    "gt_3": ("gt", 3.0),    # Above trend
}


def compute_threshold_probs(
    samples: np.ndarray,
    thresholds: dict = None,
) -> dict:
    """Compute probability of GDP exceeding various thresholds."""
    if thresholds is None:
        thresholds = GDP_THRESHOLDS

    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if not samples.size:
        return {}
    probs = {}
    for key, (direction, threshold) in thresholds.items():
        if direction == "gt":
            probs[key] = float(np.mean(samples > threshold))
        else:
            probs[key] = float(np.mean(samples < threshold))
    return probs


def format_probability_table(probs: dict) -> str:
    """Format probability table for text report."""
    lines = ["Probability Distribution:"]
    labels = {
        "lt_0": "P(GDP < 0%)",
        "gt_0": "P(GDP > 0%)",
        "gt_1": "P(GDP > 1%)",
        "gt_2": "P(GDP > 2%)",
        "gt_3": "P(GDP > 3%)",
    }
    for key, label in labels.items():
        if key in probs:
            lines.append(f"  {label:18s} = {probs[key]:5.0%}")
    return "\n".join(lines)
