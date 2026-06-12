"""probability.py — Labor Market Threshold Probabilities"""
import numpy as np


def calibrated_threshold_probs(calibrator, forecast: float, thresholds: list[dict],
                               iso_history_fn=None) -> dict:
    """Threshold probabilities from out-of-sample errors (Phase 1).

    calibrator: shared.calibration.OOSCalibrator for the target.
    iso_history_fn: optional callable threshold_value -> (hist_probs,
        hist_outcomes) in P(y > value) terms, enabling the expanding isotonic
        layer (NFP). "lt" thresholds are derived as 1 - P(y > value) so both
        directions share one isotonic history.
    Returns {} if the calibrator cannot produce probabilities (caller should
    fall back to bootstrap samples).
    """
    if calibrator is None or forecast is None or not np.isfinite(forecast):
        return {}
    probs = {}
    for t in thresholds:
        value = t["value"]
        hist_p, hist_o = (None, None)
        if iso_history_fn is not None:
            hist_p, hist_o = iso_history_fn(value)
            if hist_p is not None and len(hist_p) == 0:
                hist_p, hist_o = None, None
        p_above = calibrator.prob_above(forecast, value,
                                        hist_probs=hist_p, hist_outcomes=hist_o)
        if not np.isfinite(p_above):
            return {}
        probs[t["key"]] = float(p_above if t["direction"] == "gt" else 1.0 - p_above)
    return probs


def compute_threshold_probs(samples: np.ndarray, thresholds: list[dict]) -> dict:
    probs = {}
    for t in thresholds:
        key = t["key"]
        direction = t["direction"]
        value = t["value"]
        if direction == "gt":
            probs[key] = float(np.mean(samples > value))
        else:
            probs[key] = float(np.mean(samples < value))
    return probs

def format_probability_table(probs: dict, target_label: str) -> str:
    lines = [f"  {target_label} Probabilities:"]
    for key, prob in probs.items():
        label = key.replace("_", " ").upper()
        lines.append(f"    P({label}) = {prob:5.0%}")
    return "\n".join(lines)
