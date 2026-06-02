"""probability.py — Labor Market Threshold Probabilities"""
import numpy as np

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
