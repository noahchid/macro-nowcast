"""
walkforward_used_mv_v2.py — Walk-forward gate for the used-vehicles rebuild.

Evaluates THREE models side by side on the identical month set, all fed from
the fixed-pipeline inflation_monthly.csv (which now contains manheim_yoy):

  - AR(1) fallback:  cpi_used_mv_yoy ~ const + cpi_used_mv_yoy.shift(1)
  - Legacy v1:       univariate OLS on manheim_yoy lag 2
  - Rebuilt v2:      read dynamically from cpi_items.yaml's `used_vehicles_v2`
                     item via build_item_configs (used_vehicles_model_version=v2).
                     Currently a multivariate model: manheim_yoy lag 2 + AR(1)
                     lag 1. Reading from config keeps this script from drifting
                     out of sync with the YAML.

Expanding-window walk-forward; reporting window 2023-04 -> 2026-04. For each
month, every model is refit on data <= train_end and produces a 1-step nowcast.
NaN-excluded months apply uniformly: any month whose actual cpi_used_mv_yoy is
missing OR whose forecast is unavailable for ANY of the three models is dropped
from every model's MAE and from the both-halves split — so the three are always
compared on the identical month set.

Gates:
  - Primary gate:     rebuilt v2 OOS MAE < AR(1)-fallback OOS MAE by a
                      meaningful margin.
  - Consistency gate: v2 beats the fallback on BOTH halves separately
                      (2023-04->2024-12 and 2025-01->2026-04), >=12 valid
                      months per half.
  - Verdict:          SHIP v2 only if both gates pass; else DO NOT SHIP.

Writes:
  - results/backtest/used_mv_v2_walkforward.csv  (per-month results)
  - results/backtest/used_mv_v2_summary.txt      (baselines, gates, verdict)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shared.paths import ROOT
sys.path.insert(0, str(ROOT / "src"))

from inflation.models.model_registry import build_item_configs, load_config  # noqa: E402
from inflation.models.item_model import ItemModel  # noqa: E402

TARGET = "cpi_used_mv_yoy"
PREDICTOR = "manheim_yoy"
REPORT_START = "2023-04-01"
REPORT_END = "2026-04-01"
TRAIN_START = "2010-01-01"

H1_START, H1_END = "2023-04-01", "2024-12-01"
H2_START, H2_END = "2025-01-01", "2026-04-01"

LEGACY_LAG = 2   # legacy v1 manheim lag
MIN_TRAIN = 24   # minimum training rows to fit
MIN_HALF_MONTHS = 12

# Primary-gate margin: v2 MAE must be below fallback MAE by at least this many pp.
PRIMARY_MARGIN_PP = 0.10


def _fit_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Univariate OLS with intercept. Returns (intercept, slope)."""
    X = np.column_stack([np.ones_like(x), x])
    coefs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coefs[0]), float(coefs[1])


def predict_univariate(macro: pd.DataFrame, predictor: str, lag: int,
                       train_end: pd.Timestamp, target_date: pd.Timestamp) -> float:
    """Refit a univariate OLS (target ~ const + predictor.shift(lag)) on data
    up to train_end and produce a 1-step-ahead nowcast for target_date.

    The AR(1) fallback is just the univariate case with predictor == TARGET
    and lag == 1.
    """
    feat = macro[predictor].shift(lag)
    df = pd.DataFrame({"x": feat, "y": macro[TARGET]}).dropna()
    tr = df.loc[TRAIN_START:train_end]
    if len(tr) < MIN_TRAIN:
        return np.nan
    src = target_date - pd.DateOffset(months=lag)
    if src not in macro.index or pd.isna(macro.loc[src, predictor]):
        return np.nan
    b0, b1 = _fit_ols(tr["x"].values, tr["y"].values)
    return b0 + b1 * float(macro.loc[src, predictor])


def load_v2_config():
    """Load the `used_vehicles_v2` ItemConfig dynamically from cpi_items.yaml.

    build_item_configs maps a `_v2` item under its base key when
    meta['{base}_model_version'] == 'v2'; we force that flag here so this
    script always reflects whatever the YAML currently specifies for v2
    (multivariate manheim_yoy lag2 + AR(1) lag1 as of this writing).
    """
    config = load_config()
    config.setdefault("meta", {})["used_vehicles_model_version"] = "v2"
    item_configs = build_item_configs(config)
    cfg = item_configs["used_vehicles"]
    desc = ", ".join(
        f"{p.get('name')} lag{p.get('lag')}" for p in cfg.predictors
    )
    return cfg, f"{cfg.model_type}: {desc}"


def predict_v2(v2_cfg, macro: pd.DataFrame, train_end: pd.Timestamp,
               target_date: pd.Timestamp) -> float:
    """Refit the config-driven v2 ItemModel on data up to train_end and
    produce a 1-step-ahead nowcast for target_date."""
    model = ItemModel(v2_cfg)
    train_slice = macro.loc[TRAIN_START:train_end]
    if len(train_slice) < MIN_TRAIN:
        return np.nan
    ok = model.fit(macro, str(train_end.date()))
    if not ok:
        return np.nan
    fc = model.forecast_one(macro, target_date)
    return float(fc) if fc is not None and not pd.isna(fc) else np.nan


def main():
    v2_cfg, v2_desc = load_v2_config()
    print(f"v2 model (from cpi_items.yaml used_vehicles_v2): {v2_desc}\n")

    macro = pd.read_csv(
        ROOT / "data/processed/inflation_monthly.csv",
        index_col="date",
        parse_dates=True,
    )

    months = pd.date_range(REPORT_START, REPORT_END, freq="MS")
    rows = []
    for m in months:
        train_end = m - pd.DateOffset(months=1)
        actual = (
            float(macro.loc[m, TARGET])
            if m in macro.index and not pd.isna(macro.loc[m, TARGET])
            else np.nan
        )
        fallback_fc = predict_univariate(macro, TARGET, 1, train_end, m)
        v1_fc = predict_univariate(macro, PREDICTOR, LEGACY_LAG, train_end, m)
        v2_fc = predict_v2(v2_cfg, macro, train_end, m)
        rows.append({
            "date": m,
            "actual": actual,
            "fallback_fc": fallback_fc,
            "v1_fc": v1_fc,
            "v2_fc": v2_fc,
            "fallback_err": fallback_fc - actual if not np.isnan(actual) else np.nan,
            "v1_err": v1_fc - actual if not np.isnan(actual) else np.nan,
            "v2_err": v2_fc - actual if not np.isnan(actual) else np.nan,
        })

    df = pd.DataFrame(rows).set_index("date")
    out_csv = ROOT / "results/backtest/used_mv_v2_walkforward.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv)

    # NaN-excluded months apply UNIFORMLY: keep months where the actual and all
    # three forecasts are present, so all models share the identical month set.
    valid = df.dropna(subset=["actual", "fallback_fc", "v1_fc", "v2_fc"])

    fallback_mae = valid["fallback_err"].abs().mean()
    v1_mae = valid["v1_err"].abs().mean()
    v2_mae = valid["v2_err"].abs().mean()

    # Primary gate: rebuilt v2 beats the AR(1) fallback by a meaningful margin.
    primary_margin = fallback_mae - v2_mae
    crit_primary = primary_margin >= PRIMARY_MARGIN_PP

    # Consistency gate: v2 beats the fallback on BOTH halves separately.
    h1 = valid.loc[H1_START:H1_END]
    h2 = valid.loc[H2_START:H2_END]
    h1_n, h2_n = len(h1), len(h2)
    h1_evaluable = h1_n >= MIN_HALF_MONTHS
    h2_evaluable = h2_n >= MIN_HALF_MONTHS

    h1_fallback_mae = h1["fallback_err"].abs().mean() if h1_n else np.nan
    h1_v2_mae = h1["v2_err"].abs().mean() if h1_n else np.nan
    h2_fallback_mae = h2["fallback_err"].abs().mean() if h2_n else np.nan
    h2_v2_mae = h2["v2_err"].abs().mean() if h2_n else np.nan

    h1_pass = h1_evaluable and h1_v2_mae < h1_fallback_mae
    h2_pass = h2_evaluable and h2_v2_mae < h2_fallback_mae
    consistency_evaluable = h1_evaluable and h2_evaluable
    crit_consistency = h1_pass and h2_pass

    verdict = "SHIP v2" if (crit_primary and crit_consistency) else "DO NOT SHIP"

    def _fmt(v):
        return f"{v:.3f}pp" if not pd.isna(v) else "n/a"

    h1_line = (
        f"  H1 2023-04->2024-12 ({h1_n} mo): fallback {_fmt(h1_fallback_mae)} | "
        f"v2 {_fmt(h1_v2_mae)} -> "
        + ("not-evaluable (<12 mo)" if not h1_evaluable
           else ("v2 beats fallback" if h1_pass else "v2 does NOT beat fallback"))
    )
    h2_line = (
        f"  H2 2025-01->2026-04 ({h2_n} mo): fallback {_fmt(h2_fallback_mae)} | "
        f"v2 {_fmt(h2_v2_mae)} -> "
        + ("not-evaluable (<12 mo)" if not h2_evaluable
           else ("v2 beats fallback" if h2_pass else "v2 does NOT beat fallback"))
    )

    summary = (
        "Used Vehicles v2 Walk-Forward Gate Summary\n"
        "==========================================\n"
        f"Reporting window: {REPORT_START} -> {REPORT_END}  "
        f"({len(valid)} valid months, NaN-excluded)\n"
        f"Models compared on the identical month set.\n\n"
        f"v2 model (read dynamically from cpi_items.yaml used_vehicles_v2):\n"
        f"  {v2_desc}\n"
        "  Manheim adds leading-indicator signal on top of AR(1) persistence "
        "rather than\n"
        "  substituting for it.\n\n"
        "OOS MAE (full reporting window):\n"
        f"  AR(1) fallback:        {_fmt(fallback_mae)}\n"
        f"  Legacy v1 (Manheim lag {LEGACY_LAG}): {_fmt(v1_mae)}\n"
        f"  Rebuilt v2:            {_fmt(v2_mae)}\n\n"
        "Primary gate — rebuilt v2 beats the AR(1) fallback by a meaningful margin:\n"
        f"  margin (fallback MAE - v2 MAE): {primary_margin:+.3f}pp  "
        f"(need >= {PRIMARY_MARGIN_PP:.2f}pp)\n"
        f"  -> {'PASS' if crit_primary else 'FAIL'}\n\n"
        "Consistency gate — v2 beats the fallback on BOTH halves separately "
        "(>=12 mo/half):\n"
        f"{h1_line}\n"
        f"{h2_line}\n"
        f"  -> {'PASS' if crit_consistency else ('NOT-EVALUABLE' if not consistency_evaluable else 'FAIL')}\n\n"
        f"VERDICT: {verdict}\n"
        + ("  (used_vehicles_model_version stays v1 — the v2 model flag is gated.\n"
           "   The Task 1-3 pipeline fixes ship regardless.)\n"
           if verdict == "DO NOT SHIP" else
           "  (gates passed — eligible to flip used_vehicles_model_version to v2 "
           "after shadow.)\n")
    )

    out_txt = ROOT / "results/backtest/used_mv_v2_summary.txt"
    out_txt.write_text(summary)
    print(summary)
    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_txt}")


if __name__ == "__main__":
    main()
