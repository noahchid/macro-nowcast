"""Pre-registered input gate for the nowcast's weekly/daily inputs, and the results doc.

Gate rule (``RULE_VERSION`` 1). It was fixed in the plan before any replay was scored; the
thresholds below are that rule verbatim and must never be tuned to the results.

* Scope: the weekly/daily groups ``GATED_GROUPS``. Owner-kept groups are never gated.
* Data: for each group, every row it feeds, the base replay ("with", all inputs) against the
  replay with the group disabled ("without"). Paired dates from 2016-Q1, COVID quarters
  2020-Q1..Q3 excluded, pre-release dates only (``days_to_release > 0``, as
  ``vintage_replay.score_comparison``). Row error is |row - first release|. MAE is
  quarter-balanced: averaged within each quarter, then across quarters (also within a bucket).
* Keep the group only if, in every row it feeds (ruling R14),
  (a) the overall MAE improves by >= 2%, or the MAE over ``46_75d`` + ``over75d`` by >= 5%, and
  (b) no horizon bucket gets worse by more than 5%;
  and every feature of the group keeps the same coefficient sign in >= 70% of the quarterly
  refits in which it was estimated (base run). A feature never estimated (dropped by R8 in
  every refit) carries no coefficient and is listed, not tested.
* A group none of whose features was estimated in any refit is "not evaluated" (its
  counterfactual equals the base run) and dropped (ruling R12, for a store without DTS
  history; with DTS history the group is scored like any other, ruling R17).
* Boundaries are inclusive as written ("by >= 2%", "worse by > 5%", ">= 70%"), with an
  ``EPS`` float tolerance so an exact 2% is not lost to rounding.

``evaluate_gate`` returns ``{group: {keep, reason, rule_version, metrics}}``; ``write_gate``
writes it to ``fit.GATE_PATH``, which ``config.enabled_inputs`` honours and whose sha
change makes ``fit.ensure_bundle`` refit.

``write_results_doc`` writes ``docs/GDP_NOWCAST.md``. "The forecast" there is the Task 12
reach-back (ruling R13): the deployed forecast replayed release-causally on the same grid.
``write_backtest_table`` writes ``attribution.BACKTEST_PATH``, the email's footer line 3 figures
(``backtest_table``): per horizon bucket, the gated nowcast's and the forecast's quarter-balanced
MAE against the advance print on the doc's headline paired dates, with all of 2020 left out.
``gated_replay`` builds the nowcast as deployed after the gate: each row from the replay with
that row's dropped group disabled. That is exact because a group only moves the rows it feeds
(each row is fitted on its own inputs); ``gated_replay`` checks it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.backtest.nowcast_hf_replay import GATEABLE_GROUPS
from gdp.backtest.nowcast_hf_replay import OUTPUT as REPLAY_OUTPUT
from gdp.backtest.nowcast_hf_replay import suffix
from gdp.nowcast_hf.attribution import BACKTEST_PATH
from gdp.nowcast_hf.config import OWNER_KEPT_GROUPS, NowcastConfig, load_nowcast_config
from gdp.nowcast_hf.fit import GATE_PATH
from gdp.nowcast_hf.headline import headline
from gdp.nowcast_hf.range import BUCKETS, RANGE_PATH, coverage_by_bucket, fit_range_table, write_range_table
from shared.paths import ROOT

GATED_GROUPS = GATEABLE_GROUPS
REACH_BACK_PATH = ROOT / "results/backtest/gdp_forecast_reach_back/predictions.csv"
DOC_PATH = ROOT / "docs/GDP_NOWCAST.md"
# How the nowcast runs day to day; static text, appended to the generated doc.
OPERATIONS_SECTION = """## Operations

**Daily path** (`src/runner/daily.py`, `_run_gdp_nowcast`, right after the forecast's `_run_gdp`):

1. `compute_nowcast` refreshes the five sources (DTS, EIA, TSA, Census advance, the new FRED inputs), each in its own try, within one 240 s budget (`compute.REFRESH_BUDGET_S`); a source not started in time is "skipped: refresh budget spent". A source that fails, is skipped or falls behind is used as it stands and marked `(stale)` on the card. With a FRED API key an API failure is that series' error (no keyless retry); the keyless ALFRED path, for no key, is capped at 250 requests.
2. It predicts every row from the stored bundle (`data/processed/gdp_nowcast_models.pkl`) and sums the headline. A row that cannot be predicted is `n/a`, and the headline is `partial`; it is never rescaled.
3. `attribution.safe_attribute` diffs today's state against yesterday's. `build_view` adds today's forecast value and blend (footer line 2) and footer line 3 from `src/gdp/config/gdp_nowcast_backtest.json`.
4. The GDP result gains `nowcast` and `nowcast_view`, and the card renders Layout A. On any failure the run adds the notice `GDP nowcast unavailable today` and the card is the forecast card, unchanged; the run never fails because of the nowcast.
5. Writes happen only on a fetching run dated today: `signals/gdp_nowcast.json`, `data/processed/gdp_nowcast_history.csv`, `data/processed/gdp_nowcast_attribution_state.json`, and the source refreshes into `data/processed/gdp_nowcast/series/` and `snapshots/`. `--no-fetch`, or a past `--date`, writes nothing.

**Refit path** (`src/runner/refit.py`, `_refit_gdp_nowcast`, after the GDP refit, in its own try; a failure is logged and never fails the refit):

1. Cold start: a DTS or Census advance backfill, for a source whose store file is absent. This is normally a no-op, because the series CSVs are committed. Without `pdftotext` the Census history comes from ALFRED alone (reference months after 2017-11), with a logged note.
2. The first-release target cache (`data/processed/gdp_nowcast/target_cache/`, the seven component series) is seeded from the forecast's committed `results/backtest/gdp_vintages/input_cache` and re-fetched from ALFRED within a 180 s budget (`fit.TARGET_REFRESH_BUDGET_S`). A failed or skipped series keeps its old copy. The forecast's cache is never written.
3. `fit.ensure_bundle(today)` refits only when the nowcast config, the gate file, the range file or `train_end` changes, or on `--force`.

`--no-refresh` skips steps 1 and 2.

**Files**

| Path | What | Persisted by |
| --- | --- | --- |
| `src/gdp/config/gdp_nowcast.yaml` | rows, inputs, weights | git |
| `src/gdp/config/gdp_nowcast_gate.json`, `gdp_nowcast_range.json`, `gdp_nowcast_backtest.json` | gate decisions, 90% range table, footer line 3 figures | git (written by the report below) |
| `data/processed/gdp_nowcast/series/<source>.csv` | as-published store | git (force-added) and the actions cache |
| `data/processed/gdp_nowcast/target_cache/` | first-release target series | git (force-added) and the actions cache |
| `data/processed/gdp_nowcast_history.csv`, `gdp_nowcast_attribution_state.json` | daily history, yesterday's state | git (force-added) and the actions cache |
| `data/processed/gdp_nowcast/snapshots/` | raw source payloads (each saved before parsing; pruned after 400 days) | the actions cache only |
| `data/processed/gdp_nowcast/input_cache/` | ALFRED vintage cache for the new FRED inputs (also read by the backtest) | the actions cache only |
| `data/processed/gdp_nowcast_models.pkl` | fitted bundle | the actions cache (rebuilt by the refit) |
| `signals/gdp_nowcast.json` | MacroSignal `gdp_nowcast` | git (`git add signals/`) |

**Rerunning the backtest and the gate** (from the repo root; each run takes a few minutes on the local caches):

```bash
PYTHONPATH=src python3 -m gdp.backtest.forecast_reach_back      # forecast comparator (Task 12)
PYTHONPATH=src python3 -m gdp.backtest.nowcast_hf_replay        # base replay, all inputs
for g in dts eia_gasoline claims mortgage eia_stocks markets; do
  PYTHONPATH=src python3 -m gdp.backtest.nowcast_hf_replay --disable "$g"   # one counterfactual each
done
PYTHONPATH=src python3 -m gdp.backtest.nowcast_hf_report        # gate, range, backtest JSON, this doc
PYTHONPATH=src python3 -c "from datetime import date; from gdp.nowcast_hf.fit import ensure_bundle; ensure_bundle(date.today(), force=True)"
```

A changed gate, range or config file makes the next refit's `ensure_bundle` refit the bundle anyway; the last line does it now."""

RULE_VERSION = 1
MIN_OVERALL_GAIN = 0.02
MIN_EARLY_GAIN = 0.05
MAX_BUCKET_LOSS = 0.05
MIN_SIGN_SHARE = 0.70
EPS = 1e-9

FIRST_QUARTER = "2016-Q1"
COVID_QUARTERS = ("2020-Q1", "2020-Q2", "2020-Q3")
SENSITIVITY_QUARTER = "2020-Q4"
# Footer line 3 says "(2016–, ex-2020)", so its figures leave out all of 2020 (ruling R15).
EX_2020 = ("2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4")
EARLY_BUCKETS = ("46_75d", "over75d")
KEYS = ["quarter", "ref_date"]
HISTORY_NAME = {"dts": "DTS"}
COVERAGE_PLACEHOLDER = "<!-- 90% range coverage: filled by write_results_doc(coverage=...) -->"
# Economic prior for each gated feature's coefficient, used only by the doc's caveats.
EXPECTED_SIGN = {
    ("pce_goods", "eia_gasoline_supplied"): 1,
    ("pce_services", "initial_claims"): -1,
    ("nonres_fixed_investment", "financial_conditions"): -1,
    ("nonres_fixed_investment", "credit_spread"): -1,
    ("residential_investment", "mortgage_30y"): -1,
    # Weak prior: the stock change tracks stockbuilding, the row is its change (contribution).
    ("inventories", "eia_crude_stocks"): 1,
    ("inventories", "eia_total_stocks"): 1,
    ("net_exports", "dollar_index"): -1,
    # Federal pay and defense purchases are part of government consumption; Medicaid is a transfer.
    ("government", "dts_federal_salaries"): 1,
    ("government", "dts_defense"): 1,
}


# --------------------------------------------------------------------------- scoring helpers


def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ref_date"] = pd.to_datetime(out["ref_date"]).dt.strftime("%Y-%m-%d")
    if "ar_only_rows" in out:
        out["ar_only_rows"] = out["ar_only_rows"].fillna("").astype(str)
    return out


def bucket_of(days: pd.Series) -> pd.Series:
    """Horizon bucket label per ``days_to_release`` (None on or after release day)."""
    out = pd.Series(None, index=days.index, dtype=object)
    for label, lo, hi in BUCKETS:
        out[days.between(lo, hi)] = label
    return out


def scored(frame: pd.DataFrame, exclude=()) -> pd.Series:
    """2016-Q1 onward, COVID quarters (and ``exclude``) out, pre-release dates only."""
    q = frame["quarter"].astype(str)
    return (q >= FIRST_QUARTER) & ~q.isin(COVID_QUARTERS + tuple(exclude)) & (frame["days_to_release"] > 0)


def qb_mae(abs_err: pd.Series, quarter: pd.Series) -> float:
    """Quarter-balanced MAE: mean within each quarter, then across quarters."""
    if len(abs_err) == 0:
        return float("nan")
    return float(abs_err.groupby(quarter.values).mean().mean())


def _gain(mae_with: float, mae_without: float) -> float:
    return 1.0 - mae_with / mae_without if mae_without > 0 else float("nan")


def _round(obj):
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- gate


def group_features(cfg: NowcastConfig, group: str) -> dict[str, list[str]]:
    """{row: [enabled input names of ``group``]} for every row the group feeds."""
    out: dict[str, list[str]] = {}
    for key, row in cfg.rows.items():
        names = [i.name for i in row.inputs if i.group == group and i.enabled]
        if names:
            out[key] = names
    return out


def sign_stability(coefs: pd.DataFrame, row: str, features: list[str]) -> dict:
    """{feature: {refits, positive_share, same_sign_share, sign}} over the refits in which
    the feature was estimated (``refits == 0``: never estimated)."""
    out = {}
    sub = coefs[(coefs["row"] == row) & np.isfinite(pd.to_numeric(coefs["coef"], errors="coerce"))]
    for f in features:
        c = sub.loc[sub["feature"] == f, "coef"].astype(float)
        n, pos, neg = len(c), int((c > 0).sum()), int((c < 0).sum())
        out[f] = {"refits": n,
                  "positive_share": pos / n if n else float("nan"),
                  "same_sign_share": max(pos, neg) / n if n else float("nan"),
                  "sign": ("+" if pos >= neg else "-") if n else None}
    return out


def row_comparison(base: pd.DataFrame, without: pd.DataFrame, row: str, exclude=()) -> dict:
    """With-vs-without errors of one row on paired scored dates, overall/early/by bucket."""
    col, act = f"{row}_value", f"{row}_actual"
    m = base[KEYS + ["days_to_release", col, act]].merge(
        without[KEYS + [col]], on=KEYS, suffixes=("", "_without"), validate="one_to_one")
    m = m[scored(m, exclude) & np.isfinite(m[col]) & np.isfinite(m[f"{col}_without"]) & np.isfinite(m[act])]
    e_with, e_without = (m[col] - m[act]).abs(), (m[f"{col}_without"] - m[act]).abs()
    bucket = bucket_of(m["days_to_release"])

    def part(mask) -> dict:
        w, wo = qb_mae(e_with[mask], m.loc[mask, "quarter"]), qb_mae(e_without[mask], m.loc[mask, "quarter"])
        return {"n": int(mask.sum()), "mae_with": w, "mae_without": wo, "gain": _gain(w, wo)}

    overall = part(pd.Series(True, index=m.index))
    early = part(bucket.isin(EARLY_BUCKETS))
    buckets = {label: part(bucket == label) for label, _, _ in BUCKETS}
    worst = min((b["gain"] for b in buckets.values() if b["n"]), default=float("nan"))
    return {"paired_dates": overall["n"], "paired_quarters": int(m["quarter"].nunique()),
            "mae_with": overall["mae_with"], "mae_without": overall["mae_without"], "gain": overall["gain"],
            "early": early, "buckets": buckets, "worst_bucket_gain": worst,
            "pass_a": bool(overall["gain"] >= MIN_OVERALL_GAIN - EPS or early["gain"] >= MIN_EARLY_GAIN - EPS),
            "pass_b_buckets": bool(overall["n"] > 0 and all(
                b["gain"] >= -MAX_BUCKET_LOSS - EPS for b in buckets.values() if b["n"]))}


def _pct(x, digits: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.{digits}%}"


def _reason(rows: dict, signs: dict, keep: bool) -> str:
    fails, notes = [], []
    for row, m in rows.items():
        if not m["pass_a"]:
            fails.append(f"(a) {row}: overall {_pct(m['gain'])} < +2% and 46d+ {_pct(m['early']['gain'])} < +5%")
        if not m["pass_b_buckets"]:
            bad = [f"{b} {_pct(v['gain'])}" for b, v in m["buckets"].items()
                   if v["n"] and not v["gain"] >= -MAX_BUCKET_LOSS - EPS]
            fails.append(f"(b) {row}: bucket worse than -5% ({', '.join(bad)})")
        notes.append(f"{row} overall {_pct(m['gain'])}, 46d+ {_pct(m['early']['gain'])}, "
                     f"worst bucket {_pct(m['worst_bucket_gain'])}")
    for row, feats in signs.items():
        for f, s in feats.items():
            if s["refits"] and not s["same_sign_share"] >= MIN_SIGN_SHARE - EPS:
                fails.append(f"(b) sign {f} ({row}) {s['same_sign_share']:.0%} < 70%")
    if keep:
        return "kept: (a) and (b) hold in every row (" + "; ".join(notes) + ")"
    return "dropped: " + "; ".join(fails)


def evaluate_gate(replays: dict[frozenset, pd.DataFrame], *, coefs: pd.DataFrame,
                  cfg: NowcastConfig | None = None, groups=GATED_GROUPS, exclude_quarters=()) -> dict:
    """Apply the pre-registered rule (module docstring) to each of ``groups``.

    ``replays[frozenset()]`` is the base run, ``replays[frozenset({g})]`` the run with ``g``
    disabled; ``coefs`` the base run's per-refit coefficients. ``exclude_quarters`` exists
    only for the doc's sensitivity line; the gate file always uses the rule as written.
    """
    cfg = cfg or load_nowcast_config()
    bad = sorted({*groups, *(g for k in replays for g in k)} - set(GATED_GROUPS))
    if bad:
        raise ValueError(f"not gateable groups: {bad} (owner-kept: {sorted(OWNER_KEPT_GROUPS)})")
    base = _keyed(replays[frozenset()])
    gate = {}
    for group in groups:
        key = frozenset({group})
        if key not in replays:
            raise ValueError(f"no replay with {group} disabled")
        feeds = group_features(cfg, group)
        signs = {row: sign_stability(coefs, row, feats) for row, feats in feeds.items()}
        if not any(s["refits"] for feats in signs.values() for s in feats.values()):
            gate[group] = {"keep": False, "reason": f"not evaluated: no {HISTORY_NAME.get(group, group)} history",
                           "rule_version": RULE_VERSION, "metrics": _round({"rows": {}, "signs": signs})}
            continue
        without = _keyed(replays[key])
        rows = {row: row_comparison(base, without, row, exclude_quarters) for row in feeds}
        signs_ok = all(s["same_sign_share"] >= MIN_SIGN_SHARE - EPS
                       for feats in signs.values() for s in feats.values() if s["refits"])
        keep = all(m["pass_a"] and m["pass_b_buckets"] for m in rows.values()) and signs_ok
        gate[group] = {"keep": bool(keep), "reason": _reason(rows, signs, keep), "rule_version": RULE_VERSION,
                       "metrics": _round({"rows": rows, "signs": signs, "signs_ok": signs_ok})}
    return gate


def write_gate(gate: dict, path: Path = GATE_PATH) -> Path:
    """Deterministic JSON (no timestamps), so an unchanged result keeps the same sha."""
    path = Path(path)
    path.write_text(json.dumps(_round(gate), indent=2, sort_keys=True) + "\n")
    return path


# --------------------------------------------------------------------------- gated replay


def gated_replay(replays: dict[frozenset, pd.DataFrame], gate: dict, cfg: NowcastConfig) -> pd.DataFrame:
    """The base replay with each dropped group's rows taken from that group's counterfactual,
    and the headline recomputed from the rows (``headline``, never rescaled)."""
    base = _keyed(replays[frozenset()]).reset_index(drop=True)
    out = base.copy()
    fallback = [set(filter(None, s.split(";"))) for s in out["ar_only_rows"]]
    fed_by: dict[str, list[str]] = {}
    for group, entry in gate.items():
        if group not in OWNER_KEPT_GROUPS and entry.get("keep") is False:
            for row in group_features(cfg, group):
                fed_by.setdefault(row, []).append(group)
    shared = {row: groups for row, groups in fed_by.items() if len(groups) > 1}
    if shared:
        raise ValueError("a row fed by more than one dropped group cannot be assembled from "
                         f"single-group replays: {shared}")
    for group, entry in gate.items():
        if group in OWNER_KEPT_GROUPS or entry.get("keep") is not False:
            continue
        alt = _keyed(replays[frozenset({group})]).set_index(KEYS).reindex(pd.MultiIndex.from_frame(out[KEYS]))
        if alt["status"].isna().any():
            raise ValueError(f"{group} counterfactual lacks some base dates")
        alt = alt.reset_index(drop=True)
        fed = set(group_features(cfg, group))
        for row in cfg.rows:
            col = f"{row}_value"
            if row in fed:
                out[col] = alt[col].to_numpy()
            elif not np.allclose(alt[col], base[col], rtol=0, atol=1e-9, equal_nan=True):
                raise ValueError(f"{group} counterfactual moved {row}, a row it does not feed")
        alt_fb = [set(filter(None, s.split(";"))) for s in alt["ar_only_rows"]]
        fallback = [(f - fed) | (a & fed) for f, a in zip(fallback, alt_fb)]
    heads = [headline({r: rec[f"{r}_value"] for r in cfg.rows}, cfg) for rec in out.to_dict("records")]
    out["nowcast"] = [h.value for h in heads]
    out["status"] = [h.status for h in heads]
    out["missing"] = [";".join(h.missing) for h in heads]
    out["ar_only_rows"] = [";".join(r for r in cfg.rows if r in f) for f in fallback]
    return out


def forecast_frame(forecast: pd.DataFrame, rows) -> pd.DataFrame:
    """Reach-back predictions with ``<row>_forecast`` from its ``component_forecasts`` JSON
    (the deployed bridge's component forecasts, after its HF adjustment)."""
    out = _keyed(forecast)
    comps = out["component_forecasts"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
    for row in rows:
        out[f"{row}_forecast"] = comps.map(lambda d, r=row: d.get(r)).astype(float)
    return out


# --------------------------------------------------------------------------- email backtest table


def backtest_table(replays: dict[frozenset, pd.DataFrame], gate: dict, forecast: pd.DataFrame,
                   cfg: NowcastConfig) -> dict:
    """Footer line 3's figures: per bucket, the gated nowcast's and the forecast's quarter-balanced
    MAE vs the advance print and the paired-date count, on the doc headline's paired dates
    (``_headline_frame``: release day out) with all of 2020 excluded (ruling R15)."""
    h = _headline_frame(gated_replay(replays, gate, cfg), _keyed(replays[frozenset()]),
                        forecast_frame(forecast, cfg.rows), exclude=EX_2020)
    buckets = {}
    for b, _, _ in BUCKETS:
        m = h[h["bucket"] == b]
        buckets[b] = {"dates": len(m), "quarters": int(m["quarter"].nunique()),
                      "nowcast_mae": qb_mae(m["e_nowcast"], m["quarter"]),
                      "forecast_mae": qb_mae(m["e_forecast"], m["quarter"])}
    return {
        "first_quarter": FIRST_QUARTER,
        "excluded_quarters": list(EX_2020),
        "scoring": "quarter-balanced MAE vs the advance print, pp; release-day dates excluded; "
                   "nowcast = gated replay, forecast = reach-back, same paired dates",
        "buckets": buckets,
    }


def write_backtest_table(table: dict, path: Path = BACKTEST_PATH) -> Path:
    """Deterministic JSON (no timestamps), as ``write_gate``."""
    path = Path(path)
    path.write_text(json.dumps(_round(table), indent=2, sort_keys=True) + "\n")
    return path


# --------------------------------------------------------------------------- doc helpers


def _table(headers: list[str], rows: list[list], right_from: int = 1) -> str:
    align = ["---" if i < right_from else "---:" for i in range(len(headers))]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _f(x, digits: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _mae_rows(frame: pd.DataFrame, errors: dict[str, pd.Series], groups: pd.Series,
              order: list[str]) -> list[list]:
    """Rows of ``label | dates | quarters | MAE per error column`` per group label, then All."""
    out = []
    for label in order + ["All"]:
        mask = pd.Series(True, index=frame.index) if label == "All" else groups == label
        if not mask.any():
            continue
        out.append([label if label != "All" else "**All**", int(mask.sum()), int(frame.loc[mask, "quarter"].nunique()),
                    *[_f(qb_mae(e[mask], frame.loc[mask, "quarter"])) for e in errors.values()]])
    return out


def _headline_frame(gated: pd.DataFrame, base: pd.DataFrame, fc: pd.DataFrame, exclude=()) -> pd.DataFrame:
    m = gated[KEYS + ["days_to_release", "actual_advance", "nowcast"]].merge(
        base[KEYS + ["nowcast"]].rename(columns={"nowcast": "nowcast_all"}), on=KEYS, validate="one_to_one")
    m = m.merge(fc[KEYS + ["nowcast", "actual_advance"]].rename(
        columns={"nowcast": "forecast", "actual_advance": "actual_fc"}), on=KEYS, validate="one_to_one")
    both = np.isfinite(m["actual_advance"]) & np.isfinite(m["actual_fc"])
    if not np.allclose(m.loc[both, "actual_advance"], m.loc[both, "actual_fc"], atol=1e-9):
        raise ValueError("nowcast and forecast replays disagree on the advance value")
    ok = (scored(m, exclude) & np.isfinite(m["nowcast"]) & np.isfinite(m["nowcast_all"])
          & np.isfinite(m["forecast"]) & np.isfinite(m["actual_advance"]))
    m = m[ok].copy()
    m["bucket"] = bucket_of(m["days_to_release"])
    for c in ("nowcast", "nowcast_all", "forecast"):
        m[f"e_{c}"] = (m[c] - m["actual_advance"]).abs()
    return m


def _phase(frame: pd.DataFrame) -> pd.Series:
    """Data phase from the reference date's month within the target quarter."""
    ref = pd.to_datetime(frame["ref_date"])
    start = frame["quarter"].map(lambda q: pd.Period(q.replace("-", ""), "Q").start_time)
    months = (ref.dt.year - start.dt.year) * 12 + ref.dt.month - start.dt.month
    labels = {0: "Before month-1 data (month 1)", 1: "After month-1 data (month 2)",
              2: "After month-2 data (month 3)"}
    return months.map(lambda k: labels[max(k, 0)] if k < 3 else "After month-3 data (after quarter end)")


PHASES = ["Before month-1 data (month 1)", "After month-1 data (month 2)", "After month-2 data (month 3)",
          "After month-3 data (after quarter end)"]
WINDOWS = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75), (76, 90), (91, 105), (106, 10**6)]


def _window(days: pd.Series) -> pd.Series:
    out = pd.Series(None, index=days.index, dtype=object)
    for lo, hi in WINDOWS:
        out[days.between(lo, hi)] = f"{lo}–{hi}d" if hi < 10**6 else f">{lo - 1}d"
    return out


def spearman_falls(maes: list[float]) -> float:
    """Spearman of bucket MAE vs bucket order (1 = 1_7d ... 5 = over75d); +1 means the
    error falls steadily toward the release."""
    s = pd.Series(maes, dtype=float)
    if s.isna().any() or s.nunique() < 2:
        return float("nan")
    return float(s.rank().corr(pd.Series(range(1, len(s) + 1), dtype=float).rank()))


def direction_on_news(frame: pd.DataFrame, col: str) -> tuple[float, int]:
    """Share of date-to-date changes in ``col`` (same quarter, consecutive scored dates)
    whose sign matches the move still needed to reach the advance value, and their count."""
    hits = total = 0
    for _, g in frame.sort_values("ref_date").groupby("quarter"):
        x, a = g[col].to_numpy(), g["actual_advance"].to_numpy()
        change, needed = np.diff(x), a[1:] - x[:-1]
        nz = (change != 0) & (needed != 0)
        hits += int((np.sign(change[nz]) == np.sign(needed[nz])).sum())
        total += int(nz.sum())
    return (hits / total if total else float("nan")), total


# --------------------------------------------------------------------------- doc


def _headline_section(gated, base, fc) -> list[str]:
    order = [b for b, _, _ in BUCKETS]
    h = _headline_frame(gated, base, fc)
    errs = {"Forecast": h["e_forecast"], "Nowcast": h["e_nowcast"], "Nowcast, all inputs": h["e_nowcast_all"]}
    rows = _mae_rows(h, errs, h["bucket"], order)
    for r in rows:  # the difference of the unrounded MAEs, not of the printed figures
        mask = pd.Series(True, index=h.index) if r[0] == "**All**" else h["bucket"] == r[0]
        r.append(_f(qb_mae(h.loc[mask, "e_nowcast"], h.loc[mask, "quarter"])
                    - qb_mae(h.loc[mask, "e_forecast"], h.loc[mask, "quarter"])))
    s = _headline_frame(gated, base, fc, exclude=(SENSITIVITY_QUARTER,))
    srows = _mae_rows(s, {"Forecast": s["e_forecast"], "Nowcast": s["e_nowcast"],
                          "Nowcast, all inputs": s["e_nowcast_all"]}, s["bucket"], order)
    return [
        "## Headline: nowcast vs forecast",
        "",
        f"MAE against the advance print, pp, on **{len(h)} paired dates** in {h['quarter'].nunique()} quarters "
        f"({h['quarter'].min()}–{h['quarter'].max()}; COVID 2020-Q1..Q3 and release-day dates excluded). "
        "\"Nowcast\" is as deployed after the gate; \"all inputs\" is before the gate. Lower is better. "
        "The gated headline is assembled per row from single-group counterfactual replays (each dropped "
        "group's rows come from the replay with that group disabled), which is exact because each row is "
        "fitted only on its own inputs; the build checks that no group moves a row it does not feed and "
        "that no row is fed by two dropped groups.",
        "",
        _table(["Horizon", "Dates", "Quarters", "Forecast", "Nowcast", "Nowcast, all inputs", "Nowcast − forecast"],
               rows),
        "",
        f"Sensitivity, {SENSITIVITY_QUARTER} also excluded ({len(s)} dates; not used by the gate):",
        "",
        _table(["Horizon", "Dates", "Quarters", "Forecast", "Nowcast", "Nowcast, all inputs"], srows),
        "",
    ]


def _bottom_line(gated, base, fc) -> list[str]:
    h = _headline_frame(gated, base, fc)
    better, worse, tie = [], [], []
    for b, _, _ in BUCKETS:
        mask = h["bucket"] == b
        if not mask.any():
            continue
        d = qb_mae(h.loc[mask, "e_nowcast"], h.loc[mask, "quarter"]) - qb_mae(h.loc[mask, "e_forecast"],
                                                                                h.loc[mask, "quarter"])
        (tie if abs(d) < 0.005 else better if d < 0 else worse).append(f"{b} ({d:+.2f})")
    return [f"**Nowcast vs forecast (MAE difference, pp):** lower in {', '.join(better) or 'no bucket'}; "
            f"higher in {', '.join(worse) or 'no bucket'}" + (f"; level in {', '.join(tie)}." if tie else "."), ""]


def _summary_section(gated, base, fc, table: dict, cfg: NowcastConfig) -> list[str]:
    """The doc's opening framing: in-sample selection with the ungated figures, footer line 3's
    ex-2020 figures, the headline weights, and the archived TSA input."""
    h = _headline_frame(gated, base, fc)
    pairs = []
    for b, _, _ in BUCKETS:
        mask = h["bucket"] == b
        if mask.any():
            pairs.append((b, qb_mae(h.loc[mask, "e_nowcast_all"], h.loc[mask, "quarter"]),
                          qb_mae(h.loc[mask, "e_forecast"], h.loc[mask, "quarter"])))
    worse = [b for b, a, f in pairs if a > f]
    figures = ", ".join(f"{b} {_f(a)} vs {_f(f)}" for b, a, f in pairs)
    if pairs and len(worse) == len(pairs):
        verdict = "the ungated all-inputs nowcast is worse than the forecast at every horizon"
    else:
        verdict = (f"the ungated all-inputs nowcast is worse than the forecast in {', '.join(worse) or 'no bucket'} "
                   f"of {len(pairs)} horizons")
    foot = (table or {}).get("buckets") or {}
    foot_figs = ", ".join(f"{b} {_f(foot[b]['nowcast_mae'], 1)} vs {_f(foot[b]['forecast_mae'], 1)}"
                          for b, _, _ in BUCKETS if b in foot and foot[b].get("dates"))
    weights = ", ".join(f"{k} {v:g}" for k, v in cfg.weights.items())
    total = sum(cfg.weights.values())
    contrib = ", ".join(cfg.contributions)
    tsa = [i for r in cfg.rows.values() for i in r.inputs if i.group == "tsa_archive" and not i.enabled]
    tsa_line = ("- **TSA is archived, not used.** TSA checkpoint throughput is fetched and stored daily "
                "(`data/processed/gdp_nowcast/series/tsa.csv` and raw snapshots) but is disabled in "
                "`gdp_nowcast.yaml` (`enabled: false`), so no row and no figure in this doc uses it. It is to be "
                "scored under the same gate once there are 16+ clean y/y quarters, about 2027Q1 (TODO #54).")
    return [
        f"- **The gated result is selected in-sample.** The gate picked its inputs on the same backtest this doc "
        f"scores, so the gated \"Nowcast\" figures flatter the deployed model. Before selection, {verdict} "
        f"(MAE vs the advance print, all inputs vs forecast, pp: {figures}).",
        f"- **Footer line 3 is ex-all-2020.** The email's backtest line (\"(2016–, ex-2020)\") shows the gated "
        f"nowcast and the forecast with all of 2020 left out (`src/gdp/config/gdp_nowcast_backtest.json`; "
        f"nowcast vs forecast, pp, as the email prints them: {foot_figs or 'n/a'}). The tables below leave out only 2020-Q1..Q3, plus a "
        "2020-Q4 sensitivity table, so their figures differ from the email's.",
        f"- **Headline weights.** The five growth rows are weighted by the forecast config's nominal share "
        f"weights, copied into `gdp_nowcast.yaml` ({weights}); they sum to {total:.2f} because net exports' "
        f"share is negative. The contribution rows ({contrib}) enter as pp at weight 1.0. The headline is the "
        "plain sum of the weighted rows and is never rescaled.",
        *([tsa_line] if tsa else []),
        "",
    ]


def _gate_section(gate, sens_gate, cfg) -> list[str]:
    rows, reasons = [], []
    for group, entry in gate.items():
        decision = "kept" if entry["keep"] else "dropped"
        mrows = entry["metrics"].get("rows") or {}
        signs = entry["metrics"].get("signs") or {}
        if not mrows:
            for row in group_features(cfg, group):
                rows.append([group, row, decision] + ["—"] * 7)
        for row, m in mrows.items():
            shares = [s["same_sign_share"] for s in signs.get(row, {}).values() if s["refits"]]
            sm = sens_gate.get(group, {}).get("metrics", {}).get("rows", {}).get(row, {})
            rows.append([group, row, decision, m["paired_dates"],
                         f"{_f(m['mae_without'])} → {_f(m['mae_with'])}", _pct(m["gain"]),
                         _pct(m["early"]["gain"]), _pct(m["worst_bucket_gain"]),
                         f"{min(shares):.0%}" if shares else "—", _pct(sm.get("gain"))])
        same = sens_gate.get(group, {}).get("keep", entry["keep"]) == entry["keep"]
        reasons.append([group, decision, entry["reason"], "yes" if same else "**no**"])
    return [
        "## Input gate",
        "",
        "Pre-registered rule (rule_version 1, fixed in the plan before scoring). For each weekly/daily group, "
        "each row it feeds, with vs without the group, paired dates 2016-Q1+, COVID excluded, error vs the "
        "component's first release, quarter-balanced MAE. Keep only if, in every row the group feeds:",
        "",
        "- **(a)** overall MAE improves ≥ 2%, **or** MAE over 46_75d + over75d improves ≥ 5%; and",
        "- **(b)** no horizon bucket is > 5% worse, and every feature of the group has the same "
        "coefficient sign in ≥ 70% of its quarterly refits.",
        "",
        "Gain = 1 − MAE with / MAE without (positive = the group helps). Bridge monthly inputs, capex surveys "
        "and advance indicators are kept by owner decision and are not gated.",
        "",
        _table(["Group", "Row", "Decision", "Dates", "MAE without → with", "Overall gain", "46d+ gain",
                "Worst bucket", "Min sign share", "Gain ex-2020-Q4"], rows, right_from=3),
        "",
        _table(["Group", "Decision", "Rule that decided it", "Same decision ex-2020-Q4?"], reasons,
               right_from=4),
        "",
    ]


def _rows_section(gate, replays, gated, fc, cfg) -> list[str]:
    base = _keyed(replays[frozenset()])
    out = ["## Rows", "",
           "MAE against each component's first release, pp, by horizon. \"Bridge\" is the deployed forecast's "
           "component (reach-back `component_forecasts`, after its HF adjustment) on the same dates.", ""]
    order = [b for b, _, _ in BUCKETS]
    for key, spec in cfg.rows.items():
        group = next((g for g in GATED_GROUPS if key in group_features(cfg, g)), None)
        col, act = f"{key}_value", f"{key}_actual"
        m = base[KEYS + ["days_to_release", col, act]].merge(fc[KEYS + [f"{key}_forecast"]], on=KEYS,
                                                             validate="one_to_one")
        heads, errs = ["Horizon", "Dates", "Quarters", "With all inputs"], {}
        if group:
            alt = _keyed(replays[frozenset({group})])[KEYS + [col]].rename(columns={col: "without"})
            m = m.merge(alt, on=KEYS, validate="one_to_one")
            heads.append(f"Without {group}")
        ok = scored(m) & np.isfinite(m[col]) & np.isfinite(m[act]) & np.isfinite(m[f"{key}_forecast"])
        if group:
            ok &= np.isfinite(m["without"])
        m = m[ok]
        errs["with"] = (m[col] - m[act]).abs()
        if group:
            errs["without"] = (m["without"] - m[act]).abs()
        errs["bridge"] = (m[f"{key}_forecast"] - m[act]).abs()
        heads.append("Bridge")
        if group:
            kept = gate.get(group, {}).get("keep")
            note = f"{group} {'kept' if kept else 'dropped'}: deployed = {'with all inputs' if kept else f'without {group}'}"
        else:
            note = "no gated input"
        out += [f"### {spec.label} (`{key}`): {note}", "",
                _table(heads, _mae_rows(m, errs, bucket_of(m["days_to_release"]), order)), ""]
    return out


def _reach_back_section(gated, base, fc) -> list[str]:
    h = _headline_frame(gated, base, fc)
    errs = {"Forecast": h["e_forecast"], "Nowcast": h["e_nowcast"]}
    by_window = _mae_rows(h, errs, _window(h["days_to_release"]),
                          [f"{lo}–{hi}d" if hi < 10**6 else f">{lo - 1}d" for lo, hi in WINDOWS])
    by_phase = _mae_rows(h, errs, _phase(h), PHASES)
    return [
        "## Forecast reach-back",
        "",
        "The forecast replayed over the whole quarter (Task 12): the forecast's original grid plus weekly "
        "dates in months 1–2, so its error is visible from the first week. MAE vs the advance print, pp, "
        "same dates as the headline.",
        "",
        "By days before release:",
        "",
        _table(["Days before release", "Dates", "Quarters", "Forecast", "Nowcast"], by_window),
        "",
        "By data phase (the reference date's month in the quarter; each month's reports land in the first "
        "weeks of the next month, so the phase is approximate):",
        "",
        _table(["Phase", "Dates", "Quarters", "Forecast", "Nowcast"], by_phase),
        "",
    ]


def _criteria_section(gated, base, fc, coverage, range_table=None) -> list[str]:
    h = _headline_frame(gated, base, fc)
    order = [b for b, _, _ in BUCKETS]
    crit = []
    for name, col in (("Nowcast", "nowcast"), ("Forecast", "forecast")):
        maes = [qb_mae(h.loc[h["bucket"] == b, f"e_{col}"], h.loc[h["bucket"] == b, "quarter"]) for b in order]
        rho = spearman_falls(maes)
        share, n = direction_on_news(h, col)
        crit.append([name, _f(rho), " → ".join(_f(x) for x in reversed(maes)), f"{share:.0%} of {n}"])
    out = [
        "## Nowcast criteria",
        "",
        "- **MAE falls with horizon:** Spearman of bucket MAE vs bucket order (1_7d = 1 … over75d = 5); "
        "+1.00 = the error falls steadily toward the release.",
        "- **Direction on news:** share of date-to-date changes (same quarter) whose sign matches the move "
        "still needed to reach the advance print (changes of zero skipped).",
        "",
        _table(["Model", "Spearman", "MAE over75d → 1_7d", "Direction on news"], crit),
        "",
        "### 90% range coverage",
        "",
    ]
    if coverage is None:
        out += [COVERAGE_PLACEHOLDER, "", "_Pending: share of dates whose advance print falls inside "
                "the nowcast's 90% range, by horizon bucket._", ""]
    else:
        rows = [[b, int(coverage[b]["n"]), f"{coverage[b]['coverage']:.0%}"] for b in order if b in coverage]
        out += ["Share of dates whose advance print falls inside the 90% range (target 90%). The range is the "
                "90th percentile of |nowcast − advance print| per horizon bucket, fitted on these same dates "
                "(in-sample), made non-increasing toward the release; a bucket with fewer than 12 dates "
                "borrows the next wider one.", "",
                _table(["Horizon", "Dates", "Coverage"], rows), ""]
        if range_table:
            hw = range_table["half_width"]
            out += ["Half-width, pp:", "",
                    _table(["Horizon", "± pp"], [[b, _f(hw[b])] for b in order]), ""]
    return out


def _narrow_margin_notes(gate, sens_gate) -> list[str]:
    """A kept group that cleared (a) by under one percentage point, and what 2020-Q4 does to it."""
    out = []
    for group, entry in gate.items():
        rows = (entry.get("metrics") or {}).get("rows") or {}
        gains = [m["gain"] for m in rows.values()]
        if not entry["keep"] or not rows or any(m["early"]["gain"] >= MIN_EARLY_GAIN for m in rows.values()):
            continue
        margin = min(gains) - MIN_OVERALL_GAIN
        if margin >= 0.01:
            continue
        sens = sens_gate.get(group)
        ex = ""
        if sens is not None:
            sg = [m["gain"] for m in (sens.get("metrics") or {}).get("rows", {}).values()]
            ex = (f" Without {SENSITIVITY_QUARTER} its gain is {_pct(min(sg)) if sg else 'n/a'} and the gate "
                  f"would {'keep' if sens['keep'] else 'drop'} it.")
        out += [f"- **{group} was kept by a narrow margin:** {_pct(min(gains))} overall MAE gain against the "
                f"{MIN_OVERALL_GAIN:.0%} bar (a margin of {margin * 100:.2f} percentage points).{ex}", ""]
    return out


def _dts_caveat(gate) -> str:
    """The DTS bullet: "not evaluated" when no DTS feature was estimated (ruling R12), else what the
    evaluated group used (ruling R17)."""
    entry = gate.get("dts", {})
    reason = entry.get("reason", "not evaluated: no DTS history")
    if not entry or reason.startswith("not evaluated"):
        return ("- **DTS not evaluated.** There is no local DTS history, so the DTS counterfactual equals the "
                f"base run. The gate records \"{reason}\", so the government row runs without daily inputs "
                "until a backtest with DTS history passes the same rule.")
    feats = {f: st for feats in (entry.get("metrics", {}).get("signs") or {}).values() for f, st in feats.items()}
    used = sorted(f for f, st in feats.items() if st["refits"])
    never = sorted(f for f, st in feats.items() if not st["refits"])
    return ("- **DTS is evaluated under the same rule** (ruling R17). Its history is the Fiscal Data API backfilled "
            "from 2005-10-03, as today's values with the next-business-day publication rule (DTS figures are "
            f"treated as unrevised). Estimated in at least one refit: {', '.join(used) or 'none'}"
            + (f"; never estimated (under 16 quarters of history, R8): {', '.join(never)}" if never else "")
            + ". `dts_defense` y/y is blank for any quarter whose year-ago span is on the pre-FY2024 category "
            "(\"Defense Vendor Payments (EFT)\", replaced on 2023-10-02 by the broader \"Dept of Defense (DoD) - "
            "misc\"; `features.YOY_BREAKS`): 2023-Q4..2024-Q3 drop out of the government fit, and in those target "
            "quarters the row carries the previous quarter's value (one quarter) or uses its constant+AR fallback "
            f"(R11). Gate decision: {'kept' if entry.get('keep') else 'dropped'}."
            + ("" if entry.get("keep") else " Whether to use DTS only close to the release, where it helped, is an "
               "owner decision that needs its own pre-registered test (TODO #55)."))


def _caveats_section(gate, gated, base, fc, sens_gate=None) -> list[str]:
    sens_gate = sens_gate or {}
    h = _headline_frame(gated, base, fc)
    q4 = h["quarter"] == SENSITIVITY_QUARTER
    share_q4 = h.loc[q4, "e_nowcast"].sum() / h["e_nowcast"].sum() if len(h) else float("nan")
    per_q = h.groupby("quarter")["e_nowcast"].mean()
    s = _headline_frame(gated, base, fc, exclude=(SENSITIVITY_QUARTER,))
    sens = (f"overall MAE nowcast {_f(qb_mae(h['e_nowcast'], h['quarter']))} → "
            f"{_f(qb_mae(s['e_nowcast'], s['quarter']))}, forecast {_f(qb_mae(h['e_forecast'], h['quarter']))} → "
            f"{_f(qb_mae(s['e_forecast'], s['quarter']))} without it")
    sign_rows, wrong_kept = [], set()
    for group, entry in gate.items():
        for row, feats in (entry["metrics"].get("signs") or {}).items():
            for f, st in feats.items():
                prior = EXPECTED_SIGN.get((row, f))
                if not st["refits"]:
                    status = "never estimated (R8)"
                elif prior is None:
                    status = "no clear prior"
                elif st["same_sign_share"] < MIN_SIGN_SHARE:
                    status = "unstable"
                else:
                    status = "as expected" if (st["sign"] == "+") == (prior > 0) else "**wrong sign, stable**"
                sign_rows.append([f, row, group, status, {1: "+", -1: "−", None: "—"}[prior],
                                  {"+": "+", "-": "−", None: "—"}[st["sign"]],
                                  f"{st['same_sign_share']:.0%}" if st["refits"] else "—", st["refits"]])
                if entry["keep"] and status.startswith("**wrong"):
                    wrong_kept.add(group)
    sc = gated[scored(gated)]
    gov = sc["ar_only_rows"].str.split(";").map(lambda r: "government" in r)
    start = sc["quarter"].map(lambda q: pd.Period(q.replace("-", ""), "Q").start_time)
    into = (pd.to_datetime(sc["ref_date"]) - start).dt.days[gov]
    late = sorted(sc.loc[gov & ((pd.to_datetime(sc["ref_date"]) - start).dt.days > 28), "quarter"].unique())
    return [
        "## Caveats",
        "",
        "- **Which forecast.** \"The forecast\" everywhere is the Task 12 reach-back, "
        "`results/backtest/gdp_forecast_reach_back/predictions.csv`: today's deployed forecast replayed "
        "release-causally on the same grid as the nowcast (ruling R13). `results/backtest/gdp_vintages/"
        "predictions.csv` is older forecast code on a different refit cadence and supplies only the grid dates.",
        _dts_caveat(gate),
        f"- **2020-Q4 dominates mean errors.** The plan's COVID exclusion covers 2020-Q1..Q3 only. 2020-Q4 is "
        f"{share_q4:.0%} of the nowcast's total absolute headline error over {int(q4.sum())} of {len(h)} dates "
        f"(its mean error {_f(per_q.get(SENSITIVITY_QUARTER, np.nan))} pp vs a median quarter's "
        f"{_f(per_q.median())} pp); {sens}. The gate uses the pre-registered window only; the ex-2020-Q4 "
        "columns above are a sensitivity check.",
        "- **Coefficient signs.** Stable is not the same as sensible. Gated features, base run, share of "
        "quarterly refits with the majority sign:",
        "",
        _table(["Feature", "Row", "Group", "Status", "Expected", "Majority", "Share", "Refits"], sign_rows,
               right_from=4),
        "",
        *([f"  The gate tests sign stability, not economic sign: {', '.join(sorted(wrong_kept))} "
           f"{'is' if len(wrong_kept) == 1 else 'are'} kept although its coefficients run against the prior.",
           ""] if wrong_kept else []),
        *(["  For EIA stocks the prior is weak: the stock change tracks stockbuilding, while the row is the "
           "change in stockbuilding.", ""] if "eia_stocks" in wrong_kept else []),
        *_narrow_margin_notes(gate, sens_gate),
        "- **The gate is selected in-sample.** The gate chose its inputs on the same backtest sample this doc "
        "scores, so the gated \"Nowcast\" MAE is selected in-sample and flatters the deployed model; the "
        "\"all inputs\" column is the unselected figure.",
        f"- **Government early in the quarter.** On {int(gov.sum())} of {len(sc)} scored dates "
        f"({gov.mean():.0%}) the government row used its constant+AR fallback (R11): median "
        f"{_f(into.median(), 0)} days into the quarter, {int((into <= 28).sum())} of them within 28 days. Its "
        "federal-expenditures input is quarterly and arrives with the previous quarter's GDP release"
        + (f"; the longer spells ({', '.join(late)}) are quarters where that release came late." if late else "."),
        "- **EIA history is treated as unrevised.** The weekly EIA files carry today's values; revisions to "
        "past weeks are not replayed.",
        "- **Early training targets.** Before 2013, ALFRED lacks first releases for some components (consumer "
        "goods, inventories, net exports); their training targets there are the first archived vintage.",
        "- **Scoring.** MAE is quarter-balanced (mean within each quarter, then across quarters), so it differs "
        "slightly from a plain mean over dates. Release-day dates (0 days to release) are not scored.",
        "",
    ]


def write_results_doc(gate: dict, replays: dict[frozenset, pd.DataFrame], forecast: pd.DataFrame, *,
                      cfg: NowcastConfig | None = None, coverage: dict | None = None,
                      range_table: dict | None = None, sensitivity_gate: dict | None = None, path: Path = DOC_PATH) -> Path:
    """Write the results doc. ``forecast`` is the reach-back predictions; ``coverage``
    (``{bucket: {"n", "coverage"}}``, with its ``range_table``) fills the 90% range section, else it stays a
    marked placeholder. ``sensitivity_gate`` is ``evaluate_gate`` with 2020-Q4 excluded."""
    cfg = cfg or load_nowcast_config()
    gated = gated_replay(replays, gate, cfg)
    base = _keyed(replays[frozenset()])
    fc = forecast_frame(forecast, cfg.rows)
    kept = [g for g, e in gate.items() if e["keep"]]
    dropped = [g for g, e in gate.items() if not e["keep"]]
    lines = [
        "# GDP nowcast: weekly/daily data results",
        "",
        "Generated by `python3 -m gdp.backtest.nowcast_hf_report` from the release-causal replays "
        "(`results/backtest/gdp_nowcast/`, Task 11) and the forecast reach-back "
        "(`results/backtest/gdp_forecast_reach_back/predictions.csv`, Task 12). Gate file: "
        "`src/gdp/config/gdp_nowcast_gate.json`.",
        "",
        f"**Gate result:** kept {', '.join(kept) or 'none'}; dropped {', '.join(dropped) or 'none'}.",
        "",
    ]
    lines += _bottom_line(gated, base, fc)
    lines += _summary_section(gated, base, fc, backtest_table(replays, gate, forecast, cfg), cfg)
    lines += _headline_section(gated, base, fc)
    lines += _gate_section(gate, sensitivity_gate or {}, cfg)
    lines += _rows_section(gate, replays, gated, fc, cfg)
    lines += _reach_back_section(gated, base, fc)
    lines += _criteria_section(gated, base, fc, coverage, range_table)
    lines += _caveats_section(gate, gated, base, fc, sensitivity_gate)
    lines += OPERATIONS_SECTION.splitlines()  # the caveats end with a blank line
    path = Path(path)
    path.write_text("\n".join(lines).rstrip() + "\n")
    return path


# --------------------------------------------------------------------------- run


def load_replays(output: Path = REPLAY_OUTPUT, groups=GATED_GROUPS) -> dict[frozenset, pd.DataFrame]:
    out = {frozenset(): pd.read_csv(Path(output) / "predictions.csv")}
    for g in groups:
        out[frozenset({g})] = pd.read_csv(Path(output) / f"predictions{suffix({g})}.csv")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replays", type=Path, default=REPLAY_OUTPUT)
    parser.add_argument("--forecast", type=Path, default=REACH_BACK_PATH)
    parser.add_argument("--gate", type=Path, default=GATE_PATH)
    parser.add_argument("--doc", type=Path, default=DOC_PATH)
    parser.add_argument("--range", type=Path, default=RANGE_PATH)
    parser.add_argument("--backtest", type=Path, default=BACKTEST_PATH)
    args = parser.parse_args(argv)
    cfg = load_nowcast_config()
    replays = load_replays(args.replays)
    coefs = pd.read_csv(Path(args.replays) / "coefs.csv")
    gate = evaluate_gate(replays, coefs=coefs, cfg=cfg)
    sensitivity = evaluate_gate(replays, coefs=coefs, cfg=cfg, exclude_quarters=(SENSITIVITY_QUARTER,))
    write_gate(gate, args.gate)
    gated = gated_replay(replays, gate, cfg)
    table = fit_range_table(gated)
    write_range_table(table, args.range)
    forecast = pd.read_csv(args.forecast)
    write_backtest_table(backtest_table(replays, gate, forecast, cfg), args.backtest)
    write_results_doc(gate, replays, forecast, cfg=cfg, sensitivity_gate=sensitivity,
                      coverage=coverage_by_bucket(gated, table), range_table=table, path=args.doc)
    print(json.dumps({g: {"keep": e["keep"], "reason": e["reason"]} for g, e in gate.items()}, indent=1))


if __name__ == "__main__":
    main()
