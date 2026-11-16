"""Publish the nowcast as its own signal file and a daily history row.

``signals/gdp_nowcast.json`` is separate from the forecast's ``signals/gdp.json``, which this
module never touches. ``ci_lower``/``ci_upper`` are the 90% range (R1); with no range they are
NaN, which ``MacroSignal.to_json`` writes as null (the health check accepts null bounds).

``components.rows`` carries, per row: ``value``, ``kind_used`` (``main`` or the R11
``ar_only`` fallback), ``features`` (each regressor's value used today, the AR term
included), ``coefs`` (the coefficients of the model used), ``inputs_used`` (the configured
inputs among the features) and ``last_obs`` (each input's newest observation date). Any
non-finite number is written as null, so the file is strict JSON.
"""
from __future__ import annotations

import io
import math

import pandas as pd

from gdp.nowcast_hf.compute import NowcastOutput
from shared.paths import DATA_PROC, SIGNALS_DIR
from shared.signal import MacroSignal

SYSTEM = "gdp_nowcast"
SCHEMA_VERSION = "1.0"
HISTORY_PATH = DATA_PROC / "gdp_nowcast_history.csv"


def _period(quarter) -> str:
    q = pd.Timestamp(quarter).to_period("Q")
    return f"{q.year}-Q{q.quarter}"


def _floats(d: dict) -> dict[str, float | None]:
    out = {}
    for k, v in d.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        out[str(k)] = f if math.isfinite(f) else None
    return out


def _row(r) -> dict:
    value = float(r.value)
    return {"value": value if math.isfinite(value) else None, "kind_used": r.kind_used,
            "features": _floats(r.features), "coefs": _floats(r.coefs),
            "inputs_used": [str(n) for n in r.inputs_used],
            "last_obs": {str(k): str(v) for k, v in r.last_obs.items()}}


def to_signal(output: NowcastOutput) -> MacroSignal:
    lo, hi = output.ci if output.ci is not None else (math.nan, math.nan)
    components = {
        "rows": {k: _row(r) for k, r in output.rows.items()},
        "headline_status": output.headline.status,
        "missing": list(output.headline.missing),
        "stale_sources": dict(output.stale_sources),
    }
    return MacroSignal(
        schema_version=SCHEMA_VERSION, system=SYSTEM, date=output.date.isoformat(),
        target_period=_period(output.target_quarter),
        point_estimate=float(output.headline.value), ci_lower=float(lo), ci_upper=float(hi),
        components=components)


def _history_row(output: NowcastOutput) -> dict:
    lo, hi = output.ci if output.ci is not None else (math.nan, math.nan)
    row = {"date": output.date.isoformat(), "target_quarter": _period(output.target_quarter),
           "nowcast": output.headline.value, "ci_lower": lo, "ci_upper": hi,
           "status": output.headline.status, "missing": ";".join(output.headline.missing)}
    row.update({k: r.value for k, r in output.rows.items()})
    return row


def publish(output: NowcastOutput, *, signals_dir=SIGNALS_DIR, history=HISTORY_PATH) -> MacroSignal:
    """Save the signal and append (or replace, for a same-day rerun) the history row."""
    from pathlib import Path

    from gdp.nowcast_hf.store import atomic_write

    signal = to_signal(output)
    atomic_write(Path(signals_dir) / f"{SYSTEM}.json", signal.to_json().encode())

    history = Path(history)
    new = pd.DataFrame([_history_row(output)])
    if history.exists():
        old = pd.read_csv(history, dtype={"date": str, "missing": str}, keep_default_na=False,
                          na_values=[""])
        old = old[old["date"] != new.at[0, "date"]]
        new = pd.concat([old, new], ignore_index=True)
    new["missing"] = new["missing"].fillna("")
    new = new.sort_values("date", kind="stable").reset_index(drop=True)
    buf = io.StringIO()
    new.to_csv(buf, index=False)
    atomic_write(history, buf.getvalue().encode())
    return signal
