"""Full-quarter replay of the unchanged three-model forecast ("reach-back").

Replays the deployed forecast with the argument construction of
``vintage_replay.run(coefficient_cadence='production_gate', value_policy='asof')``, rebuilt
here because ``run()`` builds it inline (``vintage_replay.py`` is not modified). The only
difference is the grid: ``replay_grid()`` (the forecast's ``gdp_vintages`` dates plus weekly
month-1/2 dates) instead of the original grid, so the error can be read from the first week
of each quarter.

Ruling R13: ``run()`` asserts the Sep-12 baseline's config hash (``gdp_alignment``
manifest), which the deployed config no longer has. This module skips that assert and writes
its own input/source-hash manifest next to the output instead. With the Sep-12 code
(719d3e2) this construction reproduces ``results/backtest/cadence/gdp/predictions.csv`` to
about 1e-12.

Chunks. Quarters are replayed in chunks of ``chunk_quarters``, each cached as
``chunks/<first>_<last>.csv`` with a ``.json`` signature: the input hashes, the chunk's dates
and its warm-up dates. ``run_trajectory`` carries one piece of state across quarters: the
ensemble skill weights learnt from each released quarter's last pre-release forecast
(``released_errors``). Each chunk therefore also replays, for every earlier quarter, that
quarter's last pre-release grid date (``days_to_release > 0``). That date is the one feeding
``released_errors``. The warm-up rows are discarded, and the chunked run equals a single run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gdp.backtest.cadence import ScheduledGDPFits
from gdp.backtest.nowcast_hf_replay import GRID_PATH, replay_grid
from gdp.backtest.nowcast_trajectory import run_trajectory
from gdp.data.advance_gdp import load_advance_gdp, load_advance_release_dates
from gdp.data.transforms import build_bridge_quarterly
from gdp.data.vintage_inputs import GDPVintageInputs
from gdp.models.bridge_model import ComponentConfig
from gdp.nowcast_hf.store import _atomic_write
from shared.paths import ROOT

OUTPUT = ROOT / "results/backtest/gdp_forecast_reach_back"
CONFIG_PATH = ROOT / "src/gdp/config/gdp_components.yaml"
DAILY_PATH = ROOT / "results/backtest/gdp_hf/baseline_config.yaml"
ADVANCE_PATH = ROOT / "results/backtest/release_scorecards/gdp_advance_refreshed.csv"
MONTHLY_PATH = ROOT / "data/processed/gdp_monthly.csv"
QUARTERLY_PATH = ROOT / "data/processed/gdp_quarterly.csv"
INPUT_CACHE = ROOT / "results/backtest/gdp_vintages/input_cache"
N_BOOT = 200  # vintage_replay.run's default
KEYS = ["quarter", "ref_date"]
VALUE_COLUMNS = ["nowcast", "bridge", "factor", "kalman", "ci_lower", "ci_upper"]
# Bump on any change to this module's chunk logic: cached chunks must not be reused.
CHUNK_VERSION = 1


def _input_paths() -> list[Path]:
    """The inputs and forecast-path sources that ``run()`` hashes for production_gate, plus
    the grid and this module."""
    inputs = [GRID_PATH, CONFIG_PATH, DAILY_PATH, ADVANCE_PATH, MONTHLY_PATH, QUARTERLY_PATH,
              *sorted(INPUT_CACHE.glob("*.csv")), *sorted(INPUT_CACHE.glob("*.json"))]
    source = [Path(__file__), ROOT / "src/gdp/backtest/vintage_replay.py",
              ROOT / "src/gdp/backtest/nowcast_trajectory.py", ROOT / "src/gdp/backtest/nowcast_hf_replay.py",
              ROOT / "src/gdp/backtest/hf_training_panel.py", ROOT / "src/gdp/data/vintage_inputs.py",
              ROOT / "src/gdp/data/transforms.py", ROOT / "src/gdp/data/advance_gdp.py",
              *sorted((ROOT / "src/gdp/models").glob("*.py")), ROOT / "src/gdp/nowcast/hf_adjust.py",
              ROOT / "src/gdp/nowcast/daily_engine.py", ROOT / "src/gdp/backtest/cadence.py",
              ROOT / "src/gdp/training.py", ROOT / "src/gdp/quarterly_update.py"]
    return inputs + source


def input_hashes() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in _input_paths()}


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _warmup(grid: pd.DataFrame, before: str) -> pd.DataFrame:
    """Last pre-release date of every quarter before ``before``: the date whose components
    enter run_trajectory's ``released_errors`` (ensemble skill weights)."""
    prior = grid[(grid.quarter < before) & (grid.days_to_release > 0)]
    return prior.sort_values(KEYS).groupby("quarter", as_index=False).tail(1)


class _Forecast:
    """vintage_replay.run's production_gate arguments (lines 73-104), built once."""

    def __init__(self, oos_quarter: str):
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        self.daily_cfg = yaml.safe_load(DAILY_PATH.read_text())
        self.cfg = cfg
        self.configs = {k: ComponentConfig.from_yaml(k, c) for k, c in cfg["components"].items()}
        self.monthly = pd.read_csv(MONTHLY_PATH, index_col="date", parse_dates=True)
        quarterly = pd.read_csv(QUARTERLY_PATH, index_col="date", parse_dates=True)
        start = pd.Period(cfg["meta"]["train_start"], freq="Q").start_time
        self.grid_panel = build_bridge_quarterly(self.monthly).join(quarterly, how="inner").loc[start:]
        self.frames = GDPVintageInputs(config=cfg, daily_config=self.daily_cfg, cache_dir=INPUT_CACHE)
        self.advance = load_advance_gdp(ADVANCE_PATH)
        self.release_dates = load_advance_release_dates(ADVANCE_PATH)
        self.oos_start = str(pd.Period(oos_quarter.replace("-", ""), freq="Q").start_time.date())

    def run(self, reference_grid: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        fits = ScheduledGDPFits(self.frames, cfg)
        return run_trajectory(
            self.grid_panel, self.monthly, pd.DataFrame(), self.configs, cfg["groups"],
            self.advance, self.release_dates, oos_start=self.oos_start, n_boot=N_BOOT,
            exclude_quarters=cfg["meta"]["exclude_quarters"], kalman_config=cfg["meta"]["kalman_dfm"],
            daily_config=self.daily_cfg, snapshot_provider=lambda ref: self.frames.snapshot(ref, value_policy="asof"),
            reference_grid=reference_grid, fit_snapshot_provider=fits)


def _read_chunk(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, float_precision="round_trip")
    except pd.errors.EmptyDataError:  # a chunk with no emitted dates
        return pd.DataFrame()


def run_forecast_reach_back(output=OUTPUT, *, max_quarters=None, chunk_quarters=4,
                            grid: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replay the forecast on ``grid`` (default ``replay_grid()``); write ``predictions.csv``
    and ``manifest.json`` under ``output`` and return the predictions. ``grid`` (columns
    ``quarter, ref_date, days_to_release, actual_advance``) exists for the shared-date test."""
    if chunk_quarters < 1:
        raise ValueError("chunk_quarters must be positive")
    output = Path(output)
    chunk_dir = output / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    if grid is None:
        grid = replay_grid(release_dates=load_advance_release_dates(ADVANCE_PATH),
                           advance=load_advance_gdp(ADVANCE_PATH))
    grid = grid[KEYS + ["days_to_release", "actual_advance"]].copy()
    grid["ref_date"] = pd.to_datetime(grid.ref_date).dt.strftime("%Y-%m-%d")
    all_quarters = sorted(grid.quarter.unique())
    quarters = all_quarters[:max_quarters] if max_quarters is not None else all_quarters
    grid = grid[grid.quarter.isin(quarters)].sort_values(KEYS).reset_index(drop=True)
    if grid.duplicated(KEYS).any():
        raise ValueError("Duplicate grid date")

    hashes = input_hashes()
    inputs_sha = _digest(hashes)
    forecast = _Forecast(quarters[0])
    chunks = [quarters[i:i + chunk_quarters] for i in range(0, len(quarters), chunk_quarters)]
    parts, chunk_log = [], []
    t_all = time.time()
    for n, chunk in enumerate(chunks, 1):
        path = chunk_dir / f"{chunk[0]}_{chunk[-1]}.csv"
        dates = grid[grid.quarter.isin(chunk)][KEYS]
        warm = _warmup(grid, chunk[0])[KEYS]
        signature = {"version": CHUNK_VERSION, "inputs_sha256": inputs_sha, "oos_quarter": quarters[0],
                     "n_boot": N_BOOT, "dates": dates.values.tolist(), "warmup": warm.values.tolist()}
        sig_path = path.with_suffix(".json")
        t0 = time.time()
        cached = (path.exists() and sig_path.exists()
                  and json.loads(sig_path.read_text()) == json.loads(json.dumps(signature)))
        if not cached:
            reference = pd.concat([warm, dates]).sort_values(KEYS)
            result = forecast.run(reference)
            if not result.empty:
                result["ref_date"] = pd.to_datetime(result.ref_date).dt.strftime("%Y-%m-%d")
                result = result[result.quarter.isin(chunk)]
            _atomic_write(path, result.to_csv(index=False).encode())
            _atomic_write(sig_path, json.dumps(signature, indent=1).encode())
        part = _read_chunk(path)
        parts.append(part)
        chunk_log.append({"chunk": path.name, "cached": bool(cached), "rows": len(part),
                          "warmup_dates": len(warm), "seconds": round(time.time() - t0, 1)})
        print(f"chunk {n}/{len(chunks)} {chunk[0]}..{chunk[-1]}: {'cached' if cached else 'computed'}, "
              f"{len(part)} rows, {len(warm)} warm-up dates, {time.time() - t0:.1f}s "
              f"(total {time.time() - t_all:.0f}s)", flush=True)

    parts = [p for p in parts if not p.empty]
    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=KEYS + ["days_to_release", "actual_advance"] + VALUE_COLUMNS)
    if result.duplicated(KEYS).any():
        raise ValueError("Duplicate replay date")
    # Same alignment as vintage_replay.run: grid labels, trajectory values.
    aligned = grid.merge(result.drop(columns=["days_to_release", "actual_advance"]), on=KEYS,
                         how="left", validate="one_to_one")
    for col in VALUE_COLUMNS:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
    aligned["replay_status"] = np.where(np.isfinite(aligned.nowcast), "emitted",
                                        "missing_forecast_or_insufficient_history")
    if hashes != input_hashes():
        raise RuntimeError("Replay source or input changed during the run")
    aligned.to_csv(output / "predictions.csv", index=False)
    manifest = {"purpose": "Forecast full-quarter replay (reach-back): vintage_replay production_gate "
                           "construction on the extended weekly grid (R13).",
                "value_policy": "asof", "coefficient_cadence": "production_gate", "n_boot": N_BOOT,
                "quarters": len(quarters), "grid_dates": len(grid),
                "emitted": int((aligned.replay_status == "emitted").sum()),
                "chunk_quarters": chunk_quarters, "chunks": chunk_log,
                "unloaded_input_series": dict(forecast.frames.errors),
                "sha256": hashes,
                "predictions_sha256": hashlib.sha256((output / "predictions.csv").read_bytes()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return aligned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--max-quarters", type=int)
    parser.add_argument("--chunk-quarters", type=int, default=4)
    args = parser.parse_args()
    t = time.time()
    out = run_forecast_reach_back(args.output, max_quarters=args.max_quarters, chunk_quarters=args.chunk_quarters)
    print(f"{len(out)} rows, {int((out.replay_status == 'emitted').sum())} emitted, {time.time() - t:.0f}s", flush=True)
