"""Canonical ROOT path for the entire monorepo."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROC = ROOT / "data" / "processed"
SIGNALS_DIR = ROOT / "signals"
REPORTS_DIR = ROOT / "results" / "reports"
BACKTEST_DIR = ROOT / "results" / "backtest"
