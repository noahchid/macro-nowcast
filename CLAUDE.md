# Macro Nowcast

Unified daily macro nowcaster: labor market (claims, unemployment, NFP) + CPI inflation.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # Add API keys

# Daily nowcast (uses cached data)
python src/runner/daily.py --no-fetch

# Monthly refit (fetches fresh FRED data)
python src/runner/monthly.py

# Tests
python -m pytest tests/ -v
```

## Architecture

- `src/shared/` — Signal schema, ridge regression, FRED fetcher, model I/O
- `src/labor/` — Claims, unemployment, NFP (bridge + ensemble models)
- `src/inflation/` — CPI item models, aggregator, daily nowcast engine
- `src/runner/` — Unified daily and monthly entry points
- Each system exposes `interface.py` with `daily_nowcast()` and `monthly_refit()`

## Related

- `../gdp` — GDP nowcaster (future integration)
