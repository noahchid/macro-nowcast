# Macro Nowcast

A daily nowcasting system for the US economy. Every weekday morning, after the
8:30 ET release window, GitHub Actions refreshes the data, refits what is due,
and produces calibrated estimates for three areas:

- **Labor market:** a regime signal plus forecasts of initial claims, the
  unemployment rate and nonfarm payrolls.
- **Inflation:** a bottom-up CPI nowcast built from 17 items, for headline and core.
- **GDP:** quarter-on-quarter SAAR growth from an ensemble of bridge, factor and
  Kalman-filter dynamic factor models, plus a second "data so far" nowcast that
  uses weekly and daily inputs.

A Fed decision monitor sits on top. It is in research status, and its
methodology and limits are written up in [`docs/FED_MONITOR.md`](docs/FED_MONITOR.md).

## Outputs

- `signals/*.json`: one machine-readable signal per target (`labor`,
  `labor_claims`, `labor_unemployment`, `labor_payrolls`, `inflation_headline`,
  `inflation_core`, `gdp`, `gdp_nowcast`), committed by each daily run. Each holds
  a point estimate, a 90% interval and threshold probabilities.
- A combined daily report (text and HTML), sent by email.

## How it is validated

Intervals and probabilities are calibrated out of sample: split-conformal
intervals and isotonic probability layers fitted on walk-forward errors
(`src/shared/calibration.py`). Each system has a gate that has to pass before
calibration changes ship. The evidence is in `docs/`. Good starting points:

- [`docs/PROBABILITY_CALIBRATION_EVIDENCE.md`](docs/PROBABILITY_CALIBRATION_EVIDENCE.md)
- [`docs/GDP_NOWCAST.md`](docs/GDP_NOWCAST.md) and [`docs/GDP_CALIBRATION_EVIDENCE.md`](docs/GDP_CALIBRATION_EVIDENCE.md)
- [`docs/RELEASE_VINTAGE_SCORECARDS.md`](docs/RELEASE_VINTAGE_SCORECARDS.md)
- [`docs/OPERATIONS.md`](docs/OPERATIONS.md) covers production behavior, storage and recovery.

Each daily GDP and labor forecast leaves a receipt in `forecast_archive/records/`.
The receipt holds the signal, when it was issued, and hashes of the code, inputs
and models behind it.

## Running it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
cp .env.example .env               # add FRED_API_KEY, EIA_API_KEY, BEA_API_KEY

python src/runner/refit.py          # fetch data and fit every system
python src/runner/daily.py          # produce today's nowcast and report
PYTHONPATH=src python -m pytest tests -q
```

API keys are free from [FRED](https://fred.stlouisfed.org/docs/api/api_key.html),
[EIA](https://www.eia.gov/opendata/) and [BEA](https://apps.bea.gov/API/signup/).

## Data sources

Most inputs are US government statistics, fetched at run time from FRED/ALFRED,
BEA, BLS, the Census Bureau, EIA, the Treasury's Daily Treasury Statement and TSA.

A few inputs are owned by third parties and are **not** in this repository:
the Manheim Used Vehicle Value Index (Cox Automotive), the Zillow Observed Rent
Index, and FRED series published under third-party copyright (ICE BofA bond
indices, the Nasdaq Composite, S&P CoreLogic Case-Shiller, University of
Michigan consumer sentiment, Cboe VIX). Production reads them from a private
data repo (`scripts/private_data_paths.txt` lists them). Without them:

- the models still run, and inflation's used-vehicle item falls back to its
  autoregressive model;
- backtests that need the copyrighted FRED series fetch them from ALFRED with
  your own key, or skip.

The 30-year mortgage rate comes from Freddie Mac's Primary Mortgage Market Survey.

## Disclaimer

This is a research project. Its estimates are statistical forecasts with
documented error rates. They are not investment advice and come with no
guarantee of accuracy.

## License

MIT; see [LICENSE](LICENSE). It covers the code and outputs in this repository.
The third-party data the pipeline reads is not here and keeps its own terms.
