"""Shared test fixtures for labor forecaster tests."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def weekly_claims_data():
    dates = pd.date_range("2008-01-03", "2025-12-25", freq="W-THU")
    rng = np.random.default_rng(42)
    n = len(dates)
    icsa = 220000 + np.cumsum(rng.normal(0, 5000, n))
    covid_idx = (dates >= "2020-03-15") & (dates <= "2020-06-01")
    icsa[covid_idx] = 3000000 + rng.normal(0, 500000, sum(covid_idx))
    icsa = np.clip(icsa, 150000, 7000000)
    ccsa = icsa * 5 + rng.normal(0, 50000, n)
    return pd.DataFrame({"icsa": icsa, "ccsa": ccsa}, index=dates)


@pytest.fixture
def monthly_labor_data():
    dates = pd.date_range("2005-01-01", "2025-12-01", freq="MS")
    rng = np.random.default_rng(42)
    n = len(dates)
    unemployment = 5.0 + np.cumsum(rng.normal(0, 0.1, n))
    unemployment = np.clip(unemployment, 3.0, 15.0)
    payems = 140000 + np.cumsum(rng.normal(150, 50, n))
    nfp = pd.Series(payems).diff(1).values
    icsa_monthly_avg = 220 + rng.normal(0, 20, n) + (unemployment - 5.0) * 30
    ccsa_monthly_avg = icsa_monthly_avg * 5
    jolts_layoffs = 1800 + rng.normal(0, 100, n)
    jolts_quits = 3500 + rng.normal(0, 200, n)
    jolts_hires = 5500 + rng.normal(0, 300, n)
    ism_employment = 50 + rng.normal(0, 3, n)
    consumer_sentiment = 70 + rng.normal(0, 10, n)
    temp_help = 2800 + rng.normal(0, 100, n)
    avg_weekly_hours = 34.5 + rng.normal(0, 0.3, n)
    return pd.DataFrame({
        "unemployment": unemployment, "nfp": nfp,
        "icsa_monthly_avg": icsa_monthly_avg, "ccsa_monthly_avg": ccsa_monthly_avg,
        "jolts_layoffs": jolts_layoffs, "jolts_quits": jolts_quits,
        "jolts_hires": jolts_hires, "ism_employment": ism_employment,
        "ism_mfg_employment": ism_employment + rng.normal(0, 1, n),
        "ism_svc_employment": ism_employment + rng.normal(0, 1, n),
        "consumer_sentiment": consumer_sentiment,
        "temp_help": temp_help, "avg_weekly_hours": avg_weekly_hours,
    }, index=dates)
