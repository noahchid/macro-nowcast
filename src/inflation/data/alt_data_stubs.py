"""
alt_data_stubs.py — Alternative Data Source Integrations + Stubs
=================================================================
Working implementations for sources with API keys configured.
Stubs with documentation for sources that need subscriptions.
"""

import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from shared.paths import ROOT, DATA_PROC
load_dotenv(ROOT / ".env")


def fetch_eia_gasoline_weekly(lookback_weeks: int = 104) -> pd.DataFrame:
    """
    EIA Weekly Retail Gasoline Prices (LIVE)
    ==========================================
    Source:  U.S. Energy Information Administration
    Series: EMM_EPMR_PTE_NUS_DPG (US regular all formulations, weekly)
    Updated every Monday for the prior week.

    Returns: DataFrame with column [gasoline_retail] ($/gallon), indexed by date.
    """
    api_key = os.getenv("EIA_API_KEY")
    if not api_key:
        raise RuntimeError("EIA_API_KEY not set in .env")

    url = "https://api.eia.gov/v2/petroleum/pri/gnd/data/"
    params = {
        "api_key": api_key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": "EMM_EPMR_PTE_NUS_DPG",
        "sort[0][column]": "period",
        "sort[0][direction]": "desc",
        "length": lookback_weeks,
    }

    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()

    resp = r.json()
    data = resp.get("response", {}).get("data", [])
    if not data:
        print("  WARN: EIA returned no data")
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["period"])
    df["gasoline_retail"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.set_index("date").sort_index()

    return df[["gasoline_retail"]].dropna()


def fetch_gasbuddy_daily() -> pd.DataFrame:
    """
    GasBuddy Daily Gas Prices
    ==========================
    Source:  GasBuddy (crowd-sourced gas price data)
    API:    No public API. Data available via:
            - GasBuddy data licensing (enterprise)
            - Web scraping https://www.gasbuddy.com/charts (fragile)
            - OPIS (Oil Price Information Service) which aggregates GasBuddy

    Data format:
        Daily national average gas price (regular, midgrade, premium, diesel)
        Updated daily by ~10am ET.

    Integration steps:
        1. Contact GasBuddy for data licensing: business@gasbuddy.com
        2. Alternatively, use OPIS via Refinitiv/Bloomberg terminal
        3. Budget: ~$500-2000/month for direct feed
        4. Once you have access, implement a REST client or FTP download

    Usage in nowcast:
        Higher-frequency and more granular than EIA weekly data.
        Useful for intra-week energy nowcast updates.
        Covers regional price variation (state-level data available).

    Returns: DataFrame with columns [regular, midgrade, premium, diesel], indexed by date.
    """
    raise NotImplementedError(
        "GasBuddy requires data licensing. See docstring for details."
    )


def fetch_pricestats_daily() -> pd.DataFrame:
    """
    PriceStats / Billion Prices Project (MIT/State Street)
    ========================================================
    Source:  State Street Global Markets (originally MIT Billion Prices Project)
    API:    https://www.statestreet.com/ideas/pricestats
    Signup: Enterprise subscription via State Street sales team

    Data format:
        Daily online price index by country (US, UK, EU, etc.)
        Covers ~1M online prices scraped daily.
        Available as: daily index level, YoY inflation rate, MoM rate.

    Integration steps:
        1. Contact State Street: pricestats@statestreet.com
        2. Budget: enterprise pricing (~$5K-20K/year)
        3. API provides JSON/CSV with daily observations
        4. Implement REST client with auth token

    Usage in nowcast:
        Direct daily CPI proxy — highly correlated with official CPI.
        Maps primarily to core goods (online retail prices).
        Leads official CPI by 2-4 weeks.
        Best predictor for: apparel, household goods, electronics.

    Returns: DataFrame with columns [pricestats_index, pricestats_yoy], indexed by date.
    """
    raise NotImplementedError(
        "PriceStats requires State Street enterprise subscription. "
        "See docstring for details."
    )


def fetch_credit_card_spending() -> pd.DataFrame:
    """
    Credit Card Spending Aggregates
    ================================
    Sources (pick one):
        - Visa SpendingPulse: visa.com/spendingpulse
        - Second Measure: secondmeasure.com (credit/debit card panel)
        - Earnest Research: earnestresearch.com (transaction data)
        - Affinity Solutions: affinitysolutions.com (free academic access)

    Data format (varies by provider):
        Weekly or daily spending by category:
        - Retail, Restaurants, Travel, Entertainment, Healthcare, etc.
        - Indexed to a base period or as YoY growth rates.

    Integration steps:
        1. Affinity Solutions offers free academic/research access
           → Apply at affinitysolutions.com
        2. Commercial: Second Measure or Earnest ($10K-50K/year)
        3. Free proxy: use the Census MARTS (monthly retail sales)
           or the Federal Reserve Bank of St. Louis Weekly Economic Index

    Usage in nowcast:
        Map spending categories to CPI items:
        - Restaurant spending → food_away_from_home
        - Retail spending → core_goods
        - Travel spending → airfares, lodging
        - Healthcare spending → medical_services
        Leads official CPI by 1-3 weeks.

    Returns: DataFrame with spending category columns, indexed by date.
    """
    raise NotImplementedError(
        "Credit card spending data requires vendor subscription. "
        "See docstring for options including free Affinity Solutions access."
    )
