"""
bea_fetcher.py — BEA NIPA API Fetcher
=======================================
Fetches quarterly GDP data by component from the BEA API.
Used for model fitting targets and evaluation.

Register for API key at: https://apps.bea.gov/API/signup/
"""

import os
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv

from shared.paths import ROOT
BEA_BASE_URL = "https://apps.bea.gov/api/data/"


def _get_api_key() -> str:
    load_dotenv(ROOT / ".env")
    key = os.getenv("BEA_API_KEY", "")
    if not key:
        raise ValueError(
            "BEA_API_KEY not set. Register at https://apps.bea.gov/API/signup/ "
            "and add BEA_API_KEY to your .env file."
        )
    return key


def _quarter_to_date(qstr: str) -> pd.Timestamp:
    """Convert '2024Q1' to pd.Timestamp('2024-01-01')."""
    year = int(qstr[:4])
    quarter = int(qstr[5])
    month = (quarter - 1) * 3 + 1
    return pd.Timestamp(year=year, month=month, day=1)


def parse_line_descriptions(data_rows: list) -> dict:
    """Map LineNumber (int) -> LineDescription from a BEA NIPA API response."""
    descriptions = {}
    for row in data_rows:
        line = str(row.get("LineNumber", "")).strip()
        desc = str(row.get("LineDescription", "")).strip()
        if line and desc and line.isdigit():
            descriptions.setdefault(int(line), desc)
    return descriptions


def parse_nipa_response(data_rows: list) -> pd.DataFrame:
    """
    Parse BEA NIPA API response data into a DataFrame.
    Rows are quarters, columns are line_N for each NIPA line number.
    """
    records = {}
    for row in data_rows:
        period = row.get("TimePeriod", "")
        line = row.get("LineNumber", "")
        value_str = row.get("DataValue", "")

        if not period or not line:
            continue

        value_str = str(value_str).replace(",", "").strip()
        try:
            value = float(value_str)
        except ValueError:
            continue

        date = _quarter_to_date(period)
        col = f"line_{line}"

        if date not in records:
            records[date] = {}
        records[date][col] = value

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "date"
    df = df.sort_index()
    return df


def compute_component_growth(
    levels_df: pd.DataFrame,
    line_number: int,
) -> pd.Series:
    """Compute QoQ SAAR growth for a given NIPA line number."""
    col = f"line_{line_number}"
    if col not in levels_df.columns:
        return pd.Series(dtype=float)

    from gdp.data.transforms import compute_qoq_saar
    return compute_qoq_saar(levels_df[col])


def fetch_nipa_table(
    table_name: str = "T10101",
    frequency: str = "Q",
    year_range: str = "2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026",
    return_descriptions: bool = False,
):
    """
    Fetch a NIPA table from the BEA API.

    Returns a DataFrame of line_N columns, or a (DataFrame, {line: description})
    tuple when return_descriptions=True.
    """
    api_key = _get_api_key()

    params = {
        "UserID": api_key,
        "method": "GetData",
        "DataSetName": "NIPA",
        "TableName": table_name,
        "Frequency": frequency,
        "Year": year_range,
        "ResultFormat": "JSON",
    }

    session = requests.Session()
    session.headers.update({
        "User-Agent": "macro-nowcast/0.1 (GDP nowcast research; GitHub Actions)"
    })
    retries = Retry(
        total=3, connect=3, read=3, backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    resp = session.get(BEA_BASE_URL, params=params, timeout=45)
    resp.raise_for_status()

    result = resp.json()
    data = result.get("BEAAPI", {}).get("Results", {}).get("Data", [])

    if not data:
        raise ValueError(f"No data returned from BEA for table {table_name}")

    df = parse_nipa_response(data)
    if return_descriptions:
        return df, parse_line_descriptions(data)
    return df


def validate_line_mapping(components: dict, descriptions_by_table: dict) -> None:
    """
    Assert that each component's configured bea_line matches the BEA API's
    LineDescription for that line. Fails loudly if BEA ever re-numbers a table,
    instead of silently fetching the wrong series.
    """
    errors = []
    for key, comp in components.items():
        table = comp.get("bea_table")
        line = comp.get("bea_line")
        expected = comp.get("bea_line_description")
        if not expected or table not in descriptions_by_table:
            continue
        actual = descriptions_by_table[table].get(line, "")
        if actual.strip().lower() != expected.strip().lower():
            errors.append(
                f"  {key}: {table} line {line} is '{actual}' "
                f"(expected '{expected}')"
            )
    if errors:
        raise ValueError(
            "BEA NIPA line mapping mismatch — table layout may have changed:\n"
            + "\n".join(errors)
        )


def validate_component_identity(
    df: pd.DataFrame,
    config: dict,
    max_mae: float = 1.0,
) -> float:
    """
    Check that the weighted component identity approximately reproduces
    headline GDP growth (ex-COVID), i.e. that components are mapped to the
    series their names claim.

    Growth-rate components contribute weight * growth; contribution-unit
    components (inventories, net exports) enter additively in pp.
    Raises ValueError if ex-COVID MAE exceeds max_mae (in pp).
    Returns the ex-COVID MAE.
    """
    components = config.get("components", {})
    exclude = [pd.Timestamp(q) for q in
               config.get("meta", {}).get("exclude_quarters", [])]

    recon = pd.Series(0.0, index=df.index)
    for key, comp in components.items():
        col = f"{key}_growth"
        if col not in df.columns:
            raise ValueError(f"Identity check: missing component column {col}")
        if comp.get("units") == "contribution":
            recon = recon + df[col]
        else:
            recon = recon + comp.get("weight", 0.0) * df[col]

    err = (recon - df["gdp_growth"]).abs().dropna()
    err = err[~err.index.isin(exclude)]
    mae = float(err.mean())
    if mae > max_mae:
        raise ValueError(
            f"GDP component identity check failed: ex-COVID MAE {mae:.2f}pp "
            f"exceeds {max_mae:.2f}pp — component line mapping is likely wrong."
        )
    return mae


def fetch_gdp_components(config: dict) -> pd.DataFrame:
    """
    Fetch quarterly GDP component growth rates from BEA.

    Each component's bea_table/bea_line comes from the config:
    T10101 (percent change, QoQ SAAR) for growth-rate components, and
    T10102 (contributions to GDP growth, in pp) for net exports and
    inventories, where percent change is meaningless.

    Validates LineDescription against the config and checks that the
    weighted component identity reproduces headline GDP growth.
    """
    components = config.get("components", {})
    tables_needed = sorted({comp.get("bea_table", "T10101")
                            for comp in components.values()} | {"T10101"})

    tables, descriptions = {}, {}
    for tbl in tables_needed:
        tables[tbl], descriptions[tbl] = fetch_nipa_table(
            tbl, return_descriptions=True)

    # Fail loudly if BEA line numbering no longer matches the config
    validate_line_mapping(components, descriptions)

    growth_data = {}
    for key, comp in components.items():
        line = comp.get("bea_line")
        table = comp.get("bea_table", "T10101")
        if line is None or table not in tables:
            continue
        col = f"line_{line}"
        if col in tables[table].columns:
            growth_data[f"{key}_growth"] = tables[table][col]

    # Headline GDP growth from T10101 line 1
    if "line_1" in tables["T10101"].columns:
        growth_data["gdp_growth"] = tables["T10101"]["line_1"]

    df = pd.DataFrame(growth_data)
    df.index.name = "date"

    # Sanity check: components must approximately reconstruct headline growth
    mae = validate_component_identity(df, config)
    print(f"  component identity check OK (ex-COVID MAE {mae:.2f}pp)")
    return df


def save_quarterly_gdp(df: pd.DataFrame, path: Path = None) -> Path:
    if path is None:
        path = ROOT / "data" / "processed" / "gdp_quarterly.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
