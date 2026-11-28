"""
Download and load the hourly German load and renewable generation of 2019,
from Open Power System Data (OPSD), licensed CC-BY 4.0.

https://data.open-power-system-data.org/time_series/2020-10-06
"""

from pathlib import Path

import pandas as pd

import short_term_forecast.data.constants as c

OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
OPSD_TIMESTAMP = "utc_timestamp"
# OPSD column -> Bus.
OPSD_COLUMNS = {
    "DE_load_actual_entsoe_transparency": "load",
    "DE_solar_generation_actual": "solar",
    "DE_wind_onshore_generation_actual": "wind_onshore",
    "DE_wind_offshore_generation_actual": "wind_offshore",
}
YEAR = "2019"


def extract(source: str | Path = OPSD_URL) -> pd.DataFrame:
    """
    Read the OPSD 60-minute time series and keep the German Buses of 2019.

    Args:
        source: URL or local path of ``time_series_60min_singleindex.csv``.

    Returns:
        Hourly MW per Bus, one column per Bus, indexed by UTC timestamp.
    """
    raw = pd.read_csv(
        source,
        usecols=[OPSD_TIMESTAMP, *OPSD_COLUMNS],
        parse_dates=[OPSD_TIMESTAMP],
        index_col=OPSD_TIMESTAMP,
    )
    buses = raw.loc[YEAR].rename(columns=OPSD_COLUMNS)[list(c.BUSES)]
    buses.index = buses.index.tz_localize(None).rename(c.TIMESTAMP)
    expected = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 23:00", freq="h")
    if not buses.index.equals(expected) or buses.isna().any().any():
        raise ValueError("OPSD data has gaps for the German Buses of 2019")
    return buses.round().astype(int)


def download(source: str | Path = OPSD_URL, path: Path = c.DATA_FILE) -> Path:
    """
    Extract the German Buses of 2019 from OPSD and write them to ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    extract(source).to_csv(path)
    return path


def load_buses(path: Path = c.DATA_FILE) -> pd.DataFrame:
    """
    Load the hourly MW per Bus written by ``download``.

    Returns:
        One column per Bus in graph order, indexed by UTC timestamp with an
        hourly frequency.
    """
    buses = pd.read_csv(path, parse_dates=[c.TIMESTAMP], index_col=c.TIMESTAMP)
    return buses[list(c.BUSES)].asfreq("h").astype(float)
