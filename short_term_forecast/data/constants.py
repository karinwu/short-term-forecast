"""
Keywords and constants used across the package.
"""

from enum import Enum
from pathlib import Path


class BusType(str, Enum):
    LOAD = "load"
    GENERATION = "generation"


# Bus name -> Bus Type. The order is the node order of the graph.
BUSES = {
    "load": BusType.LOAD,
    "solar": BusType.GENERATION,
    "wind_onshore": BusType.GENERATION,
    "wind_offshore": BusType.GENERATION,
}

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "de_2019.csv"
CONFIG_DIR = ROOT_DIR / "configs"

# Column names of the data and forecast tables.
TIMESTAMP = "timestamp"
BUS = "bus"
ORIGIN = "origin"
ACTUAL = "actual"
FORECAST = "forecast"
MODEL = "model"

# Quantile Forecasts: the levels every probabilistic model gives, and the
# forecast table column of each (q10 ... q90). A model's point forecast is
# its median, q50.
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
QUANTILES = tuple(f"q{round(level * 100)}" for level in QUANTILE_LEVELS)
MEDIAN = QUANTILE_LEVELS.index(0.5)

# NeuralProphet column names.
DS = "ds"
Y = "y"
