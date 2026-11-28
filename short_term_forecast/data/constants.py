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

# NeuralProphet column names.
DS = "ds"
Y = "y"
