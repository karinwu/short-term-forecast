"""
The shared evaluation every model is scored with, so that the Model
Comparison is like for like. See docs/adr/0001-model-comparison-protocol.md.

Each model makes a 24-hour forecast from every midnight (UTC) of an
evaluation period, using only data before that midnight. Forecasts are scored
with MAE and RMSE per Bus, over all Buses, and on Net Load.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import short_term_forecast.data.constants as c

HORIZON = 24  # hours per forecast
LOOKBACK = 168  # hours of history each model sees


@dataclass(frozen=True)
class Period:
    first_day: str
    last_day: str

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.first_day)

    @property
    def end(self) -> pd.Timestamp:
        """The last hour of the period."""
        return pd.Timestamp(self.last_day) + pd.Timedelta(hours=HORIZON - 1)

    @property
    def origins(self) -> pd.DatetimeIndex:
        """The midnight each 24-hour forecast starts from."""
        return pd.date_range(self.first_day, self.last_day, freq="D")


TRAIN = Period("2019-01-01", "2019-11-16")
VALIDATION = Period("2019-11-17", "2019-11-30")
BACKTEST = Period("2019-12-01", "2019-12-14")
# Trained on to forecast the Backtest, once hyperparameters are chosen.
TRAIN_AND_VALIDATION = Period(TRAIN.first_day, VALIDATION.last_day)


def forecast_table(
    origins: pd.DatetimeIndex,
    forecasts: np.ndarray,
    buses: pd.DataFrame,
) -> pd.DataFrame:
    """
    Arrange forecasts in the long table every model returns.

    Args:
        origins: The midnight of each forecast.
        forecasts: MW, shape (origins, Buses, HORIZON), Buses in graph order.
        buses: Actual hourly MW per Bus.

    Returns:
        One row per origin, hour and Bus, with the actual and forecast MW.
    """
    rows = []
    for i, origin in enumerate(origins):
        hours = pd.date_range(origin, periods=HORIZON, freq="h")
        for j, bus in enumerate(c.BUSES):
            rows.append(
                pd.DataFrame(
                    {
                        c.ORIGIN: origin,
                        c.TIMESTAMP: hours,
                        c.BUS: bus,
                        c.ACTUAL: buses.loc[hours, bus].to_numpy(),
                        c.FORECAST: forecasts[i, j],
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def net_load(table: pd.DataFrame) -> pd.DataFrame:
    """
    Net Load (Load minus Generation) per origin and hour, actual and forecast.
    """
    sign = table[c.BUS].map(
        {bus: 1 if t is c.BusType.LOAD else -1 for bus, t in c.BUSES.items()}
    )
    signed = table[[c.ACTUAL, c.FORECAST]].mul(sign, axis=0)
    signed[[c.ORIGIN, c.TIMESTAMP]] = table[[c.ORIGIN, c.TIMESTAMP]]
    return signed.groupby([c.ORIGIN, c.TIMESTAMP], as_index=False).sum()


def _errors(table: pd.DataFrame) -> dict[str, float]:
    error = table[c.FORECAST] - table[c.ACTUAL]
    return {
        "MAE": float(error.abs().mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
    }


def score(table: pd.DataFrame) -> dict[str, float]:
    """
    Score a forecast table.

    Returns:
        ``MAE`` and ``RMSE`` over all Buses, ``<bus>_MAE`` and ``<bus>_RMSE``
        per Bus, and ``net_load_MAE`` and ``net_load_RMSE``, all in MW.
    """
    metrics = _errors(table)
    for bus, rows in table.groupby(c.BUS):
        metrics |= {f"{bus}_{k}": v for k, v in _errors(rows).items()}
    metrics |= {
        f"net_load_{k}": v for k, v in _errors(net_load(table)).items()
    }
    return metrics
