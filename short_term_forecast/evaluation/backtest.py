"""
The shared evaluation every model is scored with, so that the Model
Comparison is like for like. See docs/adr/0001-model-comparison-protocol.md.

Each model makes a 24-hour forecast from every midnight (UTC) of an
evaluation period, using only data before that midnight. Forecasts are scored
with MAE and RMSE per Bus, over all Buses, and on Net Load. Quantile
Forecasts are also scored with weighted quantile loss and 80% interval
coverage, per Bus and over all Buses, never on Net Load. See
docs/adr/0002-zero-shot-foundation-models.md.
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
    quantiles: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Arrange forecasts in the long table every model returns.

    Args:
        origins: The midnight of each forecast.
        forecasts: MW, shape (origins, Buses, HORIZON), Buses in graph order.
        buses: Actual hourly MW per Bus.
        quantiles: For a Quantile Forecast, MW at each of
            ``c.QUANTILE_LEVELS``, shape (origins, Buses, HORIZON, levels).

    Returns:
        One row per origin, hour and Bus, with the actual and forecast MW,
        and a ``q10`` ... ``q90`` column per quantile level when
        ``quantiles`` is given.
    """
    rows = []
    for i, origin in enumerate(origins):
        hours = pd.date_range(origin, periods=HORIZON, freq="h")
        for j, bus in enumerate(c.BUSES):
            row = {
                c.ORIGIN: origin,
                c.TIMESTAMP: hours,
                c.BUS: bus,
                c.ACTUAL: buses.loc[hours, bus].to_numpy(),
                c.FORECAST: forecasts[i, j],
            }
            if quantiles is not None:
                row |= dict(zip(c.QUANTILES, quantiles[i, j].T, strict=True))
            rows.append(pd.DataFrame(row))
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


# Buses whose Quantile Forecasts are scored on daylight hours only: at
# night the actual and every quantile are 0, which would count as covered
# and lower the loss without any skill.
DAYLIGHT_ONLY = {"solar"}


def has_quantiles(table: pd.DataFrame) -> bool:
    """Whether every row of a forecast table has its quantiles."""
    columns = list(c.QUANTILES)
    return set(columns) <= set(table) and table[columns].notna().all(None)


def scored_hours(table: pd.DataFrame) -> pd.DataFrame:
    """
    The rows of a Quantile Forecast that its quantile scores count: every
    hour, except the night hours of a DAYLIGHT_ONLY Bus.
    """
    lit = (table[c.ACTUAL] > 0) | (table[list(c.QUANTILES)] > 0).any(axis=1)
    return table[lit | ~table[c.BUS].isin(DAYLIGHT_ONLY)]


def _quantile_scores(table: pd.DataFrame) -> dict[str, float]:
    """
    Weighted quantile loss: the pinball loss at each level, summed over the
    hours, times 2 and divided by the total actual MW, then averaged over
    the levels. 80% coverage: the share of hours whose actual lies between
    the 10% and 90% quantiles.
    """
    actual = table[c.ACTUAL].to_numpy()[:, None]
    quantiles = table[list(c.QUANTILES)].to_numpy()
    levels = np.array(c.QUANTILE_LEVELS)
    miss = actual - quantiles
    pinball = np.maximum(levels * miss, (levels - 1) * miss).sum(axis=0)
    low, high = quantiles[:, 0], quantiles[:, -1]
    return {
        "WQL": float((2 * pinball / np.abs(actual).sum()).mean()),
        "coverage_80": float(
            ((actual[:, 0] >= low) & (actual[:, 0] <= high)).mean()
        ),
    }


def score(table: pd.DataFrame) -> dict[str, float]:
    """
    Score a forecast table.

    Returns:
        ``MAE`` and ``RMSE`` over all Buses, ``<bus>_MAE`` and ``<bus>_RMSE``
        per Bus, and ``net_load_MAE`` and ``net_load_RMSE``, all in MW. For a
        Quantile Forecast also ``WQL`` and ``coverage_80`` over all Buses and
        ``<bus>_WQL`` and ``<bus>_coverage_80`` per Bus, on ``scored_hours``.
    """
    metrics = _errors(table)
    for bus, rows in table.groupby(c.BUS):
        metrics |= {f"{bus}_{k}": v for k, v in _errors(rows).items()}
    metrics |= {
        f"net_load_{k}": v for k, v in _errors(net_load(table)).items()
    }
    if has_quantiles(table):
        hours = scored_hours(table)
        metrics |= _quantile_scores(hours)
        for bus, rows in hours.groupby(c.BUS):
            metrics |= {
                f"{bus}_{k}": v for k, v in _quantile_scores(rows).items()
            }
    return metrics
