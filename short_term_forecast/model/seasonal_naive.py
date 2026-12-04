"""
Seasonal Naive: the reference forecast every model's Skill is measured
against. Each hour of a forecast takes the actual value of the same hour one
week earlier.

Its Quantile Forecast adds, for each Bus and each hour ahead, the quantiles
of its own errors over the ERROR_DAYS forecasts before the midnight it starts
from. Those forecasts ended at or before that midnight, so nothing after it is
used. See docs/adr/0002-zero-shot-foundation-models.md.
"""

import numpy as np
import pandas as pd

import short_term_forecast.data.constants as c
from short_term_forecast.evaluation.backtest import HORIZON, Period

SEASON = pd.Timedelta(weeks=1)
ERROR_DAYS = 28


class SeasonalNaiveForecaster:
    """Same hour one week earlier, with quantiles of its recent errors."""

    @staticmethod
    def _naive(buses: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
        """The forecast from ``origin``: MW, shape (Buses, HORIZON)."""
        start = origin - SEASON
        hours = pd.date_range(start, periods=HORIZON, freq="h")
        return buses.loc[hours, list(c.BUSES)].to_numpy().T

    @staticmethod
    def _actual(buses: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
        hours = pd.date_range(origin, periods=HORIZON, freq="h")
        return buses.loc[hours, list(c.BUSES)].to_numpy().T

    def forecast(self, buses: pd.DataFrame, period: Period) -> np.ndarray:
        """
        Forecast the 24 hours after each midnight of ``period``.

        Returns:
            MW, shape (origins, Buses, HORIZON).
        """
        return np.stack([self._naive(buses, o) for o in period.origins])

    def forecast_quantiles(
        self, buses: pd.DataFrame, period: Period
    ) -> np.ndarray:
        """
        The Quantile Forecast from each midnight of ``period``: the point
        forecast plus the quantiles of the errors of the ERROR_DAYS forecasts
        before it, clipped at 0 MW.

        Returns:
            MW, shape (origins, Buses, HORIZON, levels).
        """
        out = []
        for origin in period.origins:
            past = origin - pd.to_timedelta(np.arange(1, ERROR_DAYS + 1), "D")
            errors = np.stack(
                [self._actual(buses, o) - self._naive(buses, o) for o in past]
            )
            spread = np.quantile(errors, c.QUANTILE_LEVELS, axis=0)
            point = self._naive(buses, origin)
            out.append(np.moveaxis(point + spread, 0, -1))
        return np.maximum(np.stack(out), 0)
