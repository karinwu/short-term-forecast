"""
NeuralProphet forecasts, one model per Bus. NeuralProphet is built on
PyTorch and combines neural networks with time-series components, inspired
by Facebook Prophet and AR-Net.

Each model forecasts the next 24 hours at once (``n_forecasts=24``) from the
last 168 hours (``n_lags=168``), so every hour of a forecast is predicted from
data before its midnight only.
"""

from typing import Any

import numpy as np
import pandas as pd
import torch
from neuralprophet import NeuralProphet, set_log_level, set_random_seed

import short_term_forecast.data.constants as c
from short_term_forecast.evaluation.backtest import HORIZON, LOOKBACK, Period

set_log_level("ERROR")


def build(params: dict[str, Any], epochs: int) -> NeuralProphet:
    """
    Build an untrained NeuralProphet model.

    Args:
        params: ``learning_rate``, ``num_hidden_layers``, ``d_hidden``,
            ``ar_reg``, ``growth``, ``daily_seasonality``,
            ``weekly_seasonality``, ``yearly_seasonality`` and
            ``country_holidays`` (a country code or None).
        epochs: Number of passes over the training data.
    """
    model = NeuralProphet(
        n_lags=LOOKBACK,
        n_forecasts=HORIZON,
        ar_layers=[params["d_hidden"]] * params["num_hidden_layers"],
        ar_reg=params["ar_reg"],
        learning_rate=params["learning_rate"],
        growth=params["growth"],
        daily_seasonality=params["daily_seasonality"],
        weekly_seasonality=params["weekly_seasonality"],
        yearly_seasonality=params["yearly_seasonality"],
        # Same loss as the GNN, for a like-for-like comparison.
        loss_func="MSE",
        epochs=epochs,
        accelerator="cpu",
    )
    if params["country_holidays"]:
        model.add_country_holidays(params["country_holidays"])
    return model


def _prophet_frame(series: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({c.DS: series.index, c.Y: series.to_numpy()})


class NeuralProphetForecaster:
    """
    One NeuralProphet model per Bus, sharing hyperparameters.

    Args:
        params: Hyperparameters, as ``build`` takes them.
        epochs: Number of passes over the training data.
        seed: Random seed, for reproducible training.
    """

    def __init__(self, params: dict[str, Any], epochs: int, seed: int = 0):
        self.params = params
        self.epochs = epochs
        self.seed = seed
        self.models: dict[str, NeuralProphet] = {}

    def fit(self, buses: pd.DataFrame, period: Period) -> None:
        """
        Train one model per Bus on the hours of ``period``.
        """
        for bus in c.BUSES:
            set_random_seed(self.seed)
            model = build(self.params, self.epochs)
            series = buses.loc[period.start : period.end, bus]
            model.fit(
                _prophet_frame(series), freq="h", progress=None, minimal=True
            )
            self.models[bus] = model

    def forecast(self, buses: pd.DataFrame, period: Period) -> np.ndarray:
        """
        Forecast the 24 hours after each midnight of ``period``.

        Returns:
            MW, shape (origins, Buses, HORIZON).
        """
        origins = period.origins
        history = pd.Timedelta(hours=LOOKBACK + HORIZON)
        forecasts = np.empty((len(origins), len(c.BUSES), HORIZON))
        for j, bus in enumerate(c.BUSES):
            series = buses.loc[origins[0] - history : period.end, bus]
            predicted = (
                self.models[bus]
                .predict(_prophet_frame(series), decompose=False)
                .set_index(c.DS)
            )
            for i, origin in enumerate(origins):
                hours = pd.date_range(origin, periods=HORIZON, freq="h")
                # yhat<k> at an hour is the forecast made k hours earlier,
                # so hour h after midnight is in yhat<h + 1>.
                forecasts[i, j] = [
                    predicted.at[hour, f"yhat{h + 1}"]
                    for h, hour in enumerate(hours)
                ]
        return forecasts

    def torch_modules(self) -> torch.nn.ModuleDict:
        """
        The trained networks of every Bus, for logging to MLflow.
        """
        return torch.nn.ModuleDict(
            {bus: model.model for bus, model in self.models.items()}
        )
