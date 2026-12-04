"""
Foundation Models, used zero-shot: their pretrained weights as published, with
no fine-tuning and no tuning. See docs/adr/0002-zero-shot-foundation-models.md.

Each forecast reads the ``lookback`` hours before its midnight and gives a
Quantile Forecast at ``c.QUANTILE_LEVELS``; its point forecast is the median.
Quantiles are sorted so that they rise with the level, and clipped at 0 MW,
since no Bus is ever negative.

- Chronos-2 forecasts the 4 Buses of one midnight jointly, so it can use how
  they move together.
- TimesFM 2.5 forecasts each Bus on its own.

The weights are pinned to a Hugging Face revision, so a rerun uses the same
model. They download on first use and are cached in ~/.cache/huggingface.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

import short_term_forecast.data.constants as c
from short_term_forecast.evaluation.backtest import HORIZON, Period


class FoundationForecaster(ABC):
    """
    A zero-shot Foundation Model.

    Args:
        lookback: Hours before each midnight that a forecast reads.
        model: The loaded model. Loaded from Hugging Face on first use when
            None; tests pass a stub.
    """

    MODEL_ID: str
    REVISION: str

    def __init__(self, lookback: int, model: Any | None = None):
        self.lookback = lookback
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._load()
        return self._model

    @abstractmethod
    def _load(self) -> Any: ...

    @abstractmethod
    def _predict(self, contexts: np.ndarray) -> np.ndarray:
        """
        Args:
            contexts: MW, shape (origins, Buses, lookback).

        Returns:
            MW, shape (origins, Buses, HORIZON, levels).
        """

    def contexts(
        self, buses: pd.DataFrame, origins: pd.DatetimeIndex
    ) -> np.ndarray:
        """
        The ``lookback`` hours before each midnight: MW, shape (origins,
        Buses, lookback).
        """
        out = []
        for origin in origins:
            start = origin - pd.Timedelta(hours=self.lookback)
            hours = pd.date_range(start, periods=self.lookback, freq="h")
            if hours[0] < buses.index[0]:
                raise ValueError(
                    f"{self.lookback}h before {origin} starts before the data"
                )
            out.append(buses.loc[hours, list(c.BUSES)].to_numpy().T)
        return np.stack(out).astype(np.float32)

    def forecast_quantiles(
        self, buses: pd.DataFrame, period: Period
    ) -> np.ndarray:
        """
        The Quantile Forecast from each midnight of ``period``.

        Returns:
            MW, shape (origins, Buses, HORIZON, levels).
        """
        quantiles = self._predict(self.contexts(buses, period.origins))
        # Chronos-2's levels can cross by a few dozen MW; a Quantile Forecast
        # must rise with the level.
        return np.maximum(np.sort(quantiles, axis=-1), 0)

    def forecast(self, buses: pd.DataFrame, period: Period) -> np.ndarray:
        """
        The median of the Quantile Forecast from each midnight of ``period``.

        Returns:
            MW, shape (origins, Buses, HORIZON).
        """
        return self.forecast_quantiles(buses, period)[..., c.MEDIAN]

    def params(self) -> dict[str, Any]:
        """What identifies this model's forecasts, for MLflow."""
        return {
            "model_id": self.MODEL_ID,
            "revision": self.REVISION,
            "lookback": self.lookback,
            "horizon": HORIZON,
        }


class Chronos2Forecaster(FoundationForecaster):
    """Chronos-2 (Amazon, Apache-2.0), forecasting the Buses jointly."""

    MODEL_ID = "amazon/chronos-2"
    REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"

    def _load(self) -> Any:
        from chronos import BaseChronosPipeline

        return BaseChronosPipeline.from_pretrained(
            self.MODEL_ID, revision=self.REVISION, device_map="cpu"
        )

    def _predict(self, contexts: np.ndarray) -> np.ndarray:
        import torch

        # One task per midnight, each with every Bus as a variate.
        quantiles, _ = self.model.predict_quantiles(
            [torch.from_numpy(context) for context in contexts],
            prediction_length=HORIZON,
            quantile_levels=list(c.QUANTILE_LEVELS),
        )
        return np.stack([q.numpy() for q in quantiles]).astype(np.float64)


class TimesFMForecaster(FoundationForecaster):
    """TimesFM 2.5 (Google, Apache-2.0), forecasting each Bus on its own."""

    MODEL_ID = "google/timesfm-2.5-200m-pytorch"
    REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"

    def _load(self) -> Any:
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            self.MODEL_ID, revision=self.REVISION
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=self.lookback,
                max_horizon=HORIZON,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
                infer_is_positive=True,
            )
        )
        return model

    def _predict(self, contexts: np.ndarray) -> np.ndarray:
        n_origins, n_buses, _ = contexts.shape
        _, quantiles = self.model.forecast(
            horizon=HORIZON, inputs=list(contexts.reshape(-1, self.lookback))
        )
        # Index 0 is the mean; 1 to 9 are the 10% to 90% quantiles.
        quantiles = np.asarray(quantiles)[:, :HORIZON, 1:]
        return quantiles.reshape(n_origins, n_buses, HORIZON, -1)
