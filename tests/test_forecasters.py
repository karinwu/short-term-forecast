"""
Both forecasters must only use data from before each forecast's midnight:
changing every value after an origin must not change its forecast.
"""

import logging

import numpy as np
import pytest

import short_term_forecast.data.constants as c
from short_term_forecast.data.opsd import load_buses
from short_term_forecast.evaluation import backtest as bt
from short_term_forecast.model.neuralprophet_model import (
    NeuralProphetForecaster,
)
from short_term_forecast.model.temporalgnn_model import TemporalGNNForecaster

ONE_DAY = bt.Period("2019-12-01", "2019-12-01")
NEURALPROPHET_PARAMS = {
    "learning_rate": 0.005,
    "num_hidden_layers": 1,
    "d_hidden": 8,
    "ar_reg": 0.01,
    "growth": "off",
    "daily_seasonality": True,
    "weekly_seasonality": True,
    "yearly_seasonality": False,
    "country_holidays": None,
}
GNN_PARAMS = {"out_channels": 8, "learning_rate": 0.01, "batch_size": 64}


@pytest.fixture(autouse=True)
def quiet_lightning():
    for name in ("lightning.pytorch", "pytorch_lightning", "lightning_fabric"):
        logging.getLogger(name).setLevel(logging.ERROR)


@pytest.mark.parametrize(
    "forecaster",
    [
        NeuralProphetForecaster(NEURALPROPHET_PARAMS, epochs=1),
        TemporalGNNForecaster(GNN_PARAMS, epochs=1, stride=24),
    ],
    ids=["neuralprophet", "temporalgnn"],
)
def test_forecast_ignores_data_after_its_midnight(forecaster):
    buses = load_buses()
    forecaster.fit(buses, bt.TRAIN)
    changed = buses.copy()
    changed.loc[ONE_DAY.start :] *= 3

    forecast = forecaster.forecast(buses, ONE_DAY)

    assert forecast.shape == (1, len(c.BUSES), bt.HORIZON)
    assert np.isfinite(forecast).all()
    np.testing.assert_allclose(
        forecast, forecaster.forecast(changed, ONE_DAY), rtol=1e-5
    )
