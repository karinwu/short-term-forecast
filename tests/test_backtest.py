import numpy as np
import pandas as pd
import pytest

import short_term_forecast.data.constants as c
from short_term_forecast.evaluation import backtest as bt


def test_periods_follow_each_other_without_overlap():
    assert bt.TRAIN.end + pd.Timedelta(hours=1) == bt.VALIDATION.start
    assert bt.VALIDATION.end + pd.Timedelta(hours=1) == bt.BACKTEST.start
    assert len(bt.BACKTEST.origins) == 14
    assert bt.BACKTEST.end == pd.Timestamp("2019-12-14 23:00")
    assert bt.TRAIN_AND_VALIDATION.end == bt.VALIDATION.end


def hourly(day: str, values: dict) -> pd.DataFrame:
    index = pd.date_range(day, periods=bt.HORIZON, freq="h")
    return pd.DataFrame(values, index=index)[list(c.BUSES)]


def test_score_reports_bus_overall_and_net_load_errors():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip
    # Load is over-forecast by 4 MW and solar by 2 MW, so Net Load is
    # over-forecast by 4 - 2 = 2 MW.
    offset = np.array([4.0, 2.0, 0.0, 0.0]).reshape(1, -1, 1)
    forecasts = buses.to_numpy().T[None] + offset
    table = bt.forecast_table(
        pd.DatetimeIndex(["2019-12-01"]), forecasts, buses
    )

    metrics = bt.score(table)

    assert len(table) == bt.HORIZON * len(c.BUSES)
    assert metrics["load_MAE"] == pytest.approx(4)
    assert metrics["solar_RMSE"] == pytest.approx(2)
    assert metrics["wind_onshore_MAE"] == pytest.approx(0)
    assert metrics["MAE"] == pytest.approx(1.5)
    assert metrics["RMSE"] == pytest.approx(np.sqrt((16 + 4) / 4))
    assert metrics["net_load_MAE"] == pytest.approx(2)
    assert metrics["net_load_RMSE"] == pytest.approx(2)


def test_net_load_is_load_minus_generation():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip
    forecasts = buses.to_numpy().T[None]
    table = bt.forecast_table(
        pd.DatetimeIndex(["2019-12-01"]), forecasts, buses
    )

    net = bt.net_load(table)

    assert (net[c.ACTUAL] == 65).all()
    assert len(net) == bt.HORIZON
