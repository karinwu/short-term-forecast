import numpy as np
import pandas as pd
import pytest
import torch

import short_term_forecast.data.constants as c
from short_term_forecast.data import opsd
from short_term_forecast.data.temporalgnn_data import (
    build_graph,
    fit_scaler,
    training_origins,
    windows,
)
from short_term_forecast.evaluation import backtest as bt


def opsd_csv(path, hours: pd.DatetimeIndex) -> str:
    frame = pd.DataFrame({"utc_timestamp": hours.tz_localize("UTC")})
    for i, column in enumerate(opsd.OPSD_COLUMNS):
        frame[column] = np.arange(len(hours)) + 1000 * i
    frame["AT_load_actual_entsoe_transparency"] = 1.0
    frame.to_csv(path, index=False)
    return path


def test_extract_keeps_the_german_buses_of_2019(tmp_path):
    hours = pd.date_range("2018-12-31", "2020-01-01 23:00", freq="h")
    buses = opsd.extract(opsd_csv(tmp_path / "opsd.csv", hours))

    assert list(buses.columns) == list(c.BUSES)
    assert buses.index[0] == pd.Timestamp("2019-01-01")
    assert len(buses) == 8760


def test_extract_rejects_missing_hours(tmp_path):
    hours = pd.date_range("2019-01-01", "2019-12-31 23:00", freq="h")
    with pytest.raises(ValueError, match="gaps"):
        opsd.extract(opsd_csv(tmp_path / "opsd.csv", hours.delete(100)))


def test_committed_data_is_complete():
    buses = opsd.load_buses()

    assert len(buses) == 8760
    assert not buses.isna().any().any()


def test_windows_end_before_the_origin_and_target_starts_at_it():
    buses = opsd.load_buses()
    scaler = fit_scaler(buses, bt.TRAIN)
    origin = pd.Timestamp("2019-12-01")
    x, y = windows(buses, scaler, pd.DatetimeIndex([origin])).tensors

    expected = scaler.transform(buses.to_numpy())
    position = buses.index.get_loc(origin)
    assert x.shape == (1, len(c.BUSES), 1, bt.LOOKBACK)
    assert y.shape == (1, len(c.BUSES), bt.HORIZON)
    np.testing.assert_allclose(
        x[0, :, 0, -1], expected[position - 1], rtol=1e-5
    )
    np.testing.assert_allclose(y[0, :, 0], expected[position], rtol=1e-5)


def test_training_windows_stay_inside_the_period():
    origins = training_origins(bt.TRAIN, stride=3)

    assert origins[0] - pd.Timedelta(hours=bt.LOOKBACK) == bt.TRAIN.start
    assert origins[-1] + pd.Timedelta(hours=bt.HORIZON - 1) <= bt.TRAIN.end


def test_graph_connects_every_pair_of_buses():
    graph = build_graph(opsd.load_buses(), bt.TRAIN)
    n = len(c.BUSES)

    assert graph.edge_index.shape == (2, n * (n - 1))
    assert ((graph.edge_weight >= 0) & (graph.edge_weight <= 1)).all()
    assert graph.node_types.tolist() == [1, 0, 0, 0]
    assert torch.isfinite(graph.edge_weight).all()
