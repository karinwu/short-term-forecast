import pytest
import torch

import short_term_forecast.data.constants as c
from short_term_forecast.data.opsd import load_buses
from short_term_forecast.data.temporalgnn_data import build_graph, fit_scaler
from short_term_forecast.evaluation import backtest as bt
from short_term_forecast.evaluation.temporalgnn_evaluation import (
    net_load_loss,
    total_loss,
    validate_weights,
)
from short_term_forecast.model.temporalgnn_model import TemporalGNNModel


def make_model(net_load_weight: float = 0.0) -> TemporalGNNModel:
    buses = load_buses()
    graph = build_graph(buses, bt.TRAIN)
    scaler = fit_scaler(buses, bt.TRAIN)
    return TemporalGNNModel(
        out_channels=8,
        learning_rate=0.01,
        weight_dict={"mse": 1 - net_load_weight, "net_load": net_load_weight},
        edge_index=graph.edge_index,
        edge_weight=-graph.edge_weight,
        node_types=graph.node_types,
        std=scaler.std,
        net_load_std=scaler.net_load_std,
    )


def test_forward_returns_24_hours_per_bus_from_168():
    model = make_model()
    x = torch.randn(2, len(c.BUSES), 1, bt.LOOKBACK)

    assert model(x).shape == (2, len(c.BUSES), bt.HORIZON)
    assert (model.edge_weight >= 0).all()


def test_net_load_loss_is_net_load_mse_in_mw_over_its_variance():
    node_types = torch.tensor([1.0, 0.0, 0.0])
    std = torch.tensor([10.0, 2.0, 4.0])
    loss = net_load_loss(node_types, std, net_load_std=5.0)
    y = torch.zeros(1, 3, 2)
    # Load +1 std (+10 MW), solar +1 std (+2 MW): Net Load +8 MW.
    y_hat = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]])

    assert loss(y, y_hat).item() == pytest.approx((8 / 5) ** 2)


def test_total_loss_adds_every_weighted_loss():
    y, y_hat = torch.zeros(3), torch.ones(3)
    loss_dict = {
        "mse": torch.nn.functional.mse_loss,
        "mae": torch.nn.functional.l1_loss,
        "off": torch.nn.functional.mse_loss,
    }
    weights = {"mse": 0.5, "mae": 0.25, "off": 0.0}

    loss = total_loss(y, y_hat, loss_dict, weights)

    assert loss.item() == pytest.approx(0.75)


def test_net_load_weight_changes_the_training_loss():
    x = torch.randn(2, len(c.BUSES), 1, bt.LOOKBACK)
    y = torch.randn(2, len(c.BUSES), bt.HORIZON)
    torch.manual_seed(0)
    plain = make_model(0.0)
    torch.manual_seed(0)
    mixed = make_model(0.5)

    def loss(model: TemporalGNNModel) -> float:
        return total_loss(y, model(x), model.loss_dict, model.weight_dict)

    assert loss(plain) != loss(mixed)


def test_validate_weights_rejects_weights_above_one():
    assert validate_weights({"mse": 0.6, "net_load": 0.4})
    with pytest.raises(ValueError):
        validate_weights({"mse": 0.6, "net_load": 0.5})
