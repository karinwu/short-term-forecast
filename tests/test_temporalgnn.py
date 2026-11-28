import pytest
import torch
import torch.nn.functional as F

from short_term_forecast.evaluation.temporalgnn_evaluation import (
    total_loss,
    validate_weights,
)
from short_term_forecast.model.temporalgnn_model import TemporalGNNModel

# 4 Buses, fully connected, no self loops.
EDGE_INDEX = torch.tensor(
    [[i for i in range(4) for j in range(4) if i != j],
     [j for i in range(4) for j in range(4) if i != j]]
)  # fmt: skip


def test_forward_returns_one_forecast_per_bus_and_hour():
    model = TemporalGNNModel(
        node_features=1,
        out_channels=8,
        periods=24,
        batch_size=2,
        learning_rate=0.01,
        edge_index=EDGE_INDEX,
        loss_dict={"mse": F.mse_loss},
        weight_dict={"mse": 1.0},
        edge_weight=-torch.rand(EDGE_INDEX.shape[1]),
    )
    x = torch.randn(2, 4, 1, 24)  # (batch, buses, features, periods)

    assert model(x).shape == (2, 4, 24)
    assert (model.edge_weight >= 0).all()


def test_total_loss_adds_every_weighted_loss():
    y, y_hat = torch.zeros(3), torch.ones(3)
    loss_dict = {"mse": F.mse_loss, "mae": F.l1_loss, "off": F.mse_loss}
    weights = {"mse": 0.5, "mae": 0.25, "off": 0.0}

    assert total_loss(y, y_hat, loss_dict, weights) == pytest.approx(0.75)


def test_validate_weights_rejects_weights_above_one():
    assert validate_weights({"mse": 0.6, "net_load": 0.4})
    with pytest.raises(ValueError):
        validate_weights({"mse": 0.6, "net_load": 0.5})
