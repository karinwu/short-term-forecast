"""
A temporal graph neural network forecaster, built on the A3T-GCN layer from
"A3T-GCN: Attention Temporal Graph Convolutional Network for Traffic
Forecasting", https://arxiv.org/abs/2006.11583.

The A3TGCN2 layer combines graph convolutions (GCN) and gated recurrent units
(GRU) with an attention mechanism that weights the historical hours. Here it
reads the last 168 hours of every Bus and forecasts the next 24 hours of
every Bus at once.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from short_term_forecast.data.temporalgnn_data import (
    build_graph,
    fit_scaler,
    training_origins,
    windows,
)
from short_term_forecast.evaluation.backtest import HORIZON, LOOKBACK, Period
from short_term_forecast.evaluation.temporalgnn_evaluation import (
    net_load_loss,
    total_loss,
    validate_weights,
)
from short_term_forecast.model.a3tgcn import A3TGCN2


class TemporalGNNModel(pl.LightningModule):
    """
    A3T-GCN followed by a linear layer that maps each Bus's hidden state to
    its 24-hour forecast. Works on standardised MW.

    Args:
        out_channels: Size of the hidden state per Bus.
        learning_rate: Step size used for optimisation.
        weight_dict: Weight of the ``mse`` and ``net_load`` losses.
        edge_index: Edges of the static Bus graph.
        edge_weight: Weights of the edges, made non-negative.
        node_types: 1 for a Load Bus, 0 for a Generation Bus.
        std: Standard deviation of each Bus in MW, for the Net Load loss.
        net_load_std: Standard deviation of Net Load in MW.
        node_features: Number of input features per Bus and hour.
        lookback: Number of input hours.
        horizon: Number of hours to forecast.
    """

    def __init__(
        self,
        out_channels: int,
        learning_rate: float,
        weight_dict: Mapping[str, float],
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        node_types: torch.Tensor,
        std: torch.Tensor,
        net_load_std: float,
        node_features: int = 1,
        lookback: int = LOOKBACK,
        horizon: int = HORIZON,
    ):
        super().__init__()
        self.save_hyperparameters(
            ignore=["edge_index", "edge_weight", "node_types", "std"]
        )
        self.a3tgcn = A3TGCN2(
            in_channels=node_features,
            out_channels=out_channels,
            periods=lookback,
        )
        self.linear = torch.nn.Linear(out_channels, horizon)
        self.learning_rate = learning_rate
        self.weight_dict = dict(validate_weights(weight_dict))
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_weight", torch.abs(edge_weight))
        self.loss_dict = {
            "mse": F.mse_loss,
            "net_load": net_load_loss(node_types, std, net_load_std),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Shape (batch, Buses, node_features, lookback).

        Returns:
            Shape (batch, Buses, horizon).
        """
        h = self.a3tgcn(x, self.edge_index, self.edge_weight)
        return self.linear(F.relu(h))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    def training_step(self, train_batch, batch_idx) -> torch.Tensor:
        x, y = train_batch
        loss = total_loss(y, self(x), self.loss_dict, self.weight_dict)
        self.log("train_loss", loss)
        return loss


class TemporalGNNForecaster:
    """
    Train a ``TemporalGNNModel`` and forecast in MW, with the same interface
    as ``NeuralProphetForecaster``.

    Args:
        params: ``out_channels``, ``learning_rate`` and ``batch_size``.
        epochs: Number of passes over the training windows.
        net_load_weight: Weight of the Net Load loss; MSE gets the rest.
        stride: Hours between consecutive training windows.
        seed: Random seed, for reproducible training.
    """

    def __init__(
        self,
        params: dict[str, Any],
        epochs: int,
        net_load_weight: float = 0.0,
        stride: int = 1,
        seed: int = 0,
    ):
        self.params = params
        self.epochs = epochs
        self.weight_dict = {
            "mse": 1.0 - net_load_weight,
            "net_load": net_load_weight,
        }
        self.stride = stride
        self.seed = seed
        self.model: TemporalGNNModel | None = None

    def fit(self, buses: pd.DataFrame, period: Period) -> None:
        """
        Train on the hours of ``period``. The graph and the scales are
        learned from the same hours.
        """
        pl.seed_everything(self.seed, verbose=False)
        graph = build_graph(buses, period)
        self.scaler = fit_scaler(buses, period)
        self.model = TemporalGNNModel(
            out_channels=self.params["out_channels"],
            learning_rate=self.params["learning_rate"],
            weight_dict=self.weight_dict,
            edge_index=graph.edge_index,
            edge_weight=graph.edge_weight,
            node_types=graph.node_types,
            std=self.scaler.std,
            net_load_std=self.scaler.net_load_std,
        )
        data = windows(
            buses, self.scaler, training_origins(period, self.stride)
        )
        loader = DataLoader(
            data, batch_size=self.params["batch_size"], shuffle=True
        )
        trainer = pl.Trainer(
            max_epochs=self.epochs,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(self.model, loader)

    @torch.no_grad()
    def forecast(self, buses: pd.DataFrame, period: Period) -> np.ndarray:
        """
        Forecast the 24 hours after each midnight of ``period``.

        Returns:
            MW, shape (origins, Buses, HORIZON).
        """
        if self.model is None:
            raise RuntimeError("fit the forecaster first")
        x, _ = windows(buses, self.scaler, period.origins).tensors
        self.model.eval()
        z = self.model(x).numpy()
        std = self.scaler.std.numpy().reshape(1, -1, 1)
        mean = self.scaler.mean.numpy().reshape(1, -1, 1)
        return z * std + mean

    def torch_modules(self) -> torch.nn.Module:
        """The trained network, for logging to MLflow."""
        if self.model is None:
            raise RuntimeError("fit the forecaster first")
        return self.model
