"""
Prepare the hourly Bus series for the temporal GNN: the graph of Buses,
per-Bus standardisation, and windows of 168 input hours and 24 target hours.

Everything that is learned from data (scales, edge weights) is computed from
the training period only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

import short_term_forecast.data.constants as c
from short_term_forecast.evaluation.backtest import HORIZON, LOOKBACK, Period


@dataclass(frozen=True)
class BusGraph:
    """
    A fully connected graph of the Buses.

    Attributes:
        edge_index: Source and target Bus of each edge, shape (2, edges).
        edge_weight: Absolute correlation of the two Buses' series.
        node_types: 1 for a Load Bus, 0 for a Generation Bus.
    """

    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    node_types: torch.Tensor


@dataclass(frozen=True)
class Scaler:
    """
    Per-Bus standardisation, in Bus order.

    Attributes:
        mean: Mean of each Bus, in MW.
        std: Standard deviation of each Bus, in MW.
        net_load_std: Standard deviation of Net Load, in MW.
    """

    mean: torch.Tensor
    std: torch.Tensor
    net_load_std: float

    def transform(self, mw: np.ndarray) -> np.ndarray:
        return (mw - self.mean.numpy()) / self.std.numpy()


def build_graph(buses: pd.DataFrame, period: Period) -> BusGraph:
    """
    Connect every pair of Buses, weighted by how strongly their series
    correlate over ``period``.
    """
    corr = buses.loc[period.start : period.end].corr().abs().to_numpy()
    n = len(c.BUSES)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    edge_index = torch.tensor(pairs, dtype=torch.long).T
    edge_weight = torch.tensor(
        [corr[i, j] for i, j in pairs], dtype=torch.float32
    )
    node_types = torch.tensor(
        [t is c.BusType.LOAD for t in c.BUSES.values()], dtype=torch.float32
    )
    return BusGraph(edge_index, edge_weight, node_types)


def fit_scaler(buses: pd.DataFrame, period: Period) -> Scaler:
    values = buses.loc[period.start : period.end]
    sign = [1 if t is c.BusType.LOAD else -1 for t in c.BUSES.values()]
    return Scaler(
        mean=torch.tensor(values.mean().to_numpy(), dtype=torch.float32),
        std=torch.tensor(values.std().to_numpy(), dtype=torch.float32),
        net_load_std=float((values * sign).sum(axis=1).std()),
    )


def windows(
    buses: pd.DataFrame, scaler: Scaler, origins: pd.DatetimeIndex
) -> TensorDataset:
    """
    Standardised (input, target) windows, one per forecast origin.

    Returns:
        Inputs of shape (origins, Buses, 1, LOOKBACK) and targets of shape
        (origins, Buses, HORIZON).
    """
    values = scaler.transform(buses.to_numpy())
    positions = buses.index.get_indexer(origins)
    if (positions < LOOKBACK).any() or (
        positions + HORIZON > len(buses)
    ).any():
        raise ValueError("Origins need LOOKBACK hours before, HORIZON after")
    x = np.stack([values[p - LOOKBACK : p].T for p in positions])
    y = np.stack([values[p : p + HORIZON].T for p in positions])
    return TensorDataset(
        torch.tensor(x[:, :, None, :], dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )


def training_origins(period: Period, stride: int) -> pd.DatetimeIndex:
    """
    Every ``stride``-th hour of ``period`` that has a full input window and a
    full target window inside the data of ``period``.
    """
    first = period.start + pd.Timedelta(hours=LOOKBACK)
    last = period.end - pd.Timedelta(hours=HORIZON - 1)
    return pd.date_range(first, last, freq=f"{stride}h")
