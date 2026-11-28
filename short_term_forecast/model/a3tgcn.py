"""
Batched A3T-GCN layer, vendored from PyTorch Geometric Temporal 0.56.2
(torch_geometric_temporal/nn/recurrent/{temporalgcn,attentiontemporalgcn}.py).

Vendored because importing anything from ``torch_geometric_temporal`` pulls
in ``torch_sparse`` and ``torch_scatter``, which ship no PyPI wheels and must
be compiled against torch. These two layers only need ``torch_geometric``.
Behaviour is unchanged from upstream.

Original work: Copyright (c) 2020 Benedek Rozemberczki, MIT License.
https://github.com/benedekrozemberczki/pytorch_geometric_temporal

Papers:
    T-GCN: https://arxiv.org/abs/1811.05320
    A3T-GCN: https://arxiv.org/abs/2006.11583
"""

import torch
from torch_geometric.nn import GCNConv


class TGCN2(torch.nn.Module):
    """
    Batched Temporal Graph Convolutional Gated Recurrent Cell.

    Args:
        in_channels: Number of input features.
        out_channels: Number of output features.
        improved: Stronger self loops.
        cached: Cache the normalised message weights.
        add_self_loops: Add self loops for smoothing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        improved: bool = False,
        cached: bool = False,
        add_self_loops: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels

        def conv() -> GCNConv:
            return GCNConv(
                in_channels=in_channels,
                out_channels=out_channels,
                improved=improved,
                cached=cached,
                add_self_loops=add_self_loops,
            )

        self.conv_z, self.conv_r, self.conv_h = conv(), conv(), conv()
        self.linear_z = torch.nn.Linear(2 * out_channels, out_channels)
        self.linear_r = torch.nn.Linear(2 * out_channels, out_channels)
        self.linear_h = torch.nn.Linear(2 * out_channels, out_channels)

    def forward(
        self,
        X: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        H: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            X: Node features, shape (batch, nodes, in_channels).
            edge_index: Graph edge indices.
            edge_weight: Optional edge weights.
            H: Optional hidden state, zeros when omitted.

        Returns:
            Hidden state, shape (batch, nodes, out_channels).
        """
        if H is None:
            H = torch.zeros(
                X.shape[0], X.shape[1], self.out_channels, device=X.device
            )
        Z = torch.sigmoid(
            self.linear_z(
                torch.cat([self.conv_z(X, edge_index, edge_weight), H], dim=2)
            )
        )
        R = torch.sigmoid(
            self.linear_r(
                torch.cat([self.conv_r(X, edge_index, edge_weight), H], dim=2)
            )
        )
        H_tilde = torch.tanh(
            self.linear_h(
                torch.cat(
                    [self.conv_h(X, edge_index, edge_weight), H * R], dim=2
                )
            )
        )
        return Z * H + (1 - Z) * H_tilde


class A3TGCN2(torch.nn.Module):
    """
    Batched Attention Temporal Graph Convolutional Cell.

    As upstream, each period runs the T-GCN cell from the same initial hidden
    state, and the outputs are combined with a softmax attention over periods.

    Args:
        in_channels: Number of input features per period.
        out_channels: Number of output features.
        periods: Number of input time periods.
        improved: Stronger self loops.
        cached: Cache the normalised message weights.
        add_self_loops: Add self loops for smoothing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        periods: int,
        improved: bool = False,
        cached: bool = False,
        add_self_loops: bool = True,
    ):
        super().__init__()
        self.periods = periods
        self._base_tgcn = TGCN2(
            in_channels=in_channels,
            out_channels=out_channels,
            improved=improved,
            cached=cached,
            add_self_loops=add_self_loops,
        )
        self._attention = torch.nn.Parameter(torch.empty(periods))
        torch.nn.init.uniform_(self._attention)

    def forward(
        self,
        X: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        H: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            X: Node features, shape (batch, nodes, in_channels, periods).
            edge_index: Graph edge indices.
            edge_weight: Optional edge weights.
            H: Optional hidden state, zeros when omitted.

        Returns:
            Attention-weighted hidden state, (batch, nodes, out_channels).
        """
        probs = torch.softmax(self._attention, dim=0)
        H_accum = 0
        for period in range(self.periods):
            H_accum = H_accum + probs[period] * self._base_tgcn(
                X[:, :, :, period], edge_index, edge_weight, H
            )
        return H_accum
