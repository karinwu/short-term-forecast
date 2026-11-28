"""
Losses for training the temporal GNN: MSE per Bus, Net Load error, and a
weighted combination of the two.
"""

from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def net_load_loss(
    node_types: torch.Tensor, std: torch.Tensor, net_load_std: float
) -> Loss:
    """
    Make a loss that compares forecast Net Load with actual Net Load.

    Inputs are standardised per Bus, so they are scaled back to MW before
    Load minus Generation is taken, and the Net Load error is divided by the
    standard deviation of Net Load to keep it on the scale of the MSE loss.

    Args:
        node_types: 1 for a Load Bus, 0 for a Generation Bus.
        std: Standard deviation of each Bus, in MW.
        net_load_std: Standard deviation of Net Load, in MW.
    """
    sign = (2 * node_types - 1).reshape(1, -1, 1)
    scale = (sign * std.reshape(1, -1, 1)) / net_load_std

    def loss(y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        return F.mse_loss((y_hat * scale).sum(dim=1), (y * scale).sum(dim=1))

    return loss


def total_loss(
    y: torch.Tensor,
    y_hat: torch.Tensor,
    loss_dict: Mapping[str, Loss],
    weight_dict: Mapping[str, float],
) -> torch.Tensor:
    """
    A weighted sum of losses, skipping the ones weighted 0.

    Args:
        y: Ground truth values.
        y_hat: Predictions from the model.
        loss_dict: Loss functions by name.
        weight_dict: The weight of each loss, by the same names.
    """
    sum_loss = torch.zeros((), device=y.device)
    for metric, func in loss_dict.items():
        if weight_dict[metric] == 0.0:
            continue
        sum_loss = sum_loss + weight_dict[metric] * func(y, y_hat)
    return sum_loss


def validate_weights(weight_dict: Mapping[str, float]) -> Mapping[str, float]:
    """
    Check that the loss weights add up to at most 1.

    Args:
        weight_dict: A weight dictionary.

    Raises:
        ValueError: If the weights add up to more than 1.
    """
    if sum(weight_dict.values()) > 1:
        raise ValueError("total weight must be <= 1")
    return weight_dict
