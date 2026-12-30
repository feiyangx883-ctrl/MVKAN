"""Fourier-KAN layer used by the MV-KAN readout and alignment modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = ["KANLinear"]


class KANLinear(nn.Module):
    """Truncated Fourier series with learnable coefficients.

    For each output ``j`` and input ``i`` the layer learns

        f_{j,i}(x_i) = a_{j,i,0}
                       + sum_{n=1..K} a_{j,i,n} cos(n w x_i)
                       + b_{j,i,n} sin(n w x_i)

    and sums over ``i``. This is the layer form of Eq. (8) in the paper.
    Input normalization, residual connections and learnable frequencies are
    optional extensions and are disabled by default to match the paper.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        grid_size: int = 4,
        *,
        add_bias: bool = True,
        dropout: float = 0.0,
        use_residual: bool = False,
        adaptive_freq: bool = False,
        freq_scale: float = 1.0,
        input_norm: bool = False,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive")
        if grid_size <= 0:
            raise ValueError("grid_size must be positive")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.grid_size = int(grid_size)
        self.adaptive_freq = bool(adaptive_freq)
        self.use_residual = bool(use_residual) and input_dim == output_dim
        self.dropout = float(dropout)

        # Coefficients for cos/sin terms: (output, input, harmonic, 2).
        self.weight = nn.Parameter(
            torch.empty(output_dim, input_dim, grid_size, 2)
        )
        if add_bias:
            self.bias = nn.Parameter(torch.zeros(output_dim))
        else:
            self.register_parameter("bias", None)

        init = torch.arange(1, grid_size + 1, dtype=torch.float32) * freq_scale
        init = init.view(1, 1, grid_size)
        if adaptive_freq:
            self.frequencies = nn.Parameter(init.clone())
        else:
            self.register_buffer("frequencies", init, persistent=False)

        self.input_norm = nn.LayerNorm(input_dim) if input_norm else None
        self.dropout_layer = (
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        )
        if self.use_residual:
            self.residual_weight = nn.Parameter(torch.ones(1))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = math.sqrt(
            2.0 / (self.input_dim * self.grid_size + self.output_dim)
        )
        nn.init.normal_(self.weight, mean=0.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        if self.use_residual:
            nn.init.ones_(self.residual_weight)

    def get_fourier_basis(self, x: Tensor) -> Tensor:
        """Return ``[cos(n w x_i), sin(n w x_i)]`` flattened per example."""
        frequencies = self.frequencies.to(dtype=x.dtype, device=x.device)
        angles = x.unsqueeze(-1) * frequencies
        basis = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        return basis.reshape(x.size(0), -1)

    def forward(self, x: Tensor) -> Tensor:
        output_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.input_dim)
        x_normed = (
            self.input_norm(x_flat) if self.input_norm is not None else x_flat
        )
        residual = x_flat if self.use_residual else None

        basis = self.get_fourier_basis(x_normed)
        basis = self.dropout_layer(basis)
        weight = self.weight.reshape(self.output_dim, -1).t()
        out = basis @ weight
        if self.bias is not None:
            out = out + self.bias
        if residual is not None:
            out = out + self.residual_weight * residual
        return out.reshape(*output_shape, self.output_dim)

    def compute_regularization_loss(self) -> Tensor:
        """Smooth, normalized regularization for optional use in training."""
        reg = self.weight.pow(2).mean() + self.weight.abs().mean()
        if self.adaptive_freq:
            freq_weights = F.softmax(
                self.frequencies.reshape(-1), dim=0
            )
            indices = torch.arange(
                1,
                self.grid_size + 1,
                device=self.frequencies.device,
                dtype=freq_weights.dtype,
            )
            reg = reg + 0.01 * (freq_weights * indices.pow(2)).sum()
        return reg
