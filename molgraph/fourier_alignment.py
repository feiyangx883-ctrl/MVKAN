"""Cross-view alignment modules for MV-KAN.

The implementation follows Eqs. (13)-(17) and (28)-(30) of the MV-KAN paper:
a view-specific projector with a gated Fourier-KAN branch, a linear skip
connection and LayerNorm, followed by optional cross-view self-attention.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from molgraph.fourier_kan import KANLinear


class ViewProjector(nn.Module):
    """Project one view embedding into the shared alignment space.

    ``mode='fourier'`` is the proposed FKA projector. ``linear`` and ``mlp``
    use exactly the same gate/skip/LayerNorm wrapper and only replace the
    nonlinear branch, which makes the controlled comparison meaningful.
    """

    def __init__(
        self,
        mode: str,
        in_dim: int,
        out_dim: int,
        *,
        grid_size: int = 4,
        freq_scale: float = 1.0,
        adaptive_freq: bool = False,
        input_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in {"linear", "mlp", "fourier"}:
            raise ValueError(f"Unsupported projector mode: {mode}")

        if mode == "linear":
            self.branch = nn.Linear(in_dim, out_dim)
        elif mode == "mlp":
            self.branch = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim, out_dim),
            )
        else:
            self.branch = KANLinear(
                in_dim,
                out_dim,
                grid_size=grid_size,
                add_bias=True,
                dropout=dropout,
                use_residual=False,
                adaptive_freq=adaptive_freq,
                freq_scale=freq_scale,
                input_norm=input_norm,
            )

        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        self.gate = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(x))
        return self.norm(self.skip(x) + gate * self.branch(x))


class CrossViewAttention(nn.Module):
    """Self-attention over the M aligned view tokens (Eqs. 18-24)."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("align_dim must be divisible by align_heads")
        self.attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor):
        if tokens.size(1) < 2:
            return tokens, None
        out, weights = self.attn(
            tokens,
            tokens,
            tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        return self.norm(tokens + out), weights


def pairwise_cosine_alignment_loss(tokens: torch.Tensor) -> torch.Tensor:
    """Mean pairwise cosine distance over the M view tokens.

    Args:
        tokens: Tensor of shape ``[batch, num_views, dim]``.
    """
    if tokens.size(1) < 2:
        return tokens.new_zeros(())

    normalized = F.normalize(tokens, dim=-1, eps=1e-8)
    similarity = normalized @ normalized.transpose(-1, -2)
    num_views = tokens.size(1)
    rows, cols = torch.triu_indices(
        num_views, num_views, offset=1, device=tokens.device
    )
    return (1.0 - similarity[:, rows, cols]).mean()
