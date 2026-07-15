"""MLP heads for normalized lattice L and per-atom composition (CDVAE-style)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LATTICE_DIM = 6
MAX_ATOMIC_NUM = 100


class LatticeDecoder(nn.Module):
    """z -> normalized lattice vector (6-D)."""

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        out_dim: int = LATTICE_DIM,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.net(z).squeeze(0)


class CompositionDecoder(nn.Module):
    """
    Per-atom type logits from crystal latent z (CDVAE fc_composition pattern).

    z is broadcast to N atoms; each row predicts logits over Z=1..100.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        max_atomic_num: int = MAX_ATOMIC_NUM,
    ) -> None:
        super().__init__()
        self.max_atomic_num = max_atomic_num
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_atomic_num),
        )

    def forward(self, z: torch.Tensor, n_atoms: int) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z_vec = z.reshape(1, -1)
        z_per_atom = z_vec.expand(int(n_atoms), -1)
        return self.net(z_per_atom)


def lattice_loss(
    pred_L: torch.Tensor,
    true_L: torch.Tensor,
    mse_fn: nn.MSELoss | None = None,
) -> torch.Tensor:
    if mse_fn is None:
        mse_fn = nn.MSELoss()
    return mse_fn(pred_L.reshape(-1).float(), true_L.reshape(-1).float())


def composition_loss(
    pred_logits: torch.Tensor,
    atom_types: torch.Tensor,
) -> torch.Tensor:
    """CE on atomic numbers Z (1..100), logits index = Z - 1."""
    target = atom_types.reshape(-1).long() - 1
    target = target.clamp(min=0, max=MAX_ATOMIC_NUM - 1)
    return F.cross_entropy(pred_logits, target, reduction="mean")
