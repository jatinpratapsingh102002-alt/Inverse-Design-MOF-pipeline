"""VAE attention compressor with latent_dim fixed to match UMA width (128).

Replica of ``compressor.py`` for Group A “no dimension compression”:
  input atom features [N, 128] → attention pool (128) → VAE μ/logσ²/z in ℝ¹²⁸.

Unlike ``compressor.py`` (default LATENT_DIM=64 bottleneck), this module defaults
to and documents latent_dim=128 only. Reparameterization is unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 128
# No 128→64 squeeze: latent matches UMA node_emb_l0 width.
LATENT_DIM = 128


class VAEAtomCompressor(nn.Module):
    """
    Attention pool + LayerNorm combine + VAE, with z ∈ ℝ^{128}.

    Pipeline (same as baseline compressor, fixed widths):
      1. optional LayerNorm on each atom's d_model features
      2. mean token t ∈ ℝ^{128}
      3. single-query attention over atoms → message m ∈ ℝ^{128}
      4. residual combine [t‖m] → still ℝ^{128}
      5. fc_mu / fc_logvar → μ, logσ² ∈ ℝ^{128}; z = μ + ε⊙σ

    If normalize_input=True, apply LayerNorm on each atom's features
    before attention (128-d UMA embeddings).
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        latent_dim: int = LATENT_DIM,
        *,
        normalize_input: bool = False,
    ) -> None:
        super().__init__()
        if d_model != D_MODEL:
            raise ValueError(
                f"compressor_latent128 expects d_model={D_MODEL} (UMA width), got {d_model}"
            )
        # Default / Group A path is latent_dim=128. Loading older 64-d checkpoints
        # still works if an explicit latent_dim is passed at construction.
        if latent_dim != LATENT_DIM:
            import warnings

            warnings.warn(
                f"compressor_latent128: latent_dim={latent_dim} ≠ {LATENT_DIM} "
                "(Group A default is no 128→64 bottleneck).",
                stacklevel=2,
            )
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.normalize_input = normalize_input
        self.scale = math.sqrt(d_model)

        self.input_norm = nn.LayerNorm(d_model) if normalize_input else nn.Identity()

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_update = nn.Linear(2 * d_model, d_model, bias=True)
        self.layer_norm = nn.LayerNorm(d_model)

        # Same width in/out: 128 → 128 (μ and logvar)
        self.fc_mu = nn.Linear(d_model, latent_dim)
        self.fc_logvar = nn.Linear(d_model, latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        atom_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if atom_matrix.dim() != 2:
            raise ValueError(f"expected [N, d], got {tuple(atom_matrix.shape)}")
        if atom_matrix.size(-1) != self.d_model:
            raise ValueError(
                f"d_model={self.d_model}, got feature dim {atom_matrix.size(-1)}"
            )

        x = self.input_norm(atom_matrix)
        target = x.mean(dim=0, keepdim=True)
        query = self.W_q(target)
        keys = self.W_k(x)
        values = self.W_v(x)

        scores = (query @ keys.transpose(0, 1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        message = attn_weights @ values

        combined = torch.cat([target, message], dim=-1)
        delta = self.W_update(combined)
        compressed = self.layer_norm(target + delta)

        mu = self.fc_mu(compressed)
        logvar = self.fc_logvar(compressed)
        z = self.reparameterize(mu, logvar)

        return z, mu, logvar, attn_weights
