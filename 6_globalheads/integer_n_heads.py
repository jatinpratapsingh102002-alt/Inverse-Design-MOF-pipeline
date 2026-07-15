"""MLP heads mapping latent z -> integer-N distribution parameters."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from integer_n_distributions import DEFAULT_N_MAX, DEFAULT_N_MIN, NLossName, _num_bits_for_range

DEFAULT_LATENT_DIM = 128
DEFAULT_HIDDEN_DIM = 128


class IntegerNHead(nn.Module):
  def __init__(
      self,
      latent_dim: int = DEFAULT_LATENT_DIM,
      hidden_dim: int = DEFAULT_HIDDEN_DIM,
      n_min: int = DEFAULT_N_MIN,
      n_max: int = DEFAULT_N_MAX,
  ) -> None:
      super().__init__()
      self.n_min = n_min
      self.n_max = n_max
      self.backbone = nn.Sequential(
          nn.Linear(latent_dim, hidden_dim),
          nn.ReLU(),
          nn.LayerNorm(hidden_dim),
          nn.Dropout(0.2),
          nn.Linear(hidden_dim, hidden_dim),
          nn.ReLU(),
          nn.LayerNorm(hidden_dim),
          nn.Dropout(0.2),
      )

  def forward(self, z: torch.Tensor) -> torch.Tensor:
      if z.dim() == 1:
          z = z.unsqueeze(0)
      return self.backbone(z)


class DalapNHead(IntegerNHead):
    """z -> (mu, gamma_logit) for bounded Dalap on [n_min, n_max]."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.mu_head = nn.Linear(DEFAULT_HIDDEN_DIM, 1)
        self.gamma_head = nn.Linear(DEFAULT_HIDDEN_DIM, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = super().forward(z)
        mu = self.mu_head(h).squeeze(-1) + (self.n_min + self.n_max) / 2.0
        gamma_logit = self.gamma_head(h).squeeze(-1)
        return torch.stack([mu, gamma_logit], dim=-1)


class BitwiseNHead(IntegerNHead):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.n_bits = _num_bits_for_range(self.n_min, self.n_max)
        self.out = nn.Linear(DEFAULT_HIDDEN_DIM, self.n_bits)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(super().forward(z))


class DNormalNHead(IntegerNHead):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.mu_head = nn.Linear(DEFAULT_HIDDEN_DIM, 1)
        self.log_sigma_head = nn.Linear(DEFAULT_HIDDEN_DIM, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = super().forward(z)
        mu = self.mu_head(h).squeeze(-1) + (self.n_min + self.n_max) / 2.0
        log_sigma = self.log_sigma_head(h).squeeze(-1)
        return torch.stack([mu, log_sigma], dim=-1)


class MseNHead(IntegerNHead):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.out = nn.Linear(DEFAULT_HIDDEN_DIM, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out(super().forward(z))


class DdpnNHead(IntegerNHead):
    """Original Double Poisson head (baseline)."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.mu_head = nn.Sequential(
            nn.Linear(DEFAULT_HIDDEN_DIM, DEFAULT_HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Linear(DEFAULT_HIDDEN_DIM // 2, 1),
            nn.Softplus(),
        )
        self.gamma_head = nn.Sequential(
            nn.Linear(DEFAULT_HIDDEN_DIM, DEFAULT_HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Linear(DEFAULT_HIDDEN_DIM // 2, 1),
            nn.Softplus(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = super().forward(z)
        mu = self.mu_head(h).squeeze(-1)
        gamma = self.gamma_head(h).squeeze(-1)
        return torch.stack([mu, gamma], dim=-1)


def build_n_head(loss_name: NLossName, latent_dim: int, n_min: int, n_max: int) -> IntegerNHead:
    kw = dict(latent_dim=latent_dim, n_min=n_min, n_max=n_max)
    if loss_name == "dalap":
        return DalapNHead(**kw)
    if loss_name == "bitwise":
        return BitwiseNHead(**kw)
    if loss_name == "dnormal":
        return DNormalNHead(**kw)
    if loss_name == "mse":
        return MseNHead(**kw)
    if loss_name == "ddpn":
        return DdpnNHead(**kw)
    raise ValueError(loss_name)
