"""
Integer N distributions from Maat & Bloem (2026) "Predicting integers from continuous parameters".

Bounded support [n_min, n_max] for MOF atom counts (default 1..50).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

NLossName = Literal["dalap", "bitwise", "dnormal", "mse", "ddpn"]

DEFAULT_N_MIN = 1
DEFAULT_N_MAX = 50


def _log_gamma_pow(gamma: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    gamma = gamma.clamp(1e-6, 1.0 - 1e-6)
    return exp * torch.log(gamma)


def dalap_bounded_log_partition(
    mu: torch.Tensor,
    gamma: torch.Tensor,
    n_min: int,
    n_max: int,
) -> torch.Tensor:
    """log z for Dalap on [n_min, n_max] (paper Eq. bounded partition)."""
    l = float(n_min)
    u = float(n_max)
    floor_mu = torch.floor(mu)
    ceil_mu = torch.ceil(mu)
    f = mu - floor_mu
    c = ceil_mu - mu
    gamma = gamma.clamp(1e-6, 1.0 - 1e-6)

    t1 = torch.exp(_log_gamma_pow(gamma, f))
    t2 = torch.exp(_log_gamma_pow(gamma, c))
    t3 = torch.exp(_log_gamma_pow(gamma, 1.0 + mu - l))
    t4 = torch.exp(_log_gamma_pow(gamma, 1.0 - mu + u))
    z_num = (t1 + t2 - t3 - t4).clamp(min=1e-12)
    one_m_gamma = (1.0 - gamma).clamp(min=1e-6)
    return torch.log(z_num) - torch.log(one_m_gamma)


def dalap_bounded_log_prob(
    n: torch.Tensor,
    mu: torch.Tensor,
    gamma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    """log p(n | mu, gamma) on [n_min, n_max]."""
    gamma = gamma.clamp(1e-6, 1.0 - 1e-6)
    log_z = dalap_bounded_log_partition(mu, gamma, n_min, n_max)
    abs_diff = torch.abs(n.float() - mu)
    return torch.log(1.0 - gamma) - log_z + abs_diff * torch.log(gamma)


def dalap_nll(
    n: torch.Tensor,
    mu: torch.Tensor,
    gamma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    return -dalap_bounded_log_prob(n, mu, gamma, n_min=n_min, n_max=n_max)


def dalap_point_predict(mu: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    pred = torch.round(mu)
    return pred.clamp(n_min, n_max)


def _num_bits_for_range(n_min: int, n_max: int) -> int:
    span = max(n_max - n_min, 1)
    return max(1, int(math.ceil(math.log2(span + 1))))


def int_to_bits(n: torch.Tensor, n_bits: int, n_min: int) -> torch.Tensor:
    """n -> (batch, n_bits) float {0,1}, encoding (n - n_min)."""
    idx = (n.long() - n_min).clamp(min=0)
    bits = []
    for b in range(n_bits):
        bits.append((idx >> b) & 1)
    return torch.stack(bits, dim=-1).float()


def bits_to_int(bits: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    """(batch, n_bits) probs or hard bits -> int in [n_min, n_max]."""
    hard = (bits >= 0.5).long()
    val = torch.zeros(bits.shape[0], dtype=torch.long, device=bits.device)
    for b in range(bits.shape[-1]):
        val = val + hard[:, b] * (2**b)
    return (val + n_min).clamp(n_min, n_max)


def bitwise_nll(
    logits: torch.Tensor,
    n: torch.Tensor,
    n_bits: int,
    n_min: int = DEFAULT_N_MIN,
) -> torch.Tensor:
    """Bernoulli NLL per bit (paper Bitwise distribution)."""
    target = int_to_bits(n, n_bits, n_min)
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(dim=-1)


def bitwise_predict(
    logits: torch.Tensor,
    n_min: int,
    n_max: int,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    return bits_to_int(probs, n_min, n_max)


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def dnormal_log_prob(
    n: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    """Discretized Normal: mass on [n-0.5, n+0.5)."""
    sigma = sigma.clamp(min=1e-4)
    hi = (n.float() + 0.5 - mu) / sigma
    lo = (n.float() - 0.5 - mu) / sigma
    mass = (_normal_cdf(hi) - _normal_cdf(lo)).clamp(min=1e-12)
    return torch.log(mass)


def dnormal_nll(
    n: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    return -dnormal_log_prob(n, mu, sigma, n_min=n_min, n_max=n_max)


def dnormal_point_predict(mu: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    return torch.round(mu).clamp(n_min, n_max).long()


def mse_n_loss(n: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return (mu - n.float()) ** 2


def mse_point_predict(mu: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    return torch.round(mu).clamp(n_min, n_max).long()


@dataclass
class NLossOutput:
    loss: torch.Tensor
    mu: torch.Tensor
    n_pred: torch.Tensor


def compute_n_loss(
    loss_name: NLossName,
    head_out: torch.Tensor,
    true_n: torch.Tensor,
    *,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
    n_bits: int | None = None,
) -> NLossOutput:
    """Dispatch N loss; head_out shape depends on loss_name."""
    y = true_n.reshape(-1)
    if loss_name == "dalap":
        mu = head_out[:, 0]
        gamma = torch.sigmoid(head_out[:, 1])
        loss = dalap_nll(y, mu, gamma, n_min=n_min, n_max=n_max)
        pred = dalap_point_predict(mu, n_min, n_max).long()
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "bitwise":
        n_b = n_bits or _num_bits_for_range(n_min, n_max)
        loss = bitwise_nll(head_out, y, n_b, n_min=n_min)
        pred = bitwise_predict(head_out, n_min, n_max)
        mu = pred.float()
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "dnormal":
        mu = head_out[:, 0]
        sigma = F.softplus(head_out[:, 1]) + 1e-4
        loss = dnormal_nll(y, mu, sigma, n_min=n_min, n_max=n_max)
        pred = dnormal_point_predict(mu, n_min, n_max)
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "mse":
        mu = F.softplus(head_out[:, 0])
        loss = mse_n_loss(y, mu)
        pred = mse_point_predict(mu, n_min, n_max)
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "ddpn":
        mu = head_out[:, 0].clamp(min=1e-6)
        gamma = head_out[:, 1].clamp(min=1e-6)
        y_safe = y.float().clamp(min=1e-6)
        term1 = -0.5 * torch.log(gamma)
        term2 = gamma * mu
        term3 = -gamma * y_safe * (1.0 + torch.log(mu) - torch.log(y_safe))
        loss = term1 + term2 + term3
        pred = torch.round(mu).clamp(n_min, n_max).long()
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    raise ValueError(f"unknown loss_name: {loss_name}")
