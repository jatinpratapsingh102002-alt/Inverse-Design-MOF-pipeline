#!/usr/bin/env python3
"""Shared training: VAE + attention + DDPN N + lattice + composition (5 losses)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn

from compressor_latent128 import LATENT_DIM, VAEAtomCompressor
from integer_n_distributions import NLossName, compute_n_loss, _num_bits_for_range
from mlp_head_n import DDPNAtomCountDecoder, ddpn_atom_count_loss
from mlp_heads import (
    CompositionDecoder,
    LatticeDecoder,
    composition_loss,
    lattice_loss,
)
from uma_dataset import (
    DEFAULT_BATCH_LABEL,
    DEFAULT_LATTICE_ROOT,
    DEFAULT_UMA_IN_DIR,
    LATTICE_DIM,
    LatticeNormMode,
    Sample,
    build_uma_splits,
    load_uma_sample,
)

PIPELINE_DIR = Path(__file__).resolve().parent
_SPLIT_UTILS_PATH = PIPELINE_DIR / "uma_split_utils.py"
_SPLIT_SPEC = importlib.util.spec_from_file_location(
    "n_predict_ddpn_uma_split_utils", _SPLIT_UTILS_PATH
)
if _SPLIT_SPEC is None or _SPLIT_SPEC.loader is None:
    raise ImportError(f"unable to load split utils from {_SPLIT_UTILS_PATH}")
_split_utils = importlib.util.module_from_spec(_SPLIT_SPEC)
sys.modules[_SPLIT_SPEC.name] = _split_utils
_SPLIT_SPEC.loader.exec_module(_split_utils)
DEFAULT_UMA_MODEL = _split_utils.DEFAULT_UMA_MODEL

DEFAULT_OUT_ROOT = PIPELINE_DIR / "outputs"

HIDDEN_DIM = 128
N_MIN = 1
N_MAX = 50
SPLIT_SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
EPOCHS = 100
CHECKPOINT_EVERY = 25
DDPN_BETA = 0.0

# Raw multipliers — CDVAE paper (CDVAETrainConfig) + stepwise attention term.
#   beta/KL=0.01, lattice=10, N/composition=1, coord=10, type=1 (denoiser in hybrid e2e).
RAW_W_VAE = 0.01
RAW_W_ATTN = 0.1  # stepwise addition (attention regularizer; not in original CDVAE)
RAW_W_ATOM = 1.0
RAW_W_LATTICE = 10.0
RAW_W_COMPOSITION = 1.0
CDVAE_COST_COORD = 10.0
CDVAE_COST_TYPE = 1.0

_LOSS_SUM = (
    RAW_W_VAE + RAW_W_ATTN + RAW_W_ATOM + RAW_W_LATTICE + RAW_W_COMPOSITION
)

# Normalized to sum≈1 — used by n_predict_ddpn standalone training only.
W_VAE = RAW_W_VAE / _LOSS_SUM
W_ATTN = RAW_W_ATTN / _LOSS_SUM
W_ATOM = RAW_W_ATOM / _LOSS_SUM
W_LATTICE = RAW_W_LATTICE / _LOSS_SUM
W_COMPOSITION = RAW_W_COMPOSITION / _LOSS_SUM


@dataclass(frozen=True)
class TrainConfig:
    run_id: str
    normalize_input: bool

    def out_root(self, base: Path = DEFAULT_OUT_ROOT) -> Path:
        return base / self.run_id


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())


def attention_entropy_loss(attn_weights: torch.Tensor) -> torch.Tensor:
    p = attn_weights.clamp(min=1e-8)
    return -torch.sum(p * torch.log(p))


@dataclass
class LossBreakdown:
    total: torch.Tensor
    vae_kld: torch.Tensor
    attn_entropy: torch.Tensor
    atom_ddpn_nll: torch.Tensor
    lattice_mse: torch.Tensor
    composition_ce: torch.Tensor
    mu_mean: float
    gamma_mean: float

    def as_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().cpu()),
            "vae_kld": float(self.vae_kld.detach().cpu()),
            "attn_entropy": float(self.attn_entropy.detach().cpu()),
            "atom_ddpn_nll": float(self.atom_ddpn_nll.detach().cpu()),
            "lattice_mse": float(self.lattice_mse.detach().cpu()),
            "composition_ce": float(self.composition_ce.detach().cpu()),
            "mu_mean": self.mu_mean,
            "gamma_mean": self.gamma_mean,
        }


def compute_loss(
    pred_n_params: torch.Tensor,
    pred_L: torch.Tensor,
    pred_comp_logits: torch.Tensor,
    true_n: torch.Tensor,
    true_L: torch.Tensor,
    atom_types: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    attn_weights: torch.Tensor,
    *,
    w_vae: float = W_VAE,
    w_attn: float = W_ATTN,
    w_atom: float = W_ATOM,
    w_lattice: float = W_LATTICE,
    w_composition: float = W_COMPOSITION,
    ddpn_beta: float = DDPN_BETA,
    mse_fn: nn.MSELoss | None = None,
) -> LossBreakdown:
    vae_kld = kl_divergence(mu, logvar)
    attn_entropy = attention_entropy_loss(attn_weights)
    atom_bd = ddpn_atom_count_loss(pred_n_params, true_n.unsqueeze(0), beta=ddpn_beta)
    lat_mse = lattice_loss(pred_L, true_L, mse_fn=mse_fn)
    comp_ce = composition_loss(pred_comp_logits, atom_types)

    total = (
        w_vae * vae_kld
        + w_attn * attn_entropy
        + w_atom * atom_bd.total
        + w_lattice * lat_mse
        + w_composition * comp_ce
    )

    return LossBreakdown(
        total=total,
        vae_kld=vae_kld,
        attn_entropy=attn_entropy,
        atom_ddpn_nll=atom_bd.ddpn_nll,
        lattice_mse=lat_mse,
        composition_ce=comp_ce,
        mu_mean=float(atom_bd.mu_pred.mean().detach().cpu()),
        gamma_mean=float(atom_bd.gamma_pred.mean().detach().cpu()),
    )


def compute_encoder_loss(
    n_head_out: torch.Tensor,
    pred_L: torch.Tensor,
    pred_comp_logits: torch.Tensor,
    true_n: torch.Tensor,
    true_L: torch.Tensor,
    atom_types: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    attn_weights: torch.Tensor,
    *,
    n_loss: NLossName = "ddpn",
    n_min: int = N_MIN,
    n_max: int = N_MAX,
    n_bits: int | None = None,
    w_vae: float = W_VAE,
    w_attn: float = W_ATTN,
    w_atom: float = W_ATOM,
    w_lattice: float = W_LATTICE,
    w_composition: float = W_COMPOSITION,
    ddpn_beta: float = DDPN_BETA,
    mse_fn: nn.MSELoss | None = None,
) -> LossBreakdown:
    """Encoder loss group: KL + attn + integer N + lattice + composition."""
    vae_kld = kl_divergence(mu, logvar)
    attn_entropy = attention_entropy_loss(attn_weights)
    lat_mse = lattice_loss(pred_L, true_L, mse_fn=mse_fn)
    comp_ce = composition_loss(pred_comp_logits, atom_types)

    if n_loss == "ddpn":
        atom_bd = ddpn_atom_count_loss(n_head_out, true_n.unsqueeze(0), beta=ddpn_beta)
        atom_nll = atom_bd.ddpn_nll
        mu_mean = float(atom_bd.mu_pred.mean().detach().cpu())
        gamma_mean = float(atom_bd.gamma_pred.mean().detach().cpu())
    else:
        n_out = compute_n_loss(
            n_loss,
            n_head_out,
            true_n.unsqueeze(0),
            n_min=n_min,
            n_max=n_max,
            n_bits=n_bits,
        )
        atom_nll = n_out.loss.mean()
        mu_mean = float(n_out.mu.mean().detach().cpu())
        gamma_mean = 0.0

    total = (
        w_vae * vae_kld
        + w_attn * attn_entropy
        + w_atom * atom_nll
        + w_lattice * lat_mse
        + w_composition * comp_ce
    )

    return LossBreakdown(
        total=total,
        vae_kld=vae_kld,
        attn_entropy=attn_entropy,
        atom_ddpn_nll=atom_nll,
        lattice_mse=lat_mse,
        composition_ce=comp_ce,
        mu_mean=mu_mean,
        gamma_mean=gamma_mean,
    )


def generate_synthetic_sample(rng: random.Random, d_model: int = 128) -> Sample:
    n_atoms = rng.randint(N_MIN, N_MAX)
    true_n = torch.tensor(float(n_atoms), dtype=torch.float32)
    true_l = torch.randn(LATTICE_DIM, dtype=torch.float32) * 0.5
    atom_types = torch.randint(1, 30, (n_atoms,), dtype=torch.long)
    crystal_bias = torch.randn(1, d_model)
    atom_matrix = torch.randn(n_atoms, d_model) * 0.25 + crystal_bias
    return atom_matrix.float(), true_n, true_l, atom_types


def generate_synthetic_dataset(n_samples: int = 100, seed: int = SPLIT_SEED) -> list[Sample]:
    rng = random.Random(seed)
    return [generate_synthetic_sample(rng) for _ in range(n_samples)]


def split_samples(
    samples: list[Sample],
    *,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
    seed: int = SPLIT_SEED,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    n = len(samples)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen).tolist()
    n_train = int(math.floor(n * train_frac))
    n_val = int(math.floor(n * val_frac))
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    pick = lambda idxs: [samples[i] for i in idxs]  # noqa: E731
    return pick(train_idx), pick(val_idx), pick(test_idx)


def iter_samples(
    samples: list[Sample] | list[str],
    *,
    n_max: int = N_MAX,
    lattice_root: Path | None = DEFAULT_LATTICE_ROOT,
    lattice_norm_mode: LatticeNormMode = "v_std",
) -> Iterator[Sample]:
    for item in samples:
        if isinstance(item, (str, Path)):
            yield load_uma_sample(
                Path(item),
                n_max=n_max,
                lattice_root=lattice_root,
                lattice_norm_mode=lattice_norm_mode,
            )
        else:
            yield item


@dataclass
class EpochMetrics:
    total: float = 0.0
    vae_kld: float = 0.0
    attn_entropy: float = 0.0
    atom_ddpn_nll: float = 0.0
    lattice_mse: float = 0.0
    composition_ce: float = 0.0
    mu_mean: float = 0.0
    gamma_mean: float = 0.0
    n_mae: float = 0.0
    n_exact: int = 0
    n_samples: int = 0

    def update(self, breakdown: LossBreakdown, true_n: float, pred_mu: float) -> None:
        d = breakdown.as_dict()
        self.total += d["total"]
        self.vae_kld += d["vae_kld"]
        self.attn_entropy += d["attn_entropy"]
        self.atom_ddpn_nll += d["atom_ddpn_nll"]
        self.lattice_mse += d["lattice_mse"]
        self.composition_ce += d["composition_ce"]
        self.mu_mean += d["mu_mean"]
        self.gamma_mean += d["gamma_mean"]
        pred_i = int(round(pred_mu))
        true_i = int(true_n)
        self.n_mae += abs(pred_i - true_i)
        if pred_i == true_i:
            self.n_exact += 1
        self.n_samples += 1

    def average(self) -> dict[str, float]:
        n = max(self.n_samples, 1)
        return {
            "total": self.total / n,
            "vae_kld": self.vae_kld / n,
            "attn_entropy": self.attn_entropy / n,
            "atom_ddpn_nll": self.atom_ddpn_nll / n,
            "lattice_mse": self.lattice_mse / n,
            "composition_ce": self.composition_ce / n,
            "mu_mean": self.mu_mean / n,
            "gamma_mean": self.gamma_mean / n,
            "n_mae": self.n_mae / n,
            "n_exact_accuracy": self.n_exact / n,
        }


def run_epoch(
    compressor: VAEAtomCompressor,
    atom_decoder: DDPNAtomCountDecoder,
    lattice_decoder: LatticeDecoder,
    composition_decoder: CompositionDecoder,
    samples: list[Sample] | list[str],
    *,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
    ddpn_beta: float = DDPN_BETA,
    n_max: int = N_MAX,
    lattice_root: Path | None = DEFAULT_LATTICE_ROOT,
    lattice_norm_mode: LatticeNormMode = "v_std",
    w_vae: float = W_VAE,
    w_attn: float = W_ATTN,
    w_atom: float = W_ATOM,
    w_lattice: float = W_LATTICE,
    w_composition: float = W_COMPOSITION,
    mse_fn: nn.MSELoss | None = None,
) -> dict[str, float]:
    if train:
        compressor.train()
        atom_decoder.train()
        lattice_decoder.train()
        composition_decoder.train()
    else:
        compressor.eval()
        atom_decoder.eval()
        lattice_decoder.eval()
        composition_decoder.eval()

    metrics = EpochMetrics()
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for atom_matrix, true_n, true_l, atom_types in iter_samples(
            samples,
            n_max=n_max,
            lattice_root=lattice_root,
            lattice_norm_mode=lattice_norm_mode,
        ):
            atom_matrix = atom_matrix.to(device)
            true_n = true_n.to(device)
            true_l = true_l.to(device)
            atom_types = atom_types.to(device)
            n_atoms = int(atom_types.shape[0])

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            z, mu, logvar, attn = compressor(atom_matrix)
            z_vec = z.squeeze(0)
            pred_params = atom_decoder(z_vec)
            pred_l = lattice_decoder(z_vec)
            pred_comp = composition_decoder(z_vec, n_atoms)
            breakdown = compute_loss(
                pred_params,
                pred_l,
                pred_comp,
                true_n,
                true_l,
                atom_types,
                mu,
                logvar,
                attn,
                w_vae=w_vae,
                w_attn=w_attn,
                w_atom=w_atom,
                w_lattice=w_lattice,
                w_composition=w_composition,
                ddpn_beta=ddpn_beta,
                mse_fn=mse_fn,
            )
            metrics.update(breakdown, float(true_n.item()), float(pred_params[0, 0].item()))

            if train and optimizer is not None:
                breakdown.total.backward()
                optimizer.step()

    return metrics.average()


def checkpoint_path(checkpoint_dir: Path, epoch: int) -> Path:
    return checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    if not checkpoint_dir.is_dir():
        return None
    paths = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    return paths[-1] if paths else None


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    config: TrainConfig,
    compressor: VAEAtomCompressor,
    atom_decoder: DDPNAtomCountDecoder,
    lattice_decoder: LatticeDecoder,
    composition_decoder: CompositionDecoder,
    optimizer: torch.optim.Optimizer,
    train_history: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "config": asdict(config),
            "compressor_state_dict": compressor.state_dict(),
            "atom_decoder_state_dict": atom_decoder.state_dict(),
            "lattice_decoder_state_dict": lattice_decoder.state_dict(),
            "composition_decoder_state_dict": composition_decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_history": train_history,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    compressor: VAEAtomCompressor,
    atom_decoder: DDPNAtomCountDecoder,
    lattice_decoder: LatticeDecoder,
    composition_decoder: CompositionDecoder,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, list[dict[str, Any]]]:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    compressor.load_state_dict(ckpt["compressor_state_dict"])
    atom_decoder.load_state_dict(ckpt["atom_decoder_state_dict"])
    if "lattice_decoder_state_dict" in ckpt:
        lattice_decoder.load_state_dict(ckpt["lattice_decoder_state_dict"])
    else:
        print("Warning: checkpoint missing lattice_decoder — random init.", flush=True)
    if "composition_decoder_state_dict" in ckpt:
        composition_decoder.load_state_dict(ckpt["composition_decoder_state_dict"])
    else:
        print("Warning: checkpoint missing composition_decoder — random init.", flush=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return int(ckpt["epoch"]), list(ckpt.get("train_history", []))


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--uma-in-dir", type=Path, default=DEFAULT_UMA_IN_DIR)
    p.add_argument("--batch-label", default=DEFAULT_BATCH_LABEL)
    p.add_argument("--split-manifest", type=Path, default=None)
    p.add_argument("--resplit", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--n-max", type=int, default=N_MAX)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--ddpn-beta", type=float, default=DDPN_BETA)
    p.add_argument("--lattice-root", type=Path, default=DEFAULT_LATTICE_ROOT)
    p.add_argument(
        "--lattice-norm-mode",
        choices=("v_std", "n_std", "n_std6"),
        default="n_std6",
        help="Lattice label key: L_var_V_std, L_var_N_std, or L_var_N_std6",
    )
    p.add_argument("--w-lattice", type=float, default=W_LATTICE)
    p.add_argument("--w-composition", type=float, default=W_COMPOSITION)
    p.add_argument(
        "--uma-model",
        default=os.environ.get("UMA_MODEL", DEFAULT_UMA_MODEL),
        help="UMA checkpoint tag for input glob (e.g. uma-s-1p2 -> *_uma_s_1p2_node.pt)",
    )
    return p


def train(config: TrainConfig, args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    ddpn_beta = float(args.ddpn_beta)
    lattice_norm_mode: LatticeNormMode = args.lattice_norm_mode
    w_lattice = float(args.w_lattice)
    w_composition = float(args.w_composition)
    out_dir = config.out_root(args.out_root.expanduser().resolve())
    ckpt_dir = out_dir / "checkpoints"
    lattice_root = None if args.synthetic else args.lattice_root.expanduser().resolve()

    print(f"=== {config.run_id} ===")
    print(f"normalize_input: {config.normalize_input}")
    print(f"device: {device}  epochs: {args.epochs}  lr: {args.lr}")
    print(
        "losses: KL + attn_entropy + DDPN_N + lattice_MSE + composition_CE"
    )
    print(
        f"weights (sum≈1): w_vae={W_VAE:.4f}  w_attn={W_ATTN:.4f}  "
        f"w_atom={W_ATOM:.4f}  w_lattice={w_lattice:.4f}  w_composition={w_composition:.4f}"
    )
    print(f"DDPN beta: {ddpn_beta}")
    print(f"lattice: mode={lattice_norm_mode}")
    if lattice_root is not None:
        print(f"lattice_root: {lattice_root}")
    uma_model = str(args.uma_model)
    print(f"UMA_MODEL: {uma_model}")

    d_model = 128
    split_info: dict[str, Any] | None = None

    if args.synthetic:
        samples = generate_synthetic_dataset(n_samples=args.n_samples, seed=args.seed)
        train_s, val_s, test_s = split_samples(samples, seed=args.seed)
        print(f"synthetic: train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    else:
        uma_in = args.uma_in_dir.expanduser().resolve()
        train_s, val_s, test_s, manifest, d_model = build_uma_splits(
            uma_in_dir=uma_in,
            batch_label=args.batch_label,
            split_seed=args.seed,
            manifest_path=args.split_manifest,
            resplit=args.resplit,
            limit=args.limit,
            n_max=args.n_max,
            uma_model=uma_model,
            lattice_root=lattice_root,
            lattice_norm_mode=lattice_norm_mode,
        )
        split_info = manifest.to_dict()
        print(f"uma: d_model={d_model}  counts={manifest.counts()}")

    compressor = VAEAtomCompressor(
        d_model=d_model,
        latent_dim=LATENT_DIM,
        normalize_input=config.normalize_input,
    ).to(device)
    atom_decoder = DDPNAtomCountDecoder(latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(device)
    lattice_decoder = LatticeDecoder(latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(device)
    composition_decoder = CompositionDecoder(
        latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM
    ).to(device)
    optimizer = torch.optim.Adam(
        list(compressor.parameters())
        + list(atom_decoder.parameters())
        + list(lattice_decoder.parameters())
        + list(composition_decoder.parameters()),
        lr=args.lr,
    )
    mse_fn = nn.MSELoss()

    start_epoch = 0
    history: list[dict[str, Any]] = []
    if args.resume:
        latest = find_latest_checkpoint(ckpt_dir)
        if latest is not None:
            start_epoch, history = load_checkpoint(
                latest,
                compressor,
                atom_decoder,
                lattice_decoder,
                composition_decoder,
                optimizer,
                device,
            )
            print(f"Resumed from {latest.name} at epoch {start_epoch}")
        else:
            print("No checkpoint — training from scratch.")

    epoch_kw = dict(
        ddpn_beta=ddpn_beta,
        n_max=args.n_max,
        lattice_root=lattice_root,
        lattice_norm_mode=lattice_norm_mode,
        w_lattice=w_lattice,
        w_composition=w_composition,
        mse_fn=mse_fn,
    )

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_m = run_epoch(
            compressor,
            atom_decoder,
            lattice_decoder,
            composition_decoder,
            train_s,
            optimizer=optimizer,
            device=device,
            train=True,
            **epoch_kw,
        )
        val_m = run_epoch(
            compressor,
            atom_decoder,
            lattice_decoder,
            composition_decoder,
            val_s,
            optimizer=None,
            device=device,
            train=False,
            **epoch_kw,
        )
        record = {"epoch": epoch, "train": train_m, "val": val_m}
        history.append(record)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"epoch {epoch:03d}/{args.epochs}  "
                f"train={train_m['total']:.4f}  val={val_m['total']:.4f}  "
                f"val_ddpn={val_m['atom_ddpn_nll']:.4f}  "
                f"val_lat={val_m['lattice_mse']:.4f}  "
                f"val_comp={val_m['composition_ce']:.4f}  "
                f"val_mu={val_m['mu_mean']:.1f}  val_gamma={val_m['gamma_mean']:.2f}  "
                f"val_N_mae={val_m['n_mae']:.3f}  val_N_acc={val_m['n_exact_accuracy']:.4f}",
                flush=True,
            )

        if epoch % CHECKPOINT_EVERY == 0 or epoch == args.epochs:
            path = checkpoint_path(ckpt_dir, epoch)
            save_checkpoint(
                path,
                epoch=epoch,
                config=config,
                compressor=compressor,
                atom_decoder=atom_decoder,
                lattice_decoder=lattice_decoder,
                composition_decoder=composition_decoder,
                optimizer=optimizer,
                train_history=history,
            )
            print(f"  saved {path}", flush=True)

    test_m = run_epoch(
        compressor,
        atom_decoder,
        lattice_decoder,
        composition_decoder,
        test_s,
        optimizer=None,
        device=device,
        train=False,
        **epoch_kw,
    )
    print(
        f"\nTest: loss={test_m['total']:.4f}  "
        f"ddpn={test_m['atom_ddpn_nll']:.4f}  "
        f"lat={test_m['lattice_mse']:.4f}  "
        f"comp={test_m['composition_ce']:.4f}  "
        f"mu={test_m['mu_mean']:.1f}  gamma={test_m['gamma_mean']:.2f}  "
        f"N_mae={test_m['n_mae']:.3f}  N_acc={test_m['n_exact_accuracy']:.4f}"
    )

    manifest = {
        "run_id": config.run_id,
        "normalize_input": config.normalize_input,
        "latent_dim": LATENT_DIM,
        "d_model": d_model,
        "losses": [
            "vae_kld",
            "attn_entropy",
            "ddpn_nll",
            "lattice_mse",
            "composition_ce",
        ],
        "loss_weights": {
            "w_vae": W_VAE,
            "w_attn": W_ATTN,
            "w_atom": W_ATOM,
            "w_lattice": w_lattice,
            "w_composition": w_composition,
            "raw": {
                "w_vae": RAW_W_VAE,
                "w_attn": RAW_W_ATTN,
                "w_atom": RAW_W_ATOM,
                "w_lattice": RAW_W_LATTICE,
                "w_composition": RAW_W_COMPOSITION,
            },
        },
        "ddpn_beta": ddpn_beta,
        "lattice_root": str(lattice_root) if lattice_root else None,
        "lattice_norm_mode": lattice_norm_mode,
        "uma_model": uma_model,
        "split": split_info,
        "test_metrics": test_m,
        "checkpoint_dir": str(ckpt_dir),
    }
    manifest_path = out_dir / "train_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {manifest_path}")
    return manifest
