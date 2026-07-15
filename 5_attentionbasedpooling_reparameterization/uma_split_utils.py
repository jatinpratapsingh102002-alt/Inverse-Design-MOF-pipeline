#!/usr/bin/env python3
"""UMA batch listing and 70/15/15 split (UMA_MODEL-aware file glob)."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

DEFAULT_BATCH_LABEL = "N_0000_0050"
DEFAULT_UMA_MODEL = "uma-s-1p2"


def uma_model_tag(model_name: str) -> str:
    """uma-s-1p2 -> s_1p2 ; uma-m-1p1 -> m_1p1 (legacy: plain _uma_node.pt)."""
    name = model_name.strip()
    if name.startswith("uma-"):
        name = name[4:]
    return name.replace("-", "_").replace(".", "_")


def uma_node_glob(model_name: str = DEFAULT_UMA_MODEL) -> str:
    tag = uma_model_tag(model_name)
    if tag == "m_1p1":
        return "*_uma_node.pt"
    return f"*_uma_{tag}_node.pt"


def list_uma_node_pts(batch_in: Path, model_name: str | None = None) -> list[Path]:
    model = model_name or os.environ.get("UMA_MODEL", DEFAULT_UMA_MODEL)
    pattern = uma_node_glob(model)
    paths = sorted(batch_in.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"no {pattern!r} files in {batch_in} (UMA_MODEL={model!r})"
        )
    return paths


@dataclass(frozen=True)
class SplitManifest:
    batch_label: str
    split_seed: int
    train_frac: float
    val_frac: float
    test_frac: float
    uma_model: str
    splits: dict[str, list[str]]

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.splits.items()}

    def to_dict(self) -> dict[str, Any]:
        c = self.counts()
        return {
            "batch_label": self.batch_label,
            "split_seed": self.split_seed,
            "train_frac": self.train_frac,
            "val_frac": self.val_frac,
            "test_frac": self.test_frac,
            "uma_model": self.uma_model,
            "counts": c,
            "total": sum(c.values()),
            "splits": self.splits,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SplitManifest:
        return cls(
            batch_label=str(data["batch_label"]),
            split_seed=int(data["split_seed"]),
            train_frac=float(data["train_frac"]),
            val_frac=float(data["val_frac"]),
            test_frac=float(data["test_frac"]),
            uma_model=str(data.get("uma_model", DEFAULT_UMA_MODEL)),
            splits={k: list(v) for k, v in data["splits"].items()},
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SplitManifest:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def split_manifest_path(batch_in: Path, uma_model: str) -> Path:
    tag = uma_model_tag(uma_model)
    return batch_in / f"split_manifest_{tag}.json"


def split_uma_paths(
    uma_paths: list[Path],
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    batch_label: str = DEFAULT_BATCH_LABEL,
    uma_model: str = DEFAULT_UMA_MODEL,
) -> SplitManifest:
    if batch_label != DEFAULT_BATCH_LABEL:
        raise ValueError(f"only {DEFAULT_BATCH_LABEL} is supported, got {batch_label}")
    n = len(uma_paths)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen).tolist()
    n_train = int(math.floor(n * train_frac))
    n_val = int(math.floor(n * val_frac))
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    def _pick(idxs: list[int]) -> list[str]:
        return [str(uma_paths[i].resolve()) for i in idxs]

    return SplitManifest(
        batch_label=batch_label,
        split_seed=seed,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=round(1.0 - train_frac - val_frac, 6),
        uma_model=uma_model,
        splits={
            "train": _pick(train_idx),
            "val": _pick(val_idx),
            "test": _pick(test_idx),
        },
    )


def resolve_or_create_split(
    uma_paths: list[Path],
    manifest_path: Path,
    *,
    train_frac: float,
    val_frac: float,
    seed: int,
    batch_label: str,
    uma_model: str,
    resplit: bool,
) -> SplitManifest:
    if manifest_path.is_file() and not resplit:
        manifest = SplitManifest.load(manifest_path)
        expected = {str(p.resolve()) for p in uma_paths}
        saved = set(manifest.splits["train"] + manifest.splits["val"] + manifest.splits["test"])
        if saved != expected:
            raise RuntimeError(
                f"{manifest_path.name} does not match current UMA inputs "
                f"(UMA_MODEL={uma_model!r}, glob={uma_node_glob(uma_model)!r}). "
                "Delete the manifest or pass --resplit."
            )
        print(f"Loaded existing split: {manifest.counts()}", flush=True)
        return manifest

    manifest = split_uma_paths(
        uma_paths,
        train_frac=train_frac,
        val_frac=val_frac,
        seed=seed,
        batch_label=batch_label,
        uma_model=uma_model,
    )
    manifest.save(manifest_path)
    print(f"Created split (seed={seed}, model={uma_model}): {manifest.counts()}", flush=True)
    return manifest
