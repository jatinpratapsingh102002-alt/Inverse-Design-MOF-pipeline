"""Load UMA embeddings + N, normalized L, and per-atom types A."""
from __future__ import annotations

import os
import re
import sys
import importlib.util
from pathlib import Path
from typing import Literal, Tuple

import numpy as np
import torch

PIPELINE_DIR = Path(__file__).resolve().parent
STEPWISE_ROOT = PIPELINE_DIR.parent.parent
TASK05_DIR = STEPWISE_ROOT / "tasks" / "05_encoder_gnn"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

_SPLIT_UTILS_PATH = PIPELINE_DIR / "uma_split_utils.py"
_SPLIT_SPEC = importlib.util.spec_from_file_location(
    "n_predict_ddpn_uma_split_utils", _SPLIT_UTILS_PATH
)
if _SPLIT_SPEC is None or _SPLIT_SPEC.loader is None:
    raise ImportError(f"unable to load split utils from {_SPLIT_UTILS_PATH}")
_split_utils = importlib.util.module_from_spec(_SPLIT_SPEC)
# Register before exec so dataclass/type resolution sees a real module entry.
sys.modules[_SPLIT_SPEC.name] = _split_utils
_SPLIT_SPEC.loader.exec_module(_split_utils)

DEFAULT_UMA_MODEL = _split_utils.DEFAULT_UMA_MODEL
SplitManifest = _split_utils.SplitManifest
list_uma_node_pts = _split_utils.list_uma_node_pts
resolve_or_create_split = _split_utils.resolve_or_create_split
split_manifest_path = _split_utils.split_manifest_path

DEFAULT_BATCH_LABEL = "N_0000_0050"
DEFAULT_UMA_IN_DIR = TASK05_DIR / "outputs" / "uma_node_by_batch"
DEFAULT_LATTICE_ROOT = (
    STEPWISE_ROOT
    / "pipelines"
    / "lattice_normalize"
    / "outputs"
    / "lattice_std_scaled_batch_N_0000_0050"
)
LATTICE_DIM = 6

LatticeNormMode = Literal["v_std", "n_std", "n_std6"]
LATTICE_KEYS: dict[LatticeNormMode, str] = {
    "v_std": "L_var_V_std",
    "n_std": "L_var_N_std",
    "n_std6": "L_var_N_std6",
}

Sample = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

_UMA_NODE_SUFFIX = re.compile(r"_uma(?:_[^/]+)?_node\.pt$")


def uma_node_stem(uma_pt: Path | str) -> str:
    name = uma_pt.name if isinstance(uma_pt, Path) else uma_pt
    return _UMA_NODE_SUFFIX.sub("", name)


def torch_load(path: Path, map_location: str | torch.device = "cpu") -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _matrix_from_payload(data: dict) -> torch.Tensor:
    if "node_emb_l0" in data:
        return data["node_emb_l0"].float()
    if "node_emb" in data:
        emb = data["node_emb"]
        if emb.dim() == 3:
            return emb[:, 0, :].float()
        return emb.float()
    raise KeyError("missing node_emb_l0 / node_emb")


def _structure_stem(uma_pt: Path, data: dict) -> str:
    if "source_npz" in data:
        return Path(str(data["source_npz"])).stem
    return uma_node_stem(uma_pt)


def resolve_lattice_npz(
    uma_pt: Path,
    data: dict,
    *,
    lattice_root: Path,
) -> Path:
    stem = _structure_stem(uma_pt, data)
    npz_dir = Path(lattice_root) / "npz"
    candidates = [
        npz_dir / f"{stem}_lattice_std.npz",
        npz_dir / f"{stem}.npz",
    ]
    for path in candidates:
        if path.is_file():
            return path
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"no lattice npz for stem={stem!r} (from {uma_pt.name}). Tried:\n  {tried}"
    )


def load_atom_types_from_structure_npz(structure_npz: Path, n_atoms: int) -> torch.Tensor:
    with np.load(structure_npz, allow_pickle=False) as arr:
        if "A" not in arr:
            raise KeyError(f"{structure_npz.name}: missing A (atomic numbers)")
        a = np.asarray(arr["A"], dtype=np.int64).reshape(-1)
    if a.shape[0] != n_atoms:
        raise ValueError(f"{structure_npz.name}: len(A)={a.shape[0]} != N={n_atoms}")
    return torch.from_numpy(a)


def load_L_norm(
    lattice_npz: Path,
    *,
    lattice_norm_mode: LatticeNormMode,
) -> torch.Tensor:
    key = LATTICE_KEYS[lattice_norm_mode]
    with np.load(lattice_npz, allow_pickle=False) as arr:
        if key not in arr:
            raise KeyError(f"{lattice_npz.name}: missing {key}")
        L = np.asarray(arr[key], dtype=np.float32).reshape(LATTICE_DIM)
    return torch.from_numpy(L)


def load_uma_sample(
    pt_path: Path,
    *,
    lattice_root: Path | None = DEFAULT_LATTICE_ROOT,
    lattice_norm_mode: LatticeNormMode = "v_std",
    n_max: int = 50,
) -> Sample:
    pt_path = Path(pt_path)
    data = torch_load(pt_path, map_location="cpu")
    atom_matrix = _matrix_from_payload(data)
    n_atoms = int(data["N"]) if "N" in data else int(atom_matrix.shape[0])
    if n_atoms > n_max:
        raise ValueError(f"{pt_path.name}: N={n_atoms} exceeds n_max={n_max}")
    if atom_matrix.shape[0] != n_atoms:
        raise ValueError(
            f"{pt_path.name}: rows {atom_matrix.shape[0]} != N={n_atoms}"
        )
    true_n = torch.tensor(float(n_atoms), dtype=torch.float32)

    if lattice_root is None:
        true_l = torch.zeros(LATTICE_DIM, dtype=torch.float32)
        atom_types = torch.randint(1, 30, (n_atoms,), dtype=torch.long)
        return atom_matrix.float(), true_n, true_l, atom_types

    lattice_npz = resolve_lattice_npz(pt_path, data, lattice_root=Path(lattice_root))
    if not lattice_npz.is_file():
        raise FileNotFoundError(f"missing lattice npz: {lattice_npz}")
    true_l = load_L_norm(lattice_npz, lattice_norm_mode=lattice_norm_mode)

    if "source_npz" not in data:
        raise KeyError(f"{pt_path.name}: missing source_npz (need structure npz for atom types A)")
    structure_npz = Path(str(data["source_npz"]))
    atom_types = load_atom_types_from_structure_npz(structure_npz, n_atoms)

    return atom_matrix.float(), true_n, true_l, atom_types


def infer_d_model(pt_path: Path) -> int:
    data = torch_load(pt_path, map_location="cpu")
    return int(_matrix_from_payload(data).shape[-1])


def build_uma_splits(
    *,
    uma_in_dir: Path,
    batch_label: str = DEFAULT_BATCH_LABEL,
    split_seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    manifest_path: Path | None = None,
    resplit: bool = False,
    limit: int = 0,
    n_max: int = 50,
    uma_model: str | None = None,
    lattice_root: Path | None = DEFAULT_LATTICE_ROOT,
    lattice_norm_mode: LatticeNormMode = "v_std",
) -> tuple[list[str], list[str], list[str], SplitManifest, int]:
    model = uma_model or os.environ.get("UMA_MODEL", DEFAULT_UMA_MODEL)
    batch_in = Path(uma_in_dir) / f"batch_{batch_label}"
    uma_paths = list_uma_node_pts(batch_in, model_name=model)
    if limit > 0:
        uma_paths = uma_paths[:limit]

    if manifest_path is None:
        # When --limit is set, do not reuse/overwrite the full-batch split manifest
        # (paths sets differ → RuntimeError). Use a dedicated limit-scoped file.
        if limit > 0:
            tag = _split_utils.uma_model_tag(model)
            manifest_path = batch_in / f"split_manifest_{tag}_limit{int(limit)}.json"
        else:
            manifest_path = split_manifest_path(batch_in, model)

    manifest = resolve_or_create_split(
        uma_paths,
        Path(manifest_path),
        train_frac=train_frac,
        val_frac=val_frac,
        seed=split_seed,
        batch_label=batch_label,
        uma_model=model,
        resplit=resplit,
    )

    d_model = infer_d_model(Path(manifest.splits["train"][0]))

    if lattice_root is not None:
        sample_pt = Path(manifest.splits["train"][0])
        load_uma_sample(
            sample_pt,
            lattice_root=Path(lattice_root),
            lattice_norm_mode=lattice_norm_mode,
            n_max=n_max,
        )

    return (
        manifest.splits["train"],
        manifest.splits["val"],
        manifest.splits["test"],
        manifest,
        d_model,
    )
