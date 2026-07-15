"""PRAGYA / offline UMA environment — call before loading fairchem."""
from __future__ import annotations

import os
from pathlib import Path

CKPT_REL = Path("wheels/uma/hf_cache/models/facebook/UMA/checkpoints")
UMA_REPO_SUBDIR = Path("models/facebook/UMA/checkpoints")


def resolve_uma_checkpoint(model_name: str, stepwise_root: Path | None = None) -> Path | None:
    """Find uma-{m,s}-*.pt offline (wheels snapshot, fairchem cache, HF tree)."""
    home = Path.home()
    scratch = Path(os.environ.get("SCRATCH", str(home / "~scratch")))
    rel = Path(f"{model_name}.pt")

    roots: list[Path] = []
    if stepwise_root is not None:
        roots.append(Path(stepwise_root))
    for env_key in ("STEPWISE_ROOT", "STEPWISE"):
        raw = os.environ.get(env_key)
        if raw:
            roots.append(Path(os.path.expanduser(raw)))
    roots.append(
        scratch
        / "Jatin"
        / "Proj1"
        / "Newpipeline"
        / "cdvae_crystal_diffusion_vae"
        / "cdvae_stepwise"
    )

    candidates: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        p = (root / CKPT_REL / rel).resolve()
        key = str(p)
        if key not in seen:
            seen.add(key)
            candidates.append(p)

    cache = os.environ.get("FAIRCHEM_CACHE_DIR", str(scratch / "huggingface" / "fairchem"))
    cache = Path(os.path.expanduser(cache))
    for base in (
        cache,
        scratch / "huggingface" / "fairchem",
        Path(os.environ.get("HF_HOME", str(scratch / "huggingface"))) / "models" / "facebook" / "UMA",
        home / "~scratch" / "huggingface" / "models" / "facebook" / "UMA",
    ):
        base = Path(os.path.expanduser(base))
        direct = base / "checkpoints" / rel
        if str(direct) not in seen:
            seen.add(str(direct))
            candidates.append(direct)
        repo = base / "models--facebook--UMA" / "snapshots"
        if repo.is_dir():
            for snap in repo.iterdir():
                ck = snap / "checkpoints" / rel
                if str(ck) not in seen:
                    seen.add(str(ck))
                    candidates.append(ck)

    for cand in candidates:
        if cand.is_file():
            return cand

    for search_root in (scratch, home / "~scratch"):
        if not search_root.is_dir():
            continue
        for pt in search_root.rglob(rel.name):
            if pt.parent.name == "checkpoints":
                return pt
    return None


def resolve_stepwise_root(anchor_file: str | Path | None = None) -> Path:
    """Find cdvae_stepwise root; PBS -v may truncate long paths on compute nodes."""
    if anchor_file is not None:
        task_dir = Path(anchor_file).resolve().parent
        from_file = task_dir.parent.parent
        if (from_file / CKPT_REL).is_dir():
            return from_file

    scratch = Path(os.environ.get("SCRATCH", str(Path.home() / "~scratch")))
    fallback = (
        scratch
        / "Jatin"
        / "Proj1"
        / "Newpipeline"
        / "cdvae_crystal_diffusion_vae"
        / "cdvae_stepwise"
    )
    if (fallback / CKPT_REL).is_dir():
        return fallback
    if anchor_file is not None:
        return Path(anchor_file).resolve().parent.parent
    return fallback


def configure_uma_offline_env(stepwise_root: Path | str | None = None) -> str:
    """Set fairchem + huggingface offline paths (safe on login/compute nodes)."""
    home = Path.home()
    if stepwise_root is not None:
        stepwise = Path(stepwise_root)
    else:
        # Derive from caller file when possible; avoid PBS-truncated STEPWISE env.
        stepwise = Path(
            os.environ.get(
                "STEPWISE_ROOT",
                os.environ.get(
                    "STEPWISE",
                    home
                    / "~scratch"
                    / "Jatin"
                    / "Proj1"
                    / "Newpipeline"
                    / "cdvae_crystal_diffusion_vae"
                    / "cdvae_stepwise",
                ),
            )
        )
    stepwise = stepwise.resolve()
    scratch = Path(os.environ.get("SCRATCH", home / "~scratch"))

    cache = os.environ.get("FAIRCHEM_CACHE_DIR", str(scratch / "huggingface" / "fairchem"))
    cache = os.path.abspath(os.path.expanduser(cache))
    hf_home = os.environ.get("HF_HOME", str(scratch / "huggingface"))
    hf_home = os.path.abspath(os.path.expanduser(hf_home))

    os.environ["SCRATCH"] = str(scratch)
    os.environ["STEPWISE"] = str(stepwise)
    os.environ["STEPWISE_ROOT"] = str(stepwise)
    os.environ["FAIRCHEM_CACHE_DIR"] = cache
    os.environ["HF_HOME"] = hf_home
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ.get(
        "HUGGINGFACE_HUB_CACHE", str(Path(hf_home) / "hub")
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

    os.makedirs(cache, exist_ok=True)
    default_cache = home / ".cache" / "fairchem"
    try:
        if default_cache.is_symlink() or default_cache.is_file():
            default_cache.unlink()
        elif default_cache.is_dir() and not default_cache.is_symlink():
            pass  # leave real dir; fairchem uses FAIRCHEM_CACHE_DIR env
        else:
            default_cache.symlink_to(cache)
    except OSError:
        pass

    return cache
