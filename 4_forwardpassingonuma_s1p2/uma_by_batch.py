#!/usr/bin/env python3
"""
Task 05 — UMA backbone node embeddings from Task 02 N-batches.

Reads Task 02: outputs/batches_by_N/batch_N_*/
Writes: outputs/uma_node_by_batch/batch_N_*/{stem}_uma_{model}_node.pt

Uses pretrained UMA medium (default uma-m-1p1, task odac for MOFs).
Stops at backbone.forward() — no energy / force / stress heads.

Requires: pip install fairchem-core ase  (+ HuggingFace login for weights)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

TASK_DIR = Path(__file__).resolve().parent
TASK02_DIR = TASK_DIR.parent / "02_structure_M"
DEFAULT_BATCH_DIR = TASK02_DIR / "outputs" / "batches_by_N"
DEFAULT_OUT_DIR = TASK_DIR / "outputs" / "uma_node_by_batch"

DEFAULT_BATCHES_N0_250 = [
    "N_0000_0050",
    "N_0050_0100",
    "N_0100_0150",
    "N_0150_0200",
    "N_0200_0250",
]

if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from encoder_uma_crystal import UMABackboneEncoder, UMAEncoderConfig  # noqa: E402
from uma_batch_utils import process_uma_batch  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UMA backbone node embeddings on one Task 02 N-bin"
    )
    p.add_argument("--batch-label", required=True, help="e.g. N_0000_0050")
    p.add_argument(
        "--batch-dir",
        type=Path,
        default=Path(os.environ.get("STRUCTURE_M_BATCH_DIR", str(DEFAULT_BATCH_DIR))),
        help="Task 02 batches_by_N root",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("UMA_NODE_OUT_DIR", str(DEFAULT_OUT_DIR))),
    )
    p.add_argument(
        "--model",
        default=os.environ.get("UMA_MODEL", "uma-m-1p1"),
        help="fairchem pretrained model name (uma-m-1p1 default, uma-s-1p1, ...)",
    )
    p.add_argument(
        "--task-name",
        default=os.environ.get("UMA_TASK", "odac"),
        help="UMA task head domain: odac (MOFs), omat, omc, ...",
    )
    p.add_argument(
        "--inference-settings",
        default=os.environ.get("UMA_INFERENCE_SETTINGS", "default"),
        choices=["default", "turbo", "traineval"],
    )
    p.add_argument(
        "--micro-batch-size",
        type=int,
        default=int(os.environ.get("UMA_MICRO_BATCH_SIZE", "1")),
        help="Structures per GPU forward (1 recommended for large MOFs)",
    )
    p.add_argument("--limit", type=int, default=0, help="Max structures (0 = all)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--walltime-budget-sec",
        type=float,
        default=float(os.environ.get("ENCODER_WALLTIME_BUDGET_SEC", str(47 * 3600))),
    )
    p.add_argument(
        "--device",
        default=os.environ.get("UMA_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
    )
    return p.parse_args()


def _run(args: argparse.Namespace) -> dict:
    batch_dir = args.batch_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Task 05 — UMA backbone node embeddings (Task 02 N-batch)")
    print(f"batch_label : {args.batch_label}")
    print(f"batch_dir   : {batch_dir}")
    print(f"out_dir     : {out_dir}")
    print(f"model       : {args.model}")
    print(f"task_name   : {args.task_name}")
    print(f"micro_batch : {args.micro_batch_size}")
    print(f"device      : {args.device}")

    cfg = UMAEncoderConfig(
        model_name=args.model,
        task_name=args.task_name,
        device=args.device,
        inference_settings=args.inference_settings,
    )
    t_load = time.perf_counter()
    encoder = UMABackboneEncoder(cfg)
    print(f"loaded UMA in {time.perf_counter() - t_load:.1f}s")
    print(f"cutoff      : {encoder.cutoff} A")
    print(f"max_neigh   : {encoder.max_neighbors}")

    t0 = time.perf_counter()
    result = process_uma_batch(
        batch_label=args.batch_label,
        batch_dir=batch_dir,
        out_dir=out_dir,
        encoder=encoder,
        micro_batch_size=max(1, args.micro_batch_size),
        limit=args.limit,
        overwrite=args.overwrite,
        walltime_budget_sec=args.walltime_budget_sec,
    )
    result["elapsed_total_s"] = time.perf_counter() - t0
    result["uma_model"] = args.model
    result["uma_task"] = args.task_name

    manifest_path = out_dir / f"batch_{args.batch_label}_manifest.json"
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"\n{args.batch_label}: status={result['status']} "
        f"done={result['count_done']}/{result['count_available']} "
        f"ok={result['count_ok']} skip={result['count_skipped']} err={result['count_errors']}"
    )
    print(f"manifest    : {manifest_path}")

    if result.get("error_summary"):
        print("error file  :", result.get("errors_jsonl"))
        for msg, count in sorted(
            result["error_summary"].items(), key=lambda kv: -kv[1]
        )[:3]:
            print(f"  {count}x  {msg}")

    if result["errors"]:
        raise SystemExit(1)
    return result


def run_batch(batch_label: str, extra_argv: list[str] | None = None) -> dict:
    argv = ["--batch-label", batch_label] + (extra_argv or [])
    old = sys.argv
    try:
        sys.argv = [old[0]] + argv
        return _run(parse_args())
    finally:
        sys.argv = old


def main() -> None:
    _run(parse_args())


if __name__ == "__main__":
    main()
