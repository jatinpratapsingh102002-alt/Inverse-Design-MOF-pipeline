#!/usr/bin/env python3
"""Task 05 — UMA backbone node embeddings over Task 02 N-batches."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch

from encoder_run_utils import (
    CHECKPOINT_EVERY,
    DEFAULT_WALLTIME_BUDGET_SEC,
    WalltimeGuard,
    checkpoint_path,
    load_checkpoint,
    log_progress,
    save_checkpoint,
    utc_now,
)
from encoder_uma_crystal import UMABackboneEncoder, UMAEncoderConfig
from uma_structure import (
    list_structure_npz_in_batch,
    load_structure_npz,
    record_to_ase_atoms,
    uma_node_glob,
    uma_node_out_path,
)


def count_done_outputs(npz_paths: list[Path], batch_out: Path, model_name: str) -> int:
    return sum(
        1 for p in npz_paths if uma_node_out_path(p, batch_out, model_name).is_file()
    )


def process_uma_batch(
    batch_label: str,
    batch_dir: Path,
    out_dir: Path,
    encoder: UMABackboneEncoder,
    micro_batch_size: int,
    limit: int,
    overwrite: bool,
    walltime_budget_sec: float = DEFAULT_WALLTIME_BUDGET_SEC,
) -> dict[str, Any]:
    """
    Run UMA backbone on all Task 02 .npz files in one N-bin folder.

    Resume: skip existing *_uma_node.pt unless --overwrite.
    """
    batch_out = out_dir / f"batch_{batch_label}"
    batch_out.mkdir(parents=True, exist_ok=True)

    ckpt_path = checkpoint_path(out_dir, batch_label)
    summary_path = out_dir / f"batch_{batch_label}_summary.csv"
    index_path = out_dir / f"batch_{batch_label}_index.jsonl"

    npz_paths = list_structure_npz_in_batch(batch_dir, batch_label)
    if limit:
        npz_paths = npz_paths[:limit]

    model_name = encoder.cfg.model_name
    out_glob = uma_node_glob(model_name)

    total = len(npz_paths)
    done_at_start = count_done_outputs(npz_paths, batch_out, model_name)
    prev_ckpt = load_checkpoint(ckpt_path)

    summary_fields = [
        "batch_label",
        "source_npz",
        "uma_node_pt",
        "source_cif",
        "N",
        "composition",
        "emb_dim_l0",
        "emb_shape",
        "wall_time_sec",
    ]

    errors: list[dict[str, str]] = []
    error_counts: dict[str, int] = {}
    errors_path = out_dir / f"batch_{batch_label}_errors.jsonl"
    n_ok = n_skipped = 0
    t0 = time.perf_counter()
    run_started_at = utc_now()
    last_processed_npz = ""
    stopped_for_walltime = False
    stop_status = "complete"

    state: dict[str, Any] = {
        "batch_label": batch_label,
        "status": "running",
        "run_started_at": run_started_at,
        "batch_dir": str(batch_dir),
        "out_dir": str(out_dir),
        "count_available": total,
        "count_done_at_start": done_at_start,
        "count_ok_this_run": 0,
        "count_skipped_this_run": 0,
        "count_errors": 0,
        "last_processed_npz": "",
        "last_chunk_end_idx": 0,
        "walltime_budget_sec": walltime_budget_sec,
        "overwrite": overwrite,
        "encoder": "uma_backbone",
        "uma_model": encoder.cfg.model_name,
        "uma_task": encoder.cfg.task_name,
        "previous_checkpoint": prev_ckpt,
    }

    def snapshot(status: str) -> dict[str, Any]:
        done_now = count_done_outputs(npz_paths, batch_out, model_name)
        return {
            **state,
            "status": status,
            "count_done": done_now,
            "count_ok_this_run": n_ok,
            "count_skipped_this_run": n_skipped,
            "count_errors": len(errors),
            "last_processed_npz": last_processed_npz,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "resume_hint": (
                f"Resubmit same job (skip existing {out_glob}). "
                f"Progress: {done_now}/{total}"
            ),
        }

    guard = WalltimeGuard(walltime_budget_sec, ckpt_path, snapshot)
    guard.install_handlers()
    save_checkpoint(ckpt_path, snapshot("running"))

    if prev_ckpt:
        print(
            f"[resume] checkpoint found: {done_at_start}/{total} already have {out_glob} "
            f"(prev status={prev_ckpt.get('status', '?')})"
        )
    if walltime_budget_sec > 0:
        print(f"[walltime] budget={walltime_budget_sec:.0f}s ({walltime_budget_sec/3600:.1f}h)")

    try:
        index_mode = "a" if index_path.is_file() and not overwrite else "w"
        summary_mode = "a" if summary_path.is_file() and not overwrite else "w"
        write_summary_header = summary_mode == "w" or not summary_path.is_file()
        errors_mode = "a" if errors_path.is_file() and not overwrite else "w"

        def record_error(npz_path: Path, exc: Exception) -> None:
            msg = f"{type(exc).__name__}: {exc}"
            errors.append(
                {
                    "batch": batch_label,
                    "source_npz": str(npz_path),
                    "error": msg,
                }
            )
            error_counts[msg] = error_counts.get(msg, 0) + 1
            if len(errors) <= 5:
                print(f"  [encode error] {npz_path.name}: {msg}", flush=True)

        with summary_path.open(summary_mode, newline="", encoding="utf-8") as sum_fh, index_path.open(
            index_mode, encoding="utf-8"
        ) as index_fh, errors_path.open(errors_mode, encoding="utf-8") as err_fh:
            writer = csv.DictWriter(sum_fh, fieldnames=summary_fields)
            if write_summary_header:
                writer.writeheader()

            idx = 0
            micro_batch_size = max(1, micro_batch_size)
            while idx < len(npz_paths):
                if guard.should_stop():
                    stopped_for_walltime = guard.time_exceeded()
                    stop_status = "walltime_exit" if stopped_for_walltime else "interrupted"
                    break

                chunk = npz_paths[idx : idx + micro_batch_size]
                idx += len(chunk)
                state["last_chunk_end_idx"] = idx

                pending: list[tuple[Path, Any, Path]] = []
                for npz_path in chunk:
                    out_pt = uma_node_out_path(npz_path, batch_out, model_name)
                    if out_pt.is_file() and not overwrite:
                        n_skipped += 1
                        continue
                    try:
                        record = load_structure_npz(npz_path)
                        atoms = record_to_ase_atoms(record)
                        pending.append((npz_path, (record, atoms), out_pt))
                    except Exception as exc:
                        record_error(npz_path, exc)
                        err_fh.write(
                            json.dumps(
                                {
                                    "batch": batch_label,
                                    "source_npz": str(npz_path),
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                            + "\n"
                        )

                if not pending:
                    log_progress(batch_label, idx, total, t0)
                    if n_ok and (n_ok + n_skipped) % CHECKPOINT_EVERY == 0:
                        save_checkpoint(ckpt_path, snapshot("running"))
                    continue

                if guard.remaining() <= 60 and walltime_budget_sec > 0:
                    print("[walltime] <60s left — stopping before PBS kill")
                    stopped_for_walltime = True
                    stop_status = "walltime_exit"
                    idx -= len(chunk)
                    break

                t1 = time.perf_counter()
                try:
                    atoms_list = [item[1][1] for item in pending]
                    emb_list = encoder.encode_atoms_list(atoms_list)
                    wall = (time.perf_counter() - t1) / max(len(pending), 1)

                    for (npz_path, (record, _), out_pt), emb in zip(pending, emb_list):
                        if emb.node_emb_l0.shape[0] != record.N:
                            raise RuntimeError(
                                f"embedding atoms {emb.node_emb_l0.shape[0]} != N={record.N}"
                            )
                        payload = {
                            "node_emb": emb.node_emb,
                            "node_emb_l0": emb.node_emb_l0,
                            "emb_shape": emb.emb_shape,
                            "emb_dim_l0": emb.emb_dim_l0,
                            "batch_label": batch_label,
                            "source_npz": str(npz_path),
                            "source_cif": record.source_cif,
                            "N": record.N,
                            "composition": record.composition,
                            "uma_model": encoder.cfg.model_name,
                            "task_name": encoder.cfg.task_name,
                            "cutoff": encoder.cutoff,
                            "max_neighbors": encoder.max_neighbors,
                        }
                        torch.save(payload, out_pt)
                        last_processed_npz = str(npz_path)
                        row = {
                            "batch_label": batch_label,
                            "source_npz": str(npz_path),
                            "uma_node_pt": str(out_pt),
                            "source_cif": record.source_cif,
                            "N": record.N,
                            "composition": record.composition,
                            "emb_dim_l0": emb.emb_dim_l0,
                            "emb_shape": str(emb.emb_shape),
                            "wall_time_sec": round(wall, 4),
                        }
                        writer.writerow(row)
                        index_fh.write(json.dumps(row) + "\n")
                        n_ok += 1
                except Exception as exc:
                    for npz_path, _, _ in pending:
                        record_error(npz_path, exc)
                        err_fh.write(
                            json.dumps(
                                {
                                    "batch": batch_label,
                                    "source_npz": str(npz_path),
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                            + "\n"
                        )

                log_progress(batch_label, idx, total, t0)
                if (n_ok + n_skipped) % CHECKPOINT_EVERY == 0:
                    save_checkpoint(ckpt_path, snapshot("running"))

    finally:
        guard.restore_handlers()

    elapsed = time.perf_counter() - t0
    done_final = count_done_outputs(npz_paths, batch_out, model_name)
    final_status = stop_status if stopped_for_walltime else (
        "complete" if done_final >= total else "partial"
    )
    if errors and final_status == "complete":
        final_status = "complete_with_errors"

    if error_counts:
        print("\nTop encode errors:")
        for msg, count in sorted(error_counts.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  {count}x  {msg}")

    result = {
        "batch_label": batch_label,
        "status": final_status,
        "count_ok": n_ok,
        "count_skipped": n_skipped,
        "count_done": done_final,
        "count_available": total,
        "count_errors": len(errors),
        "summary_csv": str(summary_path),
        "index_jsonl": str(index_path),
        "checkpoint": str(ckpt_path),
        "elapsed_s": elapsed,
        "walltime_budget_sec": walltime_budget_sec,
        "stopped_for_walltime": stopped_for_walltime,
        "resume_hint": snapshot(final_status)["resume_hint"],
        "errors": errors[:50],
        "errors_truncated": max(0, len(errors) - 50),
        "errors_jsonl": str(errors_path),
        "error_summary": error_counts,
    }
    save_checkpoint(ckpt_path, {**snapshot(final_status), **result})

    if stopped_for_walltime:
        print(f"\n[walltime] stopped early — {done_final}/{total} done. Resubmit same job to resume.")
        print(f"[checkpoint] {ckpt_path}")

    return result
