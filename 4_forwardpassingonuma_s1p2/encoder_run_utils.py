#!/usr/bin/env python3
"""Shared Task 05 batch loop helpers (no torch_geometric dependency)."""
from __future__ import annotations

import json
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROGRESS_EVERY = int(os.environ.get("ENCODER_BATCH_PROGRESS_EVERY", "100"))
DEFAULT_WALLTIME_BUDGET_SEC = int(
    os.environ.get("ENCODER_WALLTIME_BUDGET_SEC", str(47 * 3600))
)
CHECKPOINT_EVERY = int(os.environ.get("ENCODER_CHECKPOINT_EVERY", "25"))


def checkpoint_path(out_dir: Path, batch_label: str) -> Path:
    return out_dir / f"batch_{batch_label}_checkpoint.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    state = dict(state)
    state["updated_at"] = utc_now()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def log_progress(label: str, i: int, total: int, t0: float) -> None:
    if i % PROGRESS_EVERY == 0 or i == total:
        elapsed = time.perf_counter() - t0
        rate = i / elapsed if elapsed > 0 else 0.0
        pct = 100.0 * i / total if total else 0.0
        print(f"  [{label}] {i}/{total} ({pct:.1f}%)  {rate:.2f}/s  elapsed={elapsed:.0f}s")


class WalltimeGuard:
    """Exit gracefully before PBS kills the job."""

    def __init__(self, budget_sec: float, ckpt_path: Path, get_state: Any):
        self.budget_sec = budget_sec
        self.ckpt_path = ckpt_path
        self.get_state = get_state
        self.t0 = time.perf_counter()
        self.stop_requested = False
        self._old_handlers: dict[int, Any] = {}

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def remaining(self) -> float:
        return self.budget_sec - self.elapsed()

    def time_exceeded(self) -> bool:
        return self.budget_sec > 0 and self.remaining() <= 0

    def should_stop(self) -> bool:
        return self.stop_requested or self.time_exceeded()

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        name = signal.Signals(signum).name
        print(f"\n[checkpoint] received {name} — saving progress and exiting for resume")
        self.stop_requested = True
        state = self.get_state(status=f"signal_{name.lower()}")
        save_checkpoint(self.ckpt_path, state)

    def install_handlers(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._old_handlers[sig] = signal.signal(sig, self._handle_signal)
            except (ValueError, OSError):
                pass

    def restore_handlers(self) -> None:
        for sig, handler in self._old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
