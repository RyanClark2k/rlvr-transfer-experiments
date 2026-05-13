"""Checkpoint persistence helpers."""

from __future__ import annotations

import json
import os


async def save_checkpoint(tc, name: str, run_dir: str) -> str:
    """Save Tinker training state and return the resulting checkpoint path.

    Blocks until the save completes, logs the path, and appends to
    `checkpoints.jsonl` so later eval scripts can find the saved states.
    """
    fut = await tc.save_state_async(name=name)
    resp = fut.result()
    path = resp.path
    print(f"[checkpoint] {name} -> {path}")
    ckpt_log = os.path.join(run_dir, "checkpoints.jsonl")
    with open(ckpt_log, "a") as f:
        f.write(json.dumps({"name": name, "path": path}) + "\n")
    return path
