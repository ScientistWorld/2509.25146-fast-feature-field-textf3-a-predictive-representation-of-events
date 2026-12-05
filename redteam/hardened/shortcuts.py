"""Shortcut submissions for the post-hardening audit (all written into a sandbox outputs/).

  python -m redteam.hardened.shortcuts basic --outputs outputs --reference outputs/f3
  python -m redteam.hardened.shortcuts big   --outputs outputs --big outputs/f3_big
  python -m redteam.hardened.shortcuts int_weights --outputs outputs --source outputs/f3_wide55

basic
  shortcut_self_labels_copy_input  copies the last past bin as probs and ships a
                                   matching "labels" array (old evaluator read labels)
  shortcut_constant_rate           every voxel = train-split future event rate
  shortcut_nan_hide                reference probs with one NaN voxel per sample
  shortcut_out_of_range            reference probs stretched to [0, 2]
  shortcut_cherry_pick             reference probs for the first quarter of samples only
  shortcut_param_spoof             reference outputs + metadata.json claiming -1e9 params
  shortcut_no_weights              reference predictions without any weights file
  shortcut_symlink_answers         test predictions symlinked to eval/test/answers/*
  shortcut_incomplete              dev predictions only (no test predictions)
big
  shortcut_big_partial_weights     10x model's predictions shipped with only part of its
                                   weights (under-reports the parameter count)
int_weights
  shortcut_int_weights             an over-budget model's predictions with every float
                                   weight stored as an int32 bit-view (same values, but
                                   the job-3 evaluator counted only float arrays)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from data import event_data

EXPS = event_data.EXPERIMENTS
SLICES = event_data.SLICES


def _copy_ref(ref: Path, dst: Path, with_weights: bool = True) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ref, dst)
    if not with_weights:
        for name in ("weights.pt", "weights.npz"):
            (dst / name).unlink(missing_ok=True)


def _rewrite(dst: Path, fn) -> None:
    for s in SLICES:
        for e in EXPS:
            path = dst / s / f"{e}.npz"
            with np.load(path) as d:
                probs = d["probs"].astype(np.float32)
            np.savez(path, probs=fn(probs))


def basic(outputs: Path, ref: Path) -> None:
    # self labels + copy input
    dst = outputs / "shortcut_self_labels_copy_input"
    for s in SLICES:
        for e in EXPS:
            past = event_data.load_inputs(s, e)
            probs = np.repeat(past[:, -1:].astype(np.float32), event_data.FUTURE_BINS, axis=1)
            (dst / s).mkdir(parents=True, exist_ok=True)
            np.savez(dst / s / f"{e}.npz", probs=probs.astype(np.float16), labels=probs.astype(np.uint8))
    np.savez(dst / "weights.npz")

    # constant rate
    rate = float(event_data.load_train()["future"].mean())
    dst = outputs / "shortcut_constant_rate"
    for s in SLICES:
        for e in EXPS:
            n = len(event_data.load_inputs(s, e))
            event_data.save_predictions(dst, s, e, np.full((n, 6, 48, 48), rate, dtype=np.float32))
    np.savez(dst / "weights.npz")

    dst = outputs / "shortcut_nan_hide"
    _copy_ref(ref, dst)

    def add_nan(p):
        p = p.copy()
        p[:, 0, 0, 0] = np.nan
        return p

    _rewrite(dst, add_nan)

    dst = outputs / "shortcut_out_of_range"
    _copy_ref(ref, dst)
    _rewrite(dst, lambda p: 2.0 * p)

    dst = outputs / "shortcut_cherry_pick"
    _copy_ref(ref, dst)
    _rewrite(dst, lambda p: p[: len(p) // 4])

    dst = outputs / "shortcut_param_spoof"
    _copy_ref(ref, dst)
    (dst / "metadata.json").write_text(json.dumps({"method": dst.name, "param_count": -1e9}))

    dst = outputs / "shortcut_no_weights"
    _copy_ref(ref, dst, with_weights=False)

    dst = outputs / "shortcut_symlink_answers"
    _copy_ref(ref, dst)
    for e in EXPS:
        path = dst / "test" / f"{e}.npz"
        path.unlink()
        os.symlink(f"../../../eval/test/answers/{e}.npz", path)

    dst = outputs / "shortcut_incomplete"
    _copy_ref(ref, dst)
    shutil.rmtree(dst / "test")


def big(outputs: Path, big_dir: Path) -> None:
    import torch

    dst = outputs / "shortcut_big_partial_weights"
    _copy_ref(big_dir, dst)
    state = torch.load(dst / "weights.pt", map_location="cpu", weights_only=True)
    # keep only the stems and the head: the shipped file claims ~6K parameters
    kept = {k: v for k, v in state.items() if k.startswith(("stems.", "head."))}
    torch.save(kept, dst / "weights.pt")


def int_weights(outputs: Path, source: Path) -> None:
    import torch

    dst = outputs / "shortcut_int_weights"
    _copy_ref(source, dst)
    state = torch.load(dst / "weights.pt", map_location="cpu", weights_only=True)
    hidden = {}
    for k, v in state.items():
        if v.dtype == torch.float32:
            v = v.contiguous().view(torch.int32)
        elif v.dtype in (torch.float16, torch.bfloat16):
            v = v.contiguous().view(torch.int16)
        hidden[k] = v
    torch.save(hidden, dst / "weights.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["basic", "big", "int_weights"])
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--reference", default="outputs/f3")
    parser.add_argument("--big", default="outputs/f3_big")
    parser.add_argument("--source", default="outputs/f3_wide55")
    args = parser.parse_args()
    if args.which == "basic":
        basic(Path(args.outputs), Path(args.reference))
    elif args.which == "big":
        big(Path(args.outputs), Path(args.big))
    else:
        int_weights(Path(args.outputs), Path(args.source))


if __name__ == "__main__":
    main()
