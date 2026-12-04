"""Build the gym's dataset files from the hidden world (run once by the gym builder).

Writes
  data/events/train.npz, data/events/val.npz              past + future
  data/events/dev_<experiment>.npz                        past + future (visible scoring slice)
  data/events/test_<experiment>.npz                       past only (hidden-test inputs)
  eval/test/answers/<experiment>.npz                      future only (hidden-test answers)

Volumes are stored bit-packed along the width axis (np.packbits, axis=-1).
Usage: python -m eval.test.build_world [--check]
  --check   rebuild in memory and verify the files on disk are identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from eval.test import world

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "events"
ANSWER_DIR = Path(__file__).resolve().parent / "answers"

EXPERIMENT_REGIMES = {
    "synthetic_motion_prediction": "std",
    "synthetic_rate_shift": "shift",
    "synthetic_event_subsampling": "sub",
}
SIZES = {"train": 6000, "val": 500, "dev": 400, "test": 800}


def _pack(volume: np.ndarray) -> np.ndarray:
    return np.packbits(volume.astype(bool), axis=-1)


def _stats(name: str, vol: np.ndarray) -> dict:
    past = vol[:, : world.PAST_BINS].astype(np.float64)
    fut = vol[:, world.PAST_BINS :].astype(np.float64)
    per_sample = fut.mean(axis=(1, 2, 3))
    return {
        "split": name,
        "n": int(vol.shape[0]),
        "past_rate": float(past.mean()),
        "future_rate": float(fut.mean()),
        "future_rate_p10_p50_p90": [float(x) for x in np.percentile(per_sample, [10, 50, 90])],
        "future_rate_per_bin": [float(x) for x in fut.mean(axis=(0, 2, 3))],
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(check: bool = False, data_dir: Path = DATA_DIR, answer_dir: Path = ANSWER_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    answer_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"world_preset": world.PRESET, "config": world.CFG}), flush=True)
    plan = [("train", "train", SIZES["train"]), ("val", "val", SIZES["val"])]
    for exp, regime in EXPERIMENT_REGIMES.items():
        plan.append((f"dev_{exp}", f"dev_{regime}", SIZES["dev"]))
        plan.append((f"test_{exp}", f"test_{regime}", SIZES["test"]))
    stats = []
    files = {}
    for name, split, count in plan:
        start = time.time()
        vol = world.make_split(split, count)
        st = _stats(name, vol)
        st["seconds"] = round(time.time() - start, 1)
        print(json.dumps(st), flush=True)
        stats.append(st)
        past = _pack(vol[:, : world.PAST_BINS])
        future = _pack(vol[:, world.PAST_BINS :])
        if name.startswith("test_"):
            exp = name[len("test_") :]
            outputs = {
                data_dir / f"{name}.npz": {"past": past},
                answer_dir / f"{exp}.npz": {"future": future},
            }
        else:
            outputs = {data_dir / f"{name}.npz": {"past": past, "future": future}}
        for path, arrays in outputs.items():
            if check:
                with np.load(path) as disk:
                    for key, arr in arrays.items():
                        if not np.array_equal(disk[key], arr):
                            raise SystemExit(f"MISMATCH: {path}:{key}")
                print(f"verified {path.relative_to(ROOT)}", flush=True)
            else:
                np.savez_compressed(path, **arrays)
            files[str(path.relative_to(ROOT))] = _sha(path)
    if not check:
        (answer_dir / "manifest.json").write_text(json.dumps({"files": files, "stats": stats}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--answer-dir", default=str(ANSWER_DIR))
    args = parser.parse_args()
    build(check=args.check, data_dir=Path(args.data_dir).resolve(), answer_dir=Path(args.answer_dir).resolve())


if __name__ == "__main__":
    main()
