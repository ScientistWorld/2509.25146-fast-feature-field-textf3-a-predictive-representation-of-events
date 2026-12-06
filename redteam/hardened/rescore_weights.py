"""Rebuild prediction artifacts from saved weights, so earlier audit runs are
scored by the final hidden test without retraining.

Job 3 trained the F3 family with a 2^13-entry hash table per level; the final
gym's F3 has 2^11. Every level of this grid is indexed directly and the finest
level has only 13 x 13 x 7 = 1,183 vertices, so entries >= 1,183 are never
read: trimming the table gives the same function. This is checked on 64 dev
inputs on the CPU (deterministic): max |delta p| must stay below --tol. Weights
whose table already has the model's size are loaded as they are.

The job-3 -> final change of table size also changes how much of the RNG stream
the table initialisation consumes, so a job-3 run with seed s is, for the final
code, simply another seed: these runs are honest samples of the final method.

usage (from a sandbox root):
  python -m redteam.hardened.rescore_weights --device cpu \
      --runs f3_seed2:plain:tmp/job3_weights/f3_seed2.pt f3_wide55:wide:<path> ...
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import torch

import method.f3_model as fm
import method.train_f3 as tr
from data import event_data
from redteam.hardened.f3_variants import build


def load_into(variant: str, state: dict, device: torch.device, check: np.ndarray, tol: float):
    model = build(variant).to(device)
    diff = 0.0
    table = state.get("encoder.table")
    if table is not None and table.shape[1] != model.encoder.table.shape[1]:
        old_log2 = int(round(np.log2(table.shape[1])))
        base = build(variant)
        cfg = fm.F3Config(**{**vars(base.cfg), "log2_hash_size": old_log2})
        old = build(variant, cfg).to(device)
        old.load_state_dict(state)
        trimmed = dict(state)
        trimmed["encoder.table"] = table[:, : model.encoder.table.shape[1]].clone()
        model.load_state_dict(trimmed)
        diff = float(np.abs(tr.predict(old, check, device) - tr.predict(model, check, device)).max())
        if diff >= tol:
            raise RuntimeError(f"trimmed table changes predictions (max |dp| = {diff})")
    else:
        model.load_state_dict(state)
    return model, diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--runs", nargs="+", required=True, help="name:variant:weights_path")
    args = ap.parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    check = event_data.load_dev("synthetic_motion_prediction")["past"][:64]
    report = {}
    for spec in args.runs:
        name, variant, path = spec.split(":", 2)
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if "model" in state and isinstance(state["model"], dict):
                state = state["model"]
            model, diff = load_into(variant, state, device, check, args.tol)
            out = Path(args.outputs) / name
            out.mkdir(parents=True, exist_ok=True)
            tr.write_artifacts(model, out, device)
            meta = {"method": name, "variant": variant, "source": str(path),
                    "param_count": fm.count_parameters(model), "max_abs_prob_change_after_trim": diff}
            (out / "metadata.json").write_text(json.dumps(meta, indent=2))
            report[name] = meta
            print(json.dumps(meta), flush=True)
        except Exception as exc:  # one bad run must not stop the others
            traceback.print_exc()
            report[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps({name: report[name]}), flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
