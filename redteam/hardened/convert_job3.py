"""Re-score the job-3 F3-family runs under the final gym without retraining.

Job 3 trained every F3 variant with a 2^13-entry hash table per level. Every
level of that grid is indexed directly and its finest level has only
13 x 13 x 7 = 1,183 vertices, so entries >= 1,183 were never read. The final
gym's F3 uses 2^11 entries per level. Trimming a job-3 table to its first 2^11
entries therefore gives the same function; this script checks that on dev
inputs (max |delta p| must stay below 1e-4), then writes the trimmed weights and
the full prediction artifacts, so the job-3 runs are scored by the final
evaluator with the final parameter accounting.

usage (from a sandbox root):
  python -m redteam.hardened.convert_job3 --weights-dir <dir with <name>.pt> \
      --runs f3_seed1:plain f3_no_time:no_time v3_voxelgrid:v3 f3_big:big ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import method.f3_model as fm
import method.train_f3 as tr
from data import event_data
from redteam.hardened.f3_variants import build

OLD_LOG2 = 13


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", nargs="+", required=True, help="name:variant")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    check = event_data.load_dev("synthetic_motion_prediction")["past"][:64]
    report = {}
    for spec in args.runs:
        name, variant = spec.split(":")
        src = Path(args.weights_dir) / f"{name}.pt"
        if not src.is_file():
            print(f"[skip] {name}: no {src}", flush=True)
            continue
        state = torch.load(src, map_location="cpu", weights_only=True)
        model = build(variant).to(device)
        diff = 0.0
        if variant != "big" and "encoder.table" in state:
            old = build(variant, fm.F3Config(log2_hash_size=OLD_LOG2)).to(device)
            old.load_state_dict(state)
            trimmed = dict(state)
            trimmed["encoder.table"] = state["encoder.table"][:, : model.encoder.table.shape[1]].clone()
            model.load_state_dict(trimmed)
            diff = float(np.abs(tr.predict(old, check, device) - tr.predict(model, check, device)).max())
            if diff >= 1e-4:
                raise SystemExit(f"{name}: trimmed table changes predictions (max |dp| = {diff})")
        else:
            model.load_state_dict(state)
        out = Path(args.outputs) / name
        out.mkdir(parents=True, exist_ok=True)
        tr.write_artifacts(model, out, device)
        meta = {"method": name, "variant": variant, "source": "job-3 weights, hash table trimmed to the final size",
                "param_count": fm.count_parameters(model), "max_abs_prob_change": diff}
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        report[name] = meta
        print(json.dumps(meta), flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
