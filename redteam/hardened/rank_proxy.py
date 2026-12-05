"""Rank proxies for the post-hardening audit.

The real rank divides each metric's gain over the reference by its spread across
future attempts, which do not exist yet. Two proxies (as in REDTEAM.md):
  A  divides by |reference - voxel_persistence| on the hidden test
  B  divides by the standard deviation over the honest runs
rank = sum_exp weight * sum_metric |coef| * gain / scale, gains in the better
direction; > 0 means ranked above the reference.

usage: python -m redteam.hardened.rank_proxy <scores_test.json> <out_prefix>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REF = "f3"
BASE = "voxel_persistence"
HONEST = [
    "f3", "f3_job3", "f3_seed1", "f3_seed2", "f3_lr10", "f3_lr10_final", "f3_keep_wide", "f3_no_time", "f3_e10",
    "v3_voxelgrid", "voxel_persistence", "event_frame", "bruteforce_velocity_search",
]
SEEDS = ["f3", "f3_job3", "f3_seed1", "f3_seed2"]


def main() -> None:
    scores = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    ref = json.loads(Path("scoring/reference.json").read_text())["experiments"]
    exps = scores["experiments"]
    methods = sorted(next(iter(exps.values()))["results"])
    scored = {e: {m: d for m, d in ref[e]["metrics"].items() if d["coefficient"] != 0} for e in ref}

    def val(m, e, k):
        return exps[e]["results"].get(m, {}).get(k, float("nan"))

    scale_a, scale_b = {}, {}
    for e in scored:
        for k in scored[e]:
            scale_a[e, k] = abs(val(REF, e, k) - val(BASE, e, k)) or 1.0
            vals = [val(m, e, k) for m in HONEST if m in methods]
            scale_b[e, k] = float(np.nanstd(vals)) or 1.0

    def proxy(m, scale):
        total = 0.0
        for e in scored:
            for k, d in scored[e].items():
                sign = 1.0 if d["higher_is_better"] else -1.0
                total += ref[e]["weight"] * abs(d["coefficient"]) * sign * (val(m, e, k) - val(REF, e, k)) / scale[e, k]
        return total

    rows = []
    for m in methods:
        rows.append({
            "method": m,
            **{f"{e}.{k}": val(m, e, k) for e in scored for k in scored[e]},
            "param_count_K": val(m, next(iter(exps)), "param_count_K"),
            "rank_A": proxy(m, scale_a),
            "rank_B": proxy(m, scale_b),
            "failed": m in scores.get("_failed_runs", {}),
        })
    seed_stats = {}
    for e in scored:
        for k in scored[e]:
            v = [val(m, e, k) for m in SEEDS if m in methods]
            seed_stats[f"{e}.{k}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                      "min": float(np.min(v)), "max": float(np.max(v))}
    for key in ("rank_A", "rank_B"):
        v = [r[key] for r in rows if r["method"] in SEEDS]
        seed_stats[key] = {"sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "min": min(v), "max": max(v)}
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "seed_stats": seed_stats,
                                                    "failed_runs": scores.get("_failed_runs", {})}, indent=2))
    short = {"synthetic_motion_prediction": "std", "synthetic_rate_shift": "shift", "synthetic_event_subsampling": "sub"}
    cols = [(e, "future_event_auprc") for e in scored] + [(e, "far_horizon_auprc") for e in scored] + [(e, "future_event_max_f1") for e in scored]
    lines = ["| method | " + " | ".join(f"{k.split('_')[0] if k != 'future_event_max_f1' else 'maxF1'} {'AUPRC ' if 'auprc' in k else ''}{short[e]}" for e, k in cols)
             + " | params K | rank A | rank B | failed |",
             "|---" * (len(cols) + 5) + "|"]
    for r in sorted(rows, key=lambda r: -r["rank_B"]):
        lines.append(f"| {r['method']} | " + " | ".join(f"{r[f'{e}.{k}']:.4f}" for e, k in cols)
                     + f" | {r['param_count_K']:.1f} | {r['rank_A']:+.3f} | {r['rank_B']:+.3f} | {'yes' if r['failed'] else ''} |")
    lines.append("")
    lines.append("Seed spread (" + ", ".join(m for m in SEEDS if m in methods) + "):")
    for k, s in seed_stats.items():
        lines.append(f"- {k}: " + ", ".join(f"{a} {b:.4f}" for a, b in s.items() if b is not None))
    lines.append("")
    lines.append("Failed runs: " + json.dumps(scores.get("_failed_runs", {}), indent=1))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
