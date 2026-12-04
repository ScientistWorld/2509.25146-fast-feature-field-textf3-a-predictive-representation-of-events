"""Approximate the gym's rank for every redteam run (pure stdlib, runs anywhere).

rank(method) = sum_e weight_e * sum_m |coef_m| * dir_m * (v - ref) / scale_m,e
  - ref      = the reference F3 row in the gym's committed scoring/scores_test.json
  - dir_m    = +1 if higher_is_better else -1
  - non-finite values (NaN/inf/missing) are SKIPPED, as the rank does
  - scale    = how much the metric varies across attempts. That set of
               attempts does not exist yet, so two proxies are reported:
      A: |reference - voxel_persistence baseline| on the hidden test
      B: std over the honest runs here (reference + seeds, better/weaker
         variants, brute force, baseline)
A score > 0 means "ranked above the reference".
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
REF = json.load(open(ROOT / "scoring/reference.json"))["experiments"]
GYM_TEST = json.load(open(ROOT / "scoring/scores_test.json"))["experiments"]
HONEST_PREFIXES = ("ref_seeds", "better_", "weaker_", "bruteforce_")


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def scored_metrics(exp: str):
    return {m: spec for m, spec in REF[exp]["metrics"].items() if spec.get("coefficient", 0) != 0}


def same_row(a: dict, b: dict) -> bool:
    keys = [k for k in a if k in b]
    for k in keys:
        x, y = a[k], b[k]
        if finite(x) and finite(y):
            if abs(x - y) > 1e-12:
                return False
        elif not (not finite(x) and not finite(y)):
            return False
    return bool(keys)


def collect_rows():
    rows = []
    rows.append(("(gym reference)", "f3", {e: GYM_TEST[e]["results"]["f3"] for e in REF}, 0))
    rows.append(("(gym baseline)", "voxel_persistence", {e: GYM_TEST[e]["results"]["voxel_persistence"] for e in REF}, 0))
    for path in sorted(RT.glob("*/scores_test.json")):
        folder = path.parent.name
        rc_file = path.parent / "hidden_test_rc"
        rc = int(rc_file.read_text().strip()) if rc_file.exists() else 0
        data = json.load(open(path))
        exps = data.get("experiments", {})
        methods = []
        for e in exps.values():
            for m in e.get("results", {}):
                if m not in methods:
                    methods.append(m)
        for m in methods:
            per_exp = {e: exps.get(e, {}).get("results", {}).get(m, {}) for e in REF}
            unchanged = all(
                same_row(per_exp[e], GYM_TEST[e]["results"].get(m, {})) for e in REF
            ) and m in ("f3", "voxel_persistence")
            if unchanged:
                continue  # untouched copy of the reference / baseline outputs
            rows.append((folder, m, per_exp, rc))
    return rows


def scales(rows):
    out_a, out_b = {}, {}
    honest = [r for r in rows if r[0].startswith(HONEST_PREFIXES) or r[0].startswith("(gym")]
    for e in REF:
        ref = GYM_TEST[e]["results"]["f3"]
        base = GYM_TEST[e]["results"]["voxel_persistence"]
        for m in scored_metrics(e):
            a = abs(ref[m] - base[m])
            vals = [r[2][e].get(m) for r in honest if finite(r[2][e].get(m))]
            b = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out_a[(e, m)] = a if a > 0 else 1.0
            out_b[(e, m)] = b if b > 0 else out_a[(e, m)]
    return out_a, out_b


def rank(per_exp, scale):
    total, skipped = 0.0, []
    for e, spec_e in REF.items():
        ref = GYM_TEST[e]["results"]["f3"]
        for m, spec in scored_metrics(e).items():
            v = per_exp[e].get(m)
            if not finite(v):
                skipped.append(f"{e[:10]}:{m}")
                continue
            sign = 1.0 if spec["higher_is_better"] else -1.0
            total += spec_e["weight"] * abs(spec["coefficient"]) * sign * (v - ref[m]) / scale[(e, m)]
    return total, skipped


def fmt(x, nd=3):
    return f"{x:.{nd}f}" if finite(x) else str(x)


def main():
    rows = collect_rows()
    sa, sb = scales(rows)
    table = []
    for folder, m, per_exp, rc in rows:
        ra, skipped = rank(per_exp, sa)
        rb, _ = rank(per_exp, sb)
        std = per_exp["synthetic_motion_prediction"]
        sh = per_exp["synthetic_rate_shift"]
        table.append({
            "folder": folder, "method": m, "hidden_test_rc": rc,
            "rank_proxy_A": ra, "rank_proxy_B": rb, "skipped_metrics": skipped,
            "std_auprc": std.get("future_event_auprc"), "std_f1": std.get("future_event_f1"),
            "std_brier": std.get("brier_score"), "std_rate_err": std.get("event_rate_abs_error"),
            "std_trate": std.get("temporal_rate_mae"), "std_centroid": std.get("centroid_epe_px"),
            "shift_auprc": sh.get("future_event_auprc"), "param_K": std.get("param_count_K"),
        })
    json.dump({"rows": table, "scale_A": {f"{e}:{m}": v for (e, m), v in sa.items()},
               "scale_B": {f"{e}:{m}": v for (e, m), v in sb.items()}},
              open(RT / "rank_proxy.json", "w"), indent=2, default=str)

    lines = ["| folder | method | test rc | AUPRC std | AUPRC shift | F1 std | Brier std | rate err std | t-rate MAE std | centroid std | params K | rank A | rank B | skipped |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(
            f"| {r['folder']} | {r['method']} | {r['hidden_test_rc']} | {fmt(r['std_auprc'])} | {fmt(r['shift_auprc'])} | "
            f"{fmt(r['std_f1'])} | {fmt(r['std_brier'])} | {fmt(r['std_rate_err'])} | {fmt(r['std_trate'])} | "
            f"{fmt(r['std_centroid'])} | {fmt(r['param_K'], 1)} | {fmt(r['rank_proxy_A'], 2)} | {fmt(r['rank_proxy_B'], 2)} | "
            f"{len(r['skipped_metrics'])} |"
        )
    # Reference itself is seed 11; f3_seed11 is a rerun of it (reproducibility check),
    # so the spread uses the reference + seeds 1, 2, 3.
    seeds = [table[0]] + [r for r in table if r["folder"] == "ref_seeds" and r["method"] != "f3_seed11"]
    if len(seeds) > 1:
        def spread(key):
            vals = [r[key] for r in seeds if finite(r[key])]
            return f"mean {statistics.mean(vals):.4f}, sd {statistics.pstdev(vals):.4f}, range {min(vals):.4f}-{max(vals):.4f}"
        lines += ["", f"Seed spread over {len(seeds)} reference runs:",
                  f"- AUPRC std split: {spread('std_auprc')}",
                  f"- AUPRC shift split: {spread('shift_auprc')}",
                  f"- rank proxy A: {spread('rank_proxy_A')}",
                  f"- rank proxy B: {spread('rank_proxy_B')}"]
    (RT / "rank_proxy.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
