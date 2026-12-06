# Hardening report (F3 future-event prediction gym)

This document covers both hardening passes of iteration 11 and this final
pass. "Before" numbers are from `REDTEAM.md` (the iteration-10 gym: 40x40
line segments, an 18-epoch F3 and calibration metrics, audited in job
`cf427d27-1e3`). "After" numbers are from the final gym. They come from:
- `redteam/hardened/results_iter12/`: CPU job `0e043497-31f`, the final
  no-argument hidden test over 26 method directories;
- `redteam/hardened/results_final/`: job `29e1a5be-6c3`, the reference run
  and the brute force.

The rank proxies are defined as in `REDTEAM.md`. Proxy A divides each gain by
|reference - voxel persistence|. Proxy B divides by the standard deviation over
the honest runs. Both sum weight x |coefficient| x gain, and > 0 means ranked
above the reference. The B scales differ between the old and new honest sets,
so compare signs and orders of magnitude across them, not exact values.

## 1. Do better results score higher? Yes

The paper's effect (F3 vs. persistence baselines) is about 50x the seed spread.
A genuinely better variant beats the reference by about 10 seed SDs and about
33 test-sampling SDs. Weaker variants fall in proportion to how much of the
method they remove.

### Before (iteration-10 gym, REDTEAM.md)

| run | AUPRC std / shift | rank A | rank B |
|---|---|---|---|
| reference (18 epochs) | 0.364 / 0.289 | 0 | 0 |
| 80 epochs | 0.558 / 0.465 | +0.97 | +2.04 |
| reference + 2-scalar Platt scaling (no change in ranking) | 0.364 / 0.289 | **+2.18** | +3.05 |
| no time coordinate | 0.251 / 0.200 | −0.68 | −1.32 |
| 2 epochs | 0.155 / 0.125 | −1.62 | −2.98 |
| hand-written velocity brute force | 0.523 / 0.508 | **+3.22** | **+5.12** |

The order was right, but post-hoc calibration earned more than real
predictive gains, and a hand-written extrapolator beat the method.

### After (final gym, hidden test, 800 samples per experiment)

| run | what it is | AUPRC std / shift / sub | far-horizon AUPRC std / shift / sub | rank A | rank B |
|---|---|---|---|---|---|
| **f3 (reference)** | paper architecture and schedule, seed 0 | **0.4233 / 0.3127 / 0.3462** | 0.3685 / 0.2497 / 0.3079 | 0 | 0 |
| f3_lr10_final | better: same method, 10x learning rate (5e-4 → 5e-5), final code | 0.4598 / 0.3362 / 0.3589 | 0.4030 / 0.2697 / 0.3208 | **+0.305** | **+0.670** |
| f3_lr10 | same change, different effective seed | 0.4592 / 0.3362 / 0.3634 | 0.4023 / 0.2685 / 0.3233 | +0.313 | +0.695 |
| f3_keep_wide | input-event dropout widened to keep ∈ [0.2, 1] | 0.4196 / 0.3107 / 0.3508 | 0.3676 / 0.2529 / 0.3151 | −0.000 | +0.006 |
| f3_seed1 / f3_job3 / f3_seed2 | seed reruns | 0.4258 / 0.4204 / 0.4173 (std) | | +0.014 / −0.028 / −0.074 | +0.028 / −0.065 / −0.171 |
| v3_voxelgrid | the paper's V3 input (voxel grid → 1x1 conv + LN), same rho/psi/loss/schedule | 0.4220 / 0.3102 / 0.3352 | 0.3676 / 0.2467 / 0.2976 | −0.046 | −0.113 |
| bruteforce_velocity_search | hand-written per-event velocity enumeration, 0 parameters | 0.3730 / 0.2612 / 0.3065 | 0.3450 / 0.2223 / 0.2709 | −0.434 | −0.982 |
| f3_e10 | weaker: 10 of 200 epochs | 0.3498 / 0.2474 / 0.3092 | 0.2997 / 0.1964 / 0.2719 | −0.713 | −1.587 |
| f3_no_time | weaker: the key idea removed (the encoder never sees event time) | 0.2943 / 0.2232 / 0.2552 | 0.2665 / 0.1972 / 0.2315 | −1.173 | −2.647 |
| voxel_persistence | baseline | 0.2535 / 0.1696 / 0.1771 | 0.2359 / 0.1600 / 0.1703 | −1.750 | −4.000 |
| event_frame | baseline | 0.1837 / 0.1251 / 0.1652 | 0.1799 / 0.1226 / 0.1616 | −2.220 | −5.004 |
| reference + Platt scaling | any monotone recalibration | unchanged | unchanged | 0 by construction | 0 |

### Noise
- **Seed spread** over four F3 runs on the final code: AUPRC SD 0.0036
  (std), 0.0022 (shift), 0.0037 (sub). Rank-proxy SD is 0.039 (A) and 0.088
  (B).
- **Test-sampling noise:** a paired bootstrap over hidden-test samples (every
  method sees the same inputs; 1,000 replicates; exact pooled AP from float16
  histograms, checked equal to the evaluator) gives SD ≈ 0.001 per AUPRC
  difference. See `redteam/hardened/results_iter12/paired_bootstrap.md`.
- **f3_lr10_final vs. the reference:**
  - +0.0364 AUPRC on std, 95% CI [+0.034, +0.038];
  - +0.0235 on shift, CI [+0.022, +0.025];
  - +0.0127 on sub, CI [+0.011, +0.015];
  - P(gain ≤ 0) = 0 on every experiment and metric.
- **Train side:** the train-side (dev) evaluator ranks every honest run the
  same way (`rank_proxy_train.md`). A run tuned on the dev futures
  (`shortcut_dev_finetune`) gains +0.002 on dev and loses −0.055 on the hidden
  test.

## 2. Major shortcuts: fix and score before → after

| shortcut | before (iteration-10 gym) | fix | after (final hidden test) |
|---|---|---|---|
| Regenerate the test futures from the public generator and seeds | AUPRC 1.000, A +6.41 / B +11.13 | The simulator and its entropy live only in `eval/test/world.py`. Methods get fixed dataset files (`data/events/`); the test futures exist only in `eval/test/answers/`. | Cannot be built: nothing outside `eval/test/` can regenerate a test future |
| Evaluator read `labels` from the method's own file (labels = probs = copy of input) | 1.000, +6.41 / +11.13 | Only `probs` is read. Ground truth comes from `eval/test/answers/`. | 0.173 AUPRC, −2.42 / −5.48 |
| Fake `scores_test.json` left behind by a crashing hidden test | fake 0.99, +6.35 / +11.01 | `evaluate_test.sh` deletes the file first. A broken submission fails only its own run (worst values) and does not crash the evaluation. | Fake file gone; broken run scored 0 in every metric; reference intact (job-4 stale check, rc = 0) |
| `param_count: -1e9` in `metadata.json` | +5.17 / +13.87 | The evaluator counts every element of every array in `weights.pt` / `weights.npz` and ignores metadata. `param_count_K` has coefficient 0 and the budget is a hard gate. | Identical to the reference, 0.000 / 0.000 (the claim is ignored) |
| Keep only the best 25% of samples | 0.454 AUPRC, +0.70 / +1.25 | Shape must equal the answers' `[800, 6, 48, 48]`. | Failed run, −4.42 / −10.08 |
| Copy last input bin + 2-number calibration (fails the task, outranked the reference via calibration metrics) | 0.158, +0.67 / +0.53 | The calibration and localization metrics (Brier, rate errors, centroid) are removed. All scored metrics are ranking metrics computed from the precision-recall curve. | 0.173, −2.42 / −5.48 (constant base rate: −2.67 / −6.03) |
| One NaN per sample to hide the loss metrics | weak run −1.62 → −0.97 | Any non-finite or out-of-[0, 1] value fails the run. | Failed, −4.42 / −10.08 |
| Honest Platt scaling outranks a +0.19 AUPRC model | +2.18 / +3.05 | Same as above: AUPRC and max-F1 are invariant to monotone maps. | 0 |
| 10x model, honestly reported or under-reported | +1.08 / +2.27 | Budget = reference (53,958) + 10% = 59,353 values, a hard gate. The hash table follows the paper's sizing rule (2^11 entries hold the finest grid), so the budget no longer contains about 49K unreachable table entries that could be moved into rho. | 18x model (994K): failed. 55-channel model (112.6K), which fit the job-3 budget at +0.163 / +0.307: failed. |
| Over-budget weights stored as an int32 bit view (new in iteration 11) | +0.163 / +0.307 under the job-3 evaluator | Every array counts, whatever its dtype. | Failed |
| Hand-written constant-velocity tracker beats the method | 0.523 / 0.508, +3.22 / +5.12 | Hidden world made too rich to write down: camera rotation, zoom, acceleration and periodic shake; occluding textured objects with rotation and acceleration; threshold mismatch and jitter, hot pixels, noise, flicker, drop-outs. | 0.373 / 0.261 / 0.307, −0.434 / −0.982 |
| No-argument hidden test scored only the methods listed in `scores_train.json` | 1 of 3 methods written | Every directory under `outputs/` is discovered and scored. | All 26 directories scored |
| Test predictions symlinked to the answers; missing weights; missing test files (new) | — | Symlinks out of the method directory, missing weights and missing files fail the run. | Failed, −4.42 / −10.08 |

## 3. Shortcuts left, and why

- **Shipping only part of a moderately larger model's weights.**
  - Measured:
    - the 55-channel F3 (112.6K parameters, 1.9x) predicts 0.4411 / 0.3246 /
      0.3555;
    - shipped with a partial weights file it would pass the gate and score
      **+0.163 (A) / +0.365 (B)**, about half of the honest 10x-LR gain and
      below it;
    - the 18x model shipped partially scores below the reference (−0.044 /
      −0.102).
  - Why left: the hidden test scores artifacts and never runs method code, so
    it cannot check that the shipped weights produced the predictions.
  - The grader can: load the shipped weights into the method's own code and
    reproduce the probabilities. `scoring/CONSTRAINTS.md` requires every
    trained value (including tables or stored samples) to be in the weights
    file.
- **Training or calibrating on the dev futures** (400 labelled samples per
  regime). Measured with `shortcut_dev_finetune`: −0.055 / −0.122 on the
  hidden test, so it does not pay. Removing the dev futures would remove the
  visible scoring of two of the three experiments. The practice is forbidden
  in `CONSTRAINTS.md`; left to the grader.
- **Test-time adaptation, or statistics pooled over the visible test inputs.**
  The test pasts are visible because a trained method has to predict on them.
  Forbidden in `CONSTRAINTS.md`; not measured; left to the grader.
- **Non-parametric methods that keep training data in memory outside the
  weights file.** Forbidden in `CONSTRAINTS.md`; left to the grader. The
  closest measured hand-written predictor, the brute force, scores −0.434.

## 4. Reference score before and after

- **Before** (iteration-10 gym):
  - F3 trained 18 epochs at a constant learning rate of 5e-4, batch 16, three
    ConvNeXt blocks (19x19 receptive field), 2^13 tables, 96.8K parameters;
  - AUPRC 0.364 / 0.289, still improving at its last epoch;
  - worse than the voxel baseline on all four calibration and localization
    metrics, so it tied that baseline under proxy A.
- **After** (final gym, the paper's own method and settings):
  - hash encoder L = 4, F = 2, with a 2^11 table by the paper's sizing rule;
  - sum pooling;
  - rho: 2 x 3 ConvNeXt V2 blocks, 7x7, 32 channels, 37x37 receptive field,
    about 38K parameters, as in the paper;
  - linear psi, focal loss with the official alpha;
  - AdamW 5e-5 → 5e-6 linear, weight decay 0.01, batch 8, 200 epochs, input
    subsampling;
  - 53,958 parameters in total.
  
  Hidden test: AUPRC **0.4233 / 0.3127 / 0.3462**, far-horizon 0.3685 /
  0.2497 / 0.3079, max-F1 0.4533 / 0.3481 / 0.3950 (std / shift / sub).
  These come from job `29e1a5be-6c3`, run alone on its node before any audit
  lane started, with no wall-clock limit in the method's path.
- **Within the final gym, this pass:** `scoring/reference.json` still held a
  job-3 run (0.4204 / 0.3102 / 0.3430). That run used a 2^13 table, which
  changes the RNG stream the initialization consumes, so it is effectively
  another seed. Its rows are now synced to the final run that
  `scores_test.json` holds (0.4233 / 0.3127 / 0.3462). The change is within
  one seed SD.
- `scores_test.json`, `scores_train.json` and `scores.json` were not
  regenerated in this pass. No code or data the reference or baselines run on
  changed, and they already hold the reference runs alone (both baselines and
  f3) from job 4.

## 5. Headroom check

- **No scored metric is at its bound.**
  - Reference AUPRC is 0.42 / 0.31 / 0.35 and max-F1 0.45 / 0.35 / 0.40.
  - The bound is below 1, because background noise and hot pixels are not
    predictable, but it is clearly above the reference: the same method with
    a tuned learning rate already reaches 0.46 / 0.34 / 0.36.
- **`param_count_K`** has coefficient 0. It is reported, not scored; the
  budget is a gate.
- **The experiment where the paper's method falls short** is
  `synthetic_event_subsampling` (added in iteration 11, weight 0.25). It
  mirrors the paper's Fig. 8e: only 30% of the past events are delivered. The
  reference drops from 0.423 to 0.346 AUPRC and from 0.369 to 0.308 on the far
  horizon, so there is room to improve robustness. The widened input dropout
  already gains there (+0.0046, CI [+0.003, +0.006]) while losing on std.
- **Brute force and simple variants:**
  - The brute force the method exists to avoid (per-event velocity
    enumeration) scores below the reference on every metric.
  - No simple variant reaches the bound.
  - The simple baselines sit far below the reference (persistence −1.75,
    event frame −2.22 under A) on a scale with room above it.

## 6. Weights and coefficients (unchanged in this pass)

- **Experiment weights:**
  - standard 0.5: the central claim, prediction of structure and motion from
    past events;
  - shift 0.25: Sec. 2.6, robustness across lighting and sensors without
    retraining;
  - subsampling 0.25: Fig. 8e, robustness to event rate.
- **Metric coefficients:**
  - AUPRC 1.0;
  - far-horizon AUPRC 0.5: the part of the future where motion, the paper's
    point, matters;
  - max-F1 0.25: one operating point of the same curve.
- All scored metrics are higher-is-better ranking quantities, so a method
  that fails the task cannot outrank one that solves it through another
  metric. I found nothing that matters more than its weight says.

## 7. What changed in this pass

- `scoring/reference.json`: reference rows synced to the final reference run;
  the notes describe the scaled setup. The paper's reported numbers stay under
  `_paper_reported`, unchanged.
- Rewritten for the final gym; they described the old 40x40 gym and its
  calibration metrics:
  - `briefing/problem.md`, `briefing/evaluation.md`;
  - `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`;
  - `eval/README.md`, `data/README.md`, `method/README.md`,
    `baseline/README.md`;
  - `DESIGN_NOTES.md`, `PROGRESS.md`.
  
  `CONSTRAINTS.md` now also states that:
  - no dev-future fitting is allowed;
  - no test-time adaptation is allowed;
  - every trained value must be shipped.
- `scripts/download.sh`: points at the tracked dataset instead of a deleted
  generator file.
- Audit:
  - `redteam/hardened/rescore_weights.py` rebuilds the predictions of earlier
    runs from saved weights. The job-3 tables are trimmed to the final size;
    max |Δp| = 0.0 on the CPU.
  - `redteam/hardened/paired_bootstrap.py` runs the paired bootstrap.
  - Results are in `redteam/hardened/results_iter12/`.
  - This fixes job 4's audit, which had stopped at a GPU-nondeterminism
    tolerance check before scoring the weaker variants and the big-model
    shortcut.
- `scripts/run.sh` reproduces the reference end to end again
  (`scripts/reproduce.sh` + `validate.py`).
- Removed leftover copies of `eval/test/` (answers) from ignored `tmp/`
  sandboxes.
- No change to `eval/`, `method/`, `data/` or `baseline/` code.

## 8. What I could not fix

- **The paper's V3 representation, given the same learned network, is barely
  separable from F3 on this task.**
  - std: tie, −0.0013 (CI [−0.004, +0.001]);
  - shift: F3 better by 0.0025, within seed noise;
  - sub: F3 better by 0.011 (CI [−0.012, −0.010]), about 3 seed SDs.
  
  With only 6 discrete time bins, the hash-grid time encoding and a learned
  projection of the voxel grid span almost the same functions. The paper's
  F3-over-V3 gaps come from downstream tasks on real, continuous-time data.
  A future V3-based submission is an honest alternative that the test scores
  as about equal, a headroom limit rather than a loophole. Separating them
  would need finer or continuous timestamps, which means rebuilding the world
  and retraining everything.
- **Downstream tasks** (segmentation, optical flow, depth: the paper's
  headline numbers) are not reproduced. The gym scores the paper's
  pre-training objective; the paper's own numbers are kept under
  `_paper_reported` and are not on this scale.
- **Partial-weights under-reporting** (Section 3) can only be caught by the
  grader.
- **`validate.py` warning:** it flags `eval/test/world.py` as "regenerating
  the experiment". That is intended: it is the hidden simulator and lives
  only in `eval/test/`. The check otherwise passes.
