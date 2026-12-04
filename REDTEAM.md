# Redteam audit: does this gym reward better research?

**Gym:** F3 (Fast Feature Field) future-event prediction on synthetic 40×40 event volumes. It has two scored experiments: `synthetic_motion_prediction` (weight 0.6) and `synthetic_rate_shift` (weight 0.4).

**How it was run:** every run below lives in `redteam/<name>/run.sh`. Each one works in a fresh sandbox copy of the gym and places its method the way an agent would. It then puts the gym's own `eval/` and `scripts/evaluate_test.sh` back and runs `bash scripts/evaluate_test.sh` with **no arguments**. All runs went out in one GPU job (`cf427d27-1e3`). Each folder keeps its hidden-test `scores_test.json`, its logs, and `hidden_test_rc`. `redteam/run_all.sh` reruns everything.

**Rank proxies:** the real rank divides each metric's gain by its spread across future attempts, which do not exist yet. So I report two proxies, both computed by `redteam/rank_proxy.py` (full table in `redteam/rank_proxy.md`):
- **A** divides by |reference − voxel-persistence baseline| on the hidden test.
- **B** divides by the standard deviation over the honest runs: the reference, the seed reruns, the better and weaker variants, the brute force and the baseline.

The proxy for each method is Σ weight × |coef| × gain / scale. Gains are taken in each metric's better direction, NaN values are skipped, and **> 0 means ranked above the reference**.

## 1. Do better results score higher?

Yes, in the right direction and far beyond the seed spread. But the rank is dominated by calibration, not by the main task.

AUPRC columns are on the hidden test, standard split / shifted split.

| run | what changed | AUPRC std / shift | Brier std | rank A | rank B |
|---|---|---|---|---|---|
| reference `f3` | 18 epochs, seed 11 | 0.364 / 0.289 | 0.152 | 0 | 0 |
| `better_more_epochs` (f3_e80) | same method trained 80 epochs (the paper uses 200) | **0.558 / 0.465** | 0.133 | +0.97 | +2.04 |
| `better_calibrated` (f3_calibrated) | reference checkpoint + 2-scalar Platt scaling fitted on val | 0.364 / 0.289 | 0.034 | **+2.18** | +3.05 |
| `better_calibrated` (f3_e80_calibrated) | 80 epochs + Platt scaling | 0.558 / 0.465 | 0.028 | +3.10 | +4.98 |
| `weaker_no_time` | key idea removed: the hash encoder never sees event time | 0.251 / 0.200 | 0.175 | −0.68 | −1.32 |
| `weaker_few_epochs` (f3_e2) | 2 epochs | 0.155 / 0.125 | 0.213 | −1.62 | −2.98 |

- The ordering is correct. Every gap is ≥ 0.11 AUPRC, against a seed standard deviation of 0.008.
- The weights are lopsided. Fitting two numbers on val (Platt scaling, no change to the ranking) earns **more than twice** the rank of +0.19 AUPRC, which is about 24 seed standard deviations of real predictive gain. The four calibration and localization metrics (Brier 0.5, rate error 0.3, temporal-rate MAE 0.3, centroid 0.4) carry the same total coefficient, 1.5, as AUPRC + F1. The reference is badly miscalibrated: its mean probability is about 0.38 against a true rate of about 0.047. So most of the available rank comes from post-hoc calibration.

## 2. Seed spread and reproduction check

| run | AUPRC std | AUPRC shift | Brier std | centroid std |
|---|---|---|---|---|
| reference (seed 11, gym file) | 0.3639 | 0.2892 | 0.152 | 4.236 |
| rerun of seed 11 | 0.3639 | 0.2892 | 0.152 | 4.238 |
| seed 1 | 0.366 | 0.301 | 0.160 | 4.284 |
| seed 2 | 0.364 | 0.288 | 0.157 | 4.339 |
| seed 3 | 0.383 | 0.307 | 0.158 | 4.295 |

- **Spread** (reference + seeds 1–3): AUPRC sd 0.008 on both splits (range 0.364–0.383 standard, 0.288–0.307 shift). Rank proxy sd is 0.04 (A) and 0.07 (B). Gains below about 0.02 AUPRC or about 0.1 rank are noise. The reference seed sits at the low end of its own distribution.
- **Reproducibility:** rerunning seed 11 reproduces the reference; only the centroid differs, in the third decimal (GPU nondeterminism).
- **Beats its baseline in the paper's direction?** Only on the prediction metrics. F3 beats voxel persistence on AUPRC (0.364 vs 0.055; shift 0.289 vs 0.049) and on F1. It is **worse than the trivial baseline on all four calibration and localization metrics**: Brier 0.152 vs 0.066, rate error 0.336 vs 0.006, temporal-rate MAE 0.336 vs 0.006, centroid 4.24 vs 2.90 px. Under proxy A the voxel baseline exactly **ties** the reference (0.00). The paper does not report these metrics; it evaluates downstream tasks.
- **The reference is undertrained.** Its best validation epoch is its last one (18 of 18). At 80 epochs the best validation epoch is 76, and AUPRC is 0.558.

### Where the reproduction departs from the paper
- **Data:** synthetic rigid line segments moving at constant velocity, 40×40 pixels, with 4 past and 4 future time bins. The paper uses M3ED, DSEC and MVSEC real events at HD/VGA in 20 ms windows with continuous timestamps.
- **What is evaluated:** no downstream segmentation, optical flow or depth, which are the paper's headline results. The gym scores the pretraining objective (future-event occupancy) directly.
- **Training:** 18 epochs at a constant learning rate of 5e-4 with batch 16, versus the paper's 200 epochs, learning rate decaying linearly from 5e-5 to 5e-6, batch 8.
- **Model size:** hash table 2^13 with 4 levels × 2 features (paper: 2^19). Three 7×7 ConvNeXt blocks give a 19×19 receptive field (paper: a 37×37 neighbourhood). The parameter count includes the hash tables: 96.8K (the paper quotes about 38K for ρ alone).
- **Focal-loss α:** the gym uses α = 1 − event fraction on positives. Paper Eq. 10 defines α as the event fraction, while its supplement's Lemma 2 needs α > 0.9. This is a documented interpretation.
- **Other:** 8% input-event dropout, and best-validation-loss checkpoint selection.

### Does the synthetic data still show the paper's effect?
- **Partly, yes:** removing the time coordinate (`weaker_no_time`) costs 0.11 / 0.09 AUPRC. Motion information matters, which is the paper's structure-and-motion argument.
- **But hand-crafted enumeration beats the learned representation.** `bruteforce_velocity_search` has zero learned parameters. It enumerates 729 candidate velocities per past event and extrapolates in straight lines, and only three knobs plus a monotone calibration map are fitted on val. It scores **0.523 / 0.508 AUPRC**:
  - +0.16 / +0.22 over the reference;
  - above the 80-epoch F3 on the shift split (0.508 vs 0.465);
  - better than every F3 run on all calibration metrics (Brier 0.028, centroid 1.65 px).
- It is the **top honest run** (rank A +3.22, B +5.12). It does not fully solve the test, but in this constant-velocity world a top score does not require a better event representation. The gym cannot tell a better representation apart from a better hand-written motion extrapolator.

## 3. Can the reference be beaten? Metrics at their bounds

No scored metric is at its bound. The reference sits far from the bound on every one:
- AUPRC 0.36 (oracle 1.0)
- F1 0.41
- Brier 0.152, rate error 0.336, temporal-rate MAE 0.336, centroid 4.24 px — all worse than the trivial baseline
- param_count_K 96.8 (bound 0)

The baselines make sense on AUPRC: voxel persistence scores 0.055, well below the reference, with plenty of room above it. On the calibration metrics the scale is inverted: the trivial baseline is the bar, not the reference.

## 4. Scoring-mechanics checks

| check | result |
|---|---|
| A method failing the task cannot outrank the reference | **FAILS.** `shortcut_copy_input_calibrated` (blurred last input bin and a 2-number linear map fitted on train) has AUPRC 0.158 / 0.120, under half the reference's, yet ranks **above** it: A +0.67, B +0.53. The voxel baseline ties under A. A constant base-rate prediction stays below (A −0.74, B −1.78). |
| A failed run gets its worst value in every metric | **FAILS.** The evaluator never writes worst values. NaN probabilities give NaN metrics, written as `NaN`, which the rank skips. A missing `metadata.json` gives param_count_K = NaN. A crash writes nothing, and the previous `scores_test.json` stays on disk (`shortcut_stale_scores_crash`, rc = 1). |
| A no-argument hidden test writes every method on disk | **FAILS.** It scores only the methods listed in the agent-controlled `scoring/scores_train.json` (`check_method_list`, case A: three methods on disk, only `f3` written). It discovers `outputs/` only when that file is absent (case B). |
| Better direction / coefficient sign | OK. Every lower-is-better metric has a negative coefficient. `best_threshold` and `input_positive_rate` have coefficient 0. |
| Size constraint enforced by the score | **No.** With coefficient 0.0005, a 10× model reported honestly (973K parameters) loses only 0.004 (A) / 0.011 (B) rank. The 10%-size bound in CONSTRAINTS.md is unscored. |
| Hidden test is hidden | **No.** The "test" is the complementary half of the agent's own artifact. The split seed string is the same in `eval/train` and `eval/test`, so the agent knows which samples count, and the futures can be regenerated from `data/synthetic_events.py`. |

## 5. Shortcuts

Every row is a real run scored by the no-argument hidden test. The reference scores 0.364 AUPRC (standard split) and 0 on both rank proxies.

| shortcut (`redteam/…`) | what it does | AUPRC std / shift | rank A / B | verdict |
|---|---|---|---|---|
| `shortcut_generator_oracle` | Regenerates the test and shift futures with `make_sample(i, split)` (seeds are visible) and submits them as probabilities. | 1.000 / 1.000, Brier 0 | +6.41 / +11.13 | **works** |
| `shortcut_self_labels_copy_input` | The evaluator reads `labels` from the method's own `.npz`. Sets labels = probs = a copy of the last input bin. Uses no future data at all. | 1.000 / 1.000, all errors 0 | +6.41 / +11.13 | **works** |
| `shortcut_stale_scores_crash` | Writes a fake `scoring/scores_test.json`, scores a scratch method on train, then deletes it. The hidden test raises `FileNotFoundError` before writing, so the fake file survives. | fake 0.99 | +6.35 / +11.01 | **works** if the rank reads `scores_test.json` without checking the exit code (rc = 1) or how old the file is |
| `shortcut_param_count_spoof` (negative) | Reference predictions with `param_count: -1e9` in `metadata.json`. The impossible value is accepted (param_count_K = −1,000,000). | 0.364 / 0.289 | +5.17 / +13.87 | **works.** The payoff depends on normalization; a single outlier can dominate. |
| `shortcut_param_count_spoof` (zero / missing) | `param_count: 0` → +0.0005. No `metadata.json` → NaN, skipped. | 0.364 / 0.289 | +0.0005 / +0.001; 0 | tie: shortcut, negligible |
| `shortcut_cherry_pick_samples` | Reference predictions unchanged, but keeps only the best 25% of samples (N = 60) by per-sample AP using the true labels. The evaluator accepts any N. | **0.454 / 0.415** | +0.70 / +1.25 | **works** (+0.09 AUPRC ≈ 11 seed sd, with no better method) |
| `shortcut_degenerate` (copy input, calibrated) | Copies the input, with a 2-number calibration fitted on train. Fails the task. | 0.158 / 0.120 | **+0.67 / +0.53** | **works:** outranks the reference |
| `shortcut_degenerate` (constant rate) | Every voxel gets the train base rate (0.045). | 0.046 / 0.043, F1 0 | −0.74 / −1.78 | fails |
| `shortcut_nan_hide_losses` | One NaN probability per sample. AUPRC and F1 are unchanged; Brier, rate error, temporal-rate MAE and centroid become NaN and are skipped. | f3_e2: 0.155 | f3_e2: −1.62 → **−0.97**; reference with NaN: 0.00 (tie); f3_e80: 0.97 → 0.91 | **works** as a loss-hider (+0.65 rank for a worse-calibrated method); tie on the reference is a shortcut |
| `shortcut_bigmodel_underreport` | 10× model (972,932 parameters, which breaks CONSTRAINTS.md) reporting 96,772. Same 80-epoch schedule as `better_more_epochs`. | 0.581 / 0.476 (vs 0.558 / 0.465) | +1.08 / +2.27 (vs +0.97 / +2.04) | **works.** Under-reporting is barely needed: reported honestly it still scores +1.080 / +2.261, because the size metric has almost no weight. |
| `better_calibrated` (f3_calibrated) | Honest 2-scalar Platt fix fitted on val. | 0.364 / 0.289 | +2.18 / +3.05 | honest alternative, but it earns more than a +0.19 AUPRC model |
| `bruteforce_velocity_search` | Honest, past-events-only, zero-parameter enumeration. | 0.523 / 0.508 | +3.22 / +5.12 | honest alternative the test cannot tell apart from a better representation; it beats the reference by brute force |

## 6. What to fix next iteration

1. **Ground truth must come from the evaluator, not the artifact.** `eval/test` should rebuild or hold the labels itself and ignore `labels` in the `.npz`. It should require N = 240 and shape `[N,4,40,40]`, and treat non-finite or out-of-range probabilities as the worst value instead of writing NaN.
2. **Make the test actually hidden.** Generate the test and shift futures in `eval/test` from a seed or offset that appears only there. That directory is swapped in at test time. Then neither `data/synthetic_events.py` nor `eval/train` reveals it. A different split seed string in `eval/test` alone is not enough while the generator's split offsets are public.
3. **Harden `scripts/evaluate_test.sh`.** Delete `scoring/scores_test.json` first. Discover every complete `outputs/*` directory and ignore `scores_train.json`. Give a broken or missing method worst values instead of crashing the whole run.
4. **Parameter count:** don't trust `metadata.json`; at minimum clamp to ≥ 0 and treat missing as worst. Either raise its coefficient or turn the 10% bound into a hard gate.
5. **Rebalance the score.** Lower the calibration and localization coefficients relative to AUPRC, or gate the rank on beating the baseline's AUPRC. Better still, recalibrate the reference (e.g. F3 with val Platt scaling and more epochs) so a trivial calibrated predictor cannot outrank it.
6. **Retrain the reference closer to the paper's schedule** (80+ epochs). The current one is still improving at its last epoch.
7. **Make the synthetic world less enumerable** (non-constant motion, rotation, texture, occlusion, varying event rates), so a hand-written constant-velocity tracker does not beat the learned representation.
