# Progress

## Current state (final, after hardening)

- **Milestone:** `core_claim_plus`.
- **Task:** future-event prediction on a hidden ESIM-style event-camera world
  (48x48 crops, 6 past / 6 future bins). The dataset files ship in
  `data/events/`; the simulator and the test answers exist only in
  `eval/test/`.
- **Experiments:**
  - `synthetic_motion_prediction` (0.5);
  - `synthetic_rate_shift` (0.25, a regime absent from training);
  - `synthetic_event_subsampling` (0.25, 30% of the input events).
- **Scored metrics:** pooled AUPRC (1.0), far-horizon AUPRC (0.5) and max-F1
  (0.25). The parameter budget (59,353 values in the shipped weights file) is
  a hard gate.
- **Reference:** F3 with the paper's architecture and training schedule,
  53,958 parameters. Hidden-test AUPRC 0.4233 / 0.3127 / 0.3462, against
  0.2535 / 0.1696 / 0.1771 for voxel persistence and 0.1837 / 0.1251 / 0.1652
  for event frames.
- **Audit** (`HARDENING.md`):
  - A better variant (10x learning rate) scores +0.036 AUPRC above the
    reference: 10 seed SDs, 33 bootstrap SDs.
  - Weaker variants fall: no time coordinate −0.129, 10 epochs −0.074.
  - Every major shortcut from `REDTEAM.md` either fails or ties.
  - Hand-written brute force scores below the reference.
- `python validate.py` passes. `scripts/run.sh` reproduces the reference end
  to end.

## History

- **Iterations 1-9:** a scaled synthetic reproduction (40x40 line segments,
  18-epoch F3, calibration metrics).
- **Iteration 10 (redteam):** found the following (`REDTEAM.md`):
  - the evaluator trusted the method's labels;
  - the test was regenerable;
  - calibration metrics dominated the rank;
  - a brute force beat the method.
- **Iteration 11 (hardening):**
  - hidden simulator and file-based dataset;
  - paper-faithful F3 and schedule;
  - robust evaluators with failed-run handling;
  - ranking-only metrics;
  - subsampling experiment;
  - tight parameter budget.
- **Final pass:**
  - docs rewritten for the final gym;
  - `reference.json` synced to the final reference run;
  - audit completed (weaker variants, the paper's V3 input, the big-model
    shortcut, paired bootstrap);
  - `HARDENING.md` written.

## Deviations from the paper

- **Data:** a synthetic event-camera world instead of M3ED / DSEC / MVSEC;
  48x48 crops and 6 + 6 discrete bins instead of HD/VGA with continuous
  timestamps in 20 ms windows.
- **Evaluation:** the pre-training objective (future-event prediction) is
  scored directly. The downstream segmentation, flow and depth tasks are not
  reproduced; the paper's numbers are kept under `_paper_reported` in
  `scoring/reference.json`.
- **Model:** the hash table is 2^11 per level, by the paper's own sizing rule
  for a finest grid of 1,183 vertices (2^19 at HD). rho, psi, the loss and
  the training schedule follow the paper and official configuration.
- **Focal-loss alpha:** the official implementation's per-sample
  alpha = 1 − (event fraction) on event voxels (consistent with supplement
  Lemma 2).

## Known limitations

- With only 6 discrete time bins, the paper's V3 input fed to the same
  network ties F3 on the standard experiment. F3 leads by 0.011 AUPRC only
  under input subsampling.
- The evaluator cannot verify that the shipped weights produced the
  predictions; partial-weights under-reporting is left to the grader.
