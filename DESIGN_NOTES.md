# Gym Design Notes (final, after hardening)

## Task
Future-event prediction on a hidden, ESIM-style event-camera world. Each
sample is a 48x48 crop with 6 past and 6 future binary bins. The world
includes:
- textured backgrounds seen through a moving camera (translation, rotation,
  zoom, acceleration, periodic gait-like shake);
- 0-4 occluding foreground objects with their own textures and rigid motions;
- a sensor with per-pixel threshold mismatch, threshold jitter, 20 hot pixels,
  background activity, drop-outs and flickering lights.

Three scored experiments:
- `synthetic_motion_prediction` (weight 0.5): the standard regime.
- `synthetic_rate_shift` (0.25): a night-like / different-sensor regime.
- `synthetic_event_subsampling` (0.25): 30% of the past events delivered.

## Data and secrecy
- `eval/test/world.py` is the generator, with secret entropy.
  `eval/test/build_world.py` wrote:
  - `data/events/` (train 10,000, val 500, dev 400 per experiment with
    futures, and test inputs 800 per experiment);
  - `eval/test/answers/` (test futures).
- Nothing outside `eval/test/` can regenerate the test futures.
- Methods learn from fixed files, as from a recorded dataset. They cannot
  simulate more data or compute the test objective.

## Scoring
- `eval/train` (dev slice) and `eval/test` (hidden test) are independent
  copies with identical metrics and rules.
- Scored metrics: pooled average precision over all future voxels
  (coefficient 1.0), the same over future bins 4-6 (0.5), and the best F1 on
  that curve (0.25).
- Every metric is threshold-free or takes its operating point from the curve
  itself, so no calibration or threshold is taken from the method.
- Parameter budget: at most 59,353 values in the shipped weights file
  (reference + 10%), counted by the evaluator for every array of any dtype.
  It is a hard gate: a run over it fails.
- Failed run: missing, invalid, non-finite, out-of-range or wrongly shaped
  predictions, a symlink out of the method directory, missing weights, or
  over budget. It gets worst values everywhere (AUPRC = F1 = 0).
- No-argument scripts score every directory under `outputs/`. The scores file
  is deleted first.

## Reference
F3 as in the paper: hash encoder, sum pooling, ConvNeXt V2 rho with 37x37
receptive field and 32 channels, linear psi, focal loss. Paper schedule:
AdamW 5e-5 to 5e-6 linear, wd 0.01, batch 8, 200 epochs, input-event
subsampling. 53,958 parameters.

## Where to look
- `HARDENING.md`: what changed in the last iteration, with before/after
  numbers.
- `redteam/hardened/`: the audit harness and its results.
- `REDTEAM.md`: the audit of the pre-hardening gym.
