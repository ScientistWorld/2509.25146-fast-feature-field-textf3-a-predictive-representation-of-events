# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- Future event AUPRC: average precision over all future spatiotemporal voxels; higher is better and is robust to sparse positives.
- Future event F1: best thresholded F1 over a fixed threshold grid; higher is better.
- Brier score: mean squared error between predicted event probability and binary future occupancy; lower is better.
- Event-rate absolute error: absolute difference between predicted and observed positive voxel rates; lower is better and checks calibration under sparsity.
- Centroid EPE: average pixel distance between predicted and true future event centroids over future bins; lower is better and checks whether future structure/motion is localized correctly.
- Parameter count: trainable parameters in thousands; lower is better as a resource constraint.

## Baselines and Targets

The reusable gym compares against simple event-frame / voxel-persistence baselines on a deterministic synthetic event-motion benchmark. The paper's full-scale targets are recorded in `scoring/reference.json`: F3 improves over I3/V3 on M3ED semantic segmentation and M3ED/DSEC optical flow while remaining low-latency.

## Evaluation Protocol

Run `scripts/reproduce.sh` or run a method that writes `outputs/<method>/{test,shift}_predictions.npz` with arrays `probs`, `labels`, and `input_positive_rate`. Then run `scripts/evaluate.sh <method names>`. Evaluation must read those artifacts only; it must not regenerate predictions or import method code.
