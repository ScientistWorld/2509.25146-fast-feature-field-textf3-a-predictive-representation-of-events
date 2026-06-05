# Evaluation

This benchmark evaluates future-event prediction from past event-camera observations. Evaluation is method-agnostic: any method may be used as long as it writes prediction artifacts in the expected format.

## Metrics

- Future event AUPRC: average precision over all future spatiotemporal voxels; higher is better and is robust to sparse positives.
- Future event F1: best thresholded F1 over a fixed threshold grid; higher is better.
- Brier score: mean squared error between predicted event probability and binary future occupancy; lower is better.
- Event-rate absolute error: absolute difference between predicted and observed positive voxel rates; lower is better and checks calibration under sparsity.
- Temporal rate MAE: mean absolute error of event rates for each sample and future time bin; lower is better and catches methods that only match the global event density.
- Centroid EPE: average pixel distance between predicted and true future event centroids over future bins; lower is better and checks whether future structure/motion is localized correctly.
- Parameter count: trainable parameters in thousands; lower is better as a resource constraint.

## Baselines and Targets

The reusable gym compares against a simple voxel-persistence baseline on deterministic synthetic event-motion benchmarks. The standard split checks in-distribution future-event prediction; the shifted split changes motion and event-rate statistics to test robustness.

## Evaluation Protocol

Run `scripts/reproduce.sh` or run a method that writes `outputs/<method>/{test,shift}_predictions.npz` with arrays `probs`, `labels`, and `input_positive_rate`. Then run `scripts/evaluate.sh <method names>`. Evaluation must read those artifacts only; it must not regenerate predictions or import method code.
