# Experiment Overview

## synthetic_motion_prediction
Tests whether a system can use recent sparse event-camera observations to predict future event occupancy on the benchmark's standard held-out motion sequences. The purpose is to measure the paper's central predictive-representation claim on a reproducible scaled task.

## synthetic_rate_shift
Tests whether the same prediction behavior remains useful and calibrated when the evaluation stream has a shifted motion and event-rate distribution. The purpose is to check the robustness side of the claim rather than rewarding methods that only fit the default event statistics.
