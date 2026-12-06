# Research Direction

## Research Problem
Turn the recent past of a sparse, noisy event-camera stream into a
representation that keeps the scene's local structure and motion. The test is
whether that representation forecasts which pixels fire next. The forecast
should hold several bins ahead, in a sensor/lighting regime not seen in
training, and when most input events are missing.

## Core Contribution
Better use of sparse events: how past events are encoded and aggregated, how
noise and missing events are handled, and how future activity is predicted
from the result. The reference leaves clear room for improvement:
- its scores are far from the bound on every experiment;
- it degrades markedly on the shifted and subsampled settings;
- its later-horizon predictions are its weakest.

## Approach Scope
In scope:
- new event encodings or aggregation schemes;
- architectures within the size budget;
- training objectives, regularization and augmentation (e.g. input-event
  dropout);
- optimization schedules;
- any other learned or hand-designed predictor that uses only each sample's
  past events and the provided training data.

## Out of Bounds
- Using future events, dev futures or the hidden test as training signal, or
  adapting to the test inputs.
- Training on the shifted or subsampled regimes, or on any data other than
  the provided train/val split.
- Exceeding the parameter budget, or hiding trained values outside the
  shipped weights file.
- Modifying the evaluator, the scripts that call it, or the dataset files.
