# Research Direction

## Research Problem
This environment studies predictive representations for sparse event-camera streams. The goal is to convert past asynchronous events into a compact representation that supports future-event prediction and remains robust when event rates and motion statistics shift.

## Core Contribution
Work should improve the event representation and its predictive training objective. The central question is how to preserve local structure and motion from sparse event streams while avoiding trivial all-background predictions and overfitting to noise.

## Approach Scope
In-scope methods may change the event-coordinate encoding, pooling strategy, local spatial processing, calibration, regularization, or predictive objective, provided the system remains an event-representation method trained from past events to predict future event occupancy.

## Out of Bounds
- Replacing the task with supervised segmentation, RGB/video prediction, or another modality.
- Using future events, ground-truth velocity, or generator parameters as inputs.
- Winning only by using a much larger model or more generated data than allowed in `CONSTRAINTS.md`.
- Modifying the evaluator or changing the test/shift split definitions.
