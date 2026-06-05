# Problem Definition

## Research Question

Can sparse asynchronous event-camera streams be transformed into a compact predictive artifact that preserves enough local scene structure and motion to support near-future event forecasting and downstream robotic perception?

## Why It Matters

Event cameras have high dynamic range and microsecond timing, but their raw output is sparse, noisy, high-rate, and awkward for standard vision models. A good representation would make low-latency perception practical for robots operating under fast motion and difficult lighting.

## Success Criteria

A successful system predicts future event occupancy from past events better than simple event-frame or voxel-persistence baselines, remains calibrated under changed event rates and motions, localizes the predicted future activity, and keeps model size modest enough that gains cannot come only from scaling.
