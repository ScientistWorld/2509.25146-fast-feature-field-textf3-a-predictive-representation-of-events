# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Can sparse asynchronous event-camera streams be converted into a compact image-like representation that preserves enough local scene structure and motion to support future-event prediction and downstream robotic perception?

## Why It Matters

Event cameras have high dynamic range and microsecond timing, but their raw output is sparse, noisy, high-rate, and awkward for standard vision models. A good representation would make low-latency perception practical for robots operating under fast motion and difficult lighting.

## Success Criteria

A successful system predicts future event occupancy from past events better than simple event-frame or voxel persistence baselines, remains calibrated under changed event rates/motions, and produces a fixed-size multi-channel image-like output usable by downstream tasks.
