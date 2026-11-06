# Fast Feature Field ($\text{F}^3$): A Predictive Representation of Events

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.25146"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.25146-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.25146](https://arxiv.org/abs/2509.25146) |
|:---|:---|
| **Domain** | Event-based vision / robotic perception |
| **TL;DR** | The paper learns a sparse, image-like event representation by predicting future events from past events, then uses it for low-latency perception tasks. |

## Summary

Event cameras produce high-rate sparse streams that are hard to denoise and hard to feed into standard vision models. F3 represents recent events as a multi-channel image by hash-encoding event coordinates, summing over time per pixel, smoothing spatially, and training the field to predict future events with focal loss. The paper reports that this representation improves semantic segmentation and unsupervised optical flow over event-frame and voxel-grid baselines while remaining fast enough for robotic perception.

## Problem

Can sparse asynchronous event-camera streams be transformed into a compact predictive artifact that preserves enough local scene structure and motion to support near-future event forecasting and downstream robotic perception?

## The paper's method

Fast Feature Field (F3), a predictive event representation trained to estimate future events from past events while exploiting event sparsity.

## Key results of the paper

- On M3ED car daytime optical flow, F3 reports AEE 5.35 versus 10.99 for V3 and 12.21 for I3.
- On M3ED semantic segmentation, F3 reports 66.28 mIoU versus 54.92 for V3 and 51.71 for I3.
- F3 is reported as low-latency, with HD downstream predictions in the 25-75 Hz range.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +108.0 |
| `gpt-5.6-terra-xhigh` | +107.6 |
| `gpt-5.5-xhigh` | +98.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.25146 --mode innovate --agent claude-code
sw evaluate 2509.25146
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

