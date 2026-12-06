# Problem Definition

## Research Question

An event camera reports, for every pixel independently, the moments when the
log intensity of light at that pixel has changed by more than a threshold. Its
output is a sparse, noisy, asynchronous stream rather than a sequence of
images. Can the recent past of such a stream be turned into a compact
representation that captures the scene's local structure and motion well
enough to predict which pixels will fire in the near future?

## The Task in This Gym

Each sample is a short recording from a simulated 48x48 event sensor. The
recording is split into 12 equal time bins; a voxel is 1 when its pixel fired
at least one event (of either polarity) in that bin.

- **Input:** the 6 past bins.
- **Output:** for each of the 6 following bins and each pixel, the
  probability that the pixel fires in that bin.

The scenes contain textured backgrounds seen through a moving camera
(translation, rotation, zoom, acceleration, and sometimes periodic shake like a
legged robot's gait). Independently moving foreground objects occlude each
other. The sensor adds per-pixel threshold mismatch, threshold jitter, hot
pixels, background-activity noise, dropped events and flickering lights.
Events are therefore only partly predictable. Persistence of the past is a weak
predictor, especially several bins ahead, where motion has to be
extrapolated.

Training data come from one "standard" sensor and lighting setting. Two
evaluation settings change the input statistics without retraining:

- a **shifted** setting (faster motion, higher contrast thresholds, lower
  scene contrast, more noise and flicker: a night-time / different-sensor
  analogue);
- a **subsampled** setting, where only 30% of the past events are delivered
  while the future targets keep every event.

## Why It Matters

Event cameras offer microsecond timing and very high dynamic range, which suit
fast robots and difficult lighting. But their raw output is high-rate, sparse
and noisy, and standard vision models do not handle it well. A representation
that keeps the structure and motion in the stream and rejects the noise is the
basis for low-latency perception (segmentation, optical flow, depth). How well
it predicts future events is a direct, label-free measure of how much
structure and motion it has captured.

## Success Criteria

A successful method:
- ranks future event voxels better than simple past-event persistence, on the
  hidden test of the standard setting;
- does so in particular for the later future bins, where motion matters most;
- keeps its advantage when the sensor/lighting regime shifts and when most
  input events are missing, without being retrained on those settings;
- stays within the model-size budget (see `scoring/CONSTRAINTS.md`), so that
  gains come from better use of the events rather than from a bigger model.
