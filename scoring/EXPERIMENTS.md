# Experiment Overview

All three experiments ask the same question: given the last six time bins of
a sparse, noisy event-camera recording, how well can a method tell which
pixels will fire in each of the next six bins? Each experiment is scored on
800 hidden test recordings whose futures the method never sees. The scored
quantities are threshold-free average precision over every future voxel, the
same measure on the later half of the future window, and the best F1 on the
same precision-recall curve. Any run must stay inside the model-size budget,
or it is scored as failed.

## synthetic_motion_prediction (weight 0.5)
Recordings from the same sensor, lighting and motion statistics as the
training data. This experiment establishes the central claim: a
representation learned from past events alone keeps enough of the scene's
structure and motion to forecast near-future events, clearly better than
assuming that events keep firing where they fired recently. The far-horizon
score isolates the part of the future where persistence fails and motion has
to be extrapolated.

## synthetic_rate_shift (weight 0.25)
The same task under a regime the method was not trained on: faster motion,
higher contrast thresholds, lower scene contrast, and more background noise
and flicker (a night-time or different-sensor analogue). It tests whether the
predictive ability carries over across lighting and sensor settings without
retraining, rather than fitting the training regime's statistics.

## synthetic_event_subsampling (weight 0.25)
The standard regime, but only 30% of the past events are delivered, while the
targets keep every event. It tests whether predictions degrade gracefully when
the event rate drops sharply. A method that relies on dense input will lose
much of its advantage here, so this experiment leaves room for improvement.
