# Fast Feature Field Method

This directory contains the method-side implementation of the Fast Feature
Field core from Sec. 2.2 and Materials/Methods of `paper/2509.25146.md`.

Run the scored synthetic training job:

```bash
python -m method.train_f3 --epochs 18 --batch-size 16 --train-size 640 --test-size 240
```

This is the path used by `scripts/method.sh`. It writes prediction artifacts to
`outputs/f3/{test,shift}_predictions.npz` and metadata to
`outputs/f3/metadata.json`.

There is also a lower-level sparse-coordinate smoke-test trainer:

```bash
python -m method.train --steps 100 --batch-size 8
```

Both implementations use the same F3 ingredients: multi-resolution hash
encoding of event coordinates, temporal sum pooling, local spatial smoothing,
and a linear future-event prediction head.

The scored trainer uses a dense `[B,T,H,W]` tensor as the loader format, then
immediately extracts nonzero event coordinates before hash encoding. This keeps
the paper's sparse coordinate computation in the model while avoiding a larger
custom collation layer for the scaled synthetic benchmark.
