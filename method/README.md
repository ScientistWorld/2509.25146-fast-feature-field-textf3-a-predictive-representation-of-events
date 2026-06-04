# Fast Feature Field Method

This directory contains the method-side implementation of the Fast Feature
Field core from Sec. 2.2 and Materials/Methods of `paper/2509.25146.md`.

Run a lightweight synthetic training job:

```bash
python -m method.train --steps 100 --batch-size 8
```

Run inference from the synthetic checkpoint:

```bash
python -m method.infer --checkpoint checkpoints/f3_synthetic.pt
```

Training writes checkpoints under `checkpoints/`; inference writes predictions
under `outputs/`.
