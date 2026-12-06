# Fast Feature Field (F3): the reference method

`method/f3_model.py` and `method/train_f3.py` implement F3 from
`paper/2509.25146.md` (Sec. 2.2, Materials and Methods, supplement S.2-S.3)
at the gym's scale:

- **phi:** a multi-resolution hash encoder over each past event's (x, y, t),
  with L = 4 levels and F = 2 features per level. Resolutions grow
  geometrically from (2, 2, 1) to (12, 12, 6) (finest spatial grid = frame / 4,
  as in the official config), with trilinear interpolation. The table has
  2^11 entries per level: the paper's sizing rule (its 2^19 just holds the HD
  finest grid), applied to a finest grid of 1,183 vertices.
- **Deep-set pooling:** the encodings of all past events at a pixel are summed
  (Eq. 8).
- **rho:** two stages of three ConvNeXt V2 blocks (7x7 depthwise, 32
  channels, GRN, no downsampling), giving a 37x37 receptive field and about
  38K parameters, as in the paper.
- **psi:** a linear 1x1 head predicting the 6 future bins.
- **Loss:** class-weighted focal loss (Eq. 10), gamma = 2, with the official
  per-sample alpha = 1 - (future event fraction) on event voxels.
- **Training:** the paper's schedule.
  - AdamW, learning rate decaying linearly from 5e-5 to 5e-6, weight decay
    0.01, batch 8, 200 epochs.
  - Random input-event subsampling: each sample keeps a fraction of its past
    events drawn uniformly from [0.5, 1]; targets unchanged.
  - The checkpoint with the best validation loss is kept.

The total is 53,958 trained parameters, including the hash tables.

```bash
bash scripts/method.sh --seed 0      # trains, writes outputs/f3/{dev,test}/*.npz + weights.pt, scores the dev slice
```

About 35 minutes on one GPU. Nothing in the method's path has a wall-clock
limit.
