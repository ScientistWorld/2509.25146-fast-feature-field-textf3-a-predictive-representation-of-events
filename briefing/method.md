# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

Fast Feature Field (F3), a predictive event representation trained to estimate future events from past events while exploiting event sparsity.

## Approach

The method encodes each past event coordinate `(time, y, x)` with a multi-resolution 3D hash grid, using trilinear interpolation at each level. Encoded events at the same pixel are summed across time, giving a permutation-invariant set representation. A local ConvNeXt V2-style convolutional network smooths these per-pixel pooled features into a multi-channel image-like field. A linear dynamics head predicts future event occupancy from the field, trained with class-weighted focal loss and weight decay; input-event dropout improves robustness.

## Main Claims

Primary: a predictive sparse event representation preserves structure and motion better than event frames or voxel grids, improving downstream perception. Secondary: the same representation is fast, robust across event rates and lighting conditions, and can feed standard image architectures for segmentation, optical flow, stereo/depth, and monocular depth.
