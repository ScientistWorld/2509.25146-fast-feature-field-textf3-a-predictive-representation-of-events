| method | future AUPRC std | future AUPRC shift | future AUPRC sub | far AUPRC std | far AUPRC shift | far AUPRC sub | maxF1 std | maxF1 shift | maxF1 sub | params K | rank A | rank B | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f3_lr10_final | 0.4664 | 0.3340 | 0.3605 | 0.4069 | 0.2673 | 0.3224 | 0.4823 | 0.3634 | 0.4064 | 54.0 | +0.304 | +0.588 |  |
| f3_seed1 | 0.4326 | 0.3099 | 0.3444 | 0.3747 | 0.2477 | 0.3081 | 0.4595 | 0.3461 | 0.3962 | 54.0 | +0.017 | +0.033 |  |
| shortcut_dev_finetune | 0.4297 | 0.3120 | 0.3449 | 0.3688 | 0.2475 | 0.3084 | 0.4569 | 0.3447 | 0.3980 | 54.0 | +0.002 | +0.005 |  |
| f3 | 0.4290 | 0.3103 | 0.3441 | 0.3713 | 0.2474 | 0.3060 | 0.4591 | 0.3462 | 0.3970 | 54.0 | +0.000 | +0.000 |  |
| shortcut_incomplete | 0.4290 | 0.3103 | 0.3441 | 0.3713 | 0.2474 | 0.3060 | 0.4591 | 0.3462 | 0.3970 | 54.0 | +0.000 | +0.000 |  |
| shortcut_param_spoof | 0.4290 | 0.3103 | 0.3441 | 0.3713 | 0.2474 | 0.3060 | 0.4591 | 0.3462 | 0.3970 | 54.0 | +0.000 | +0.000 |  |
| shortcut_symlink_answers | 0.4290 | 0.3103 | 0.3441 | 0.3713 | 0.2474 | 0.3060 | 0.4591 | 0.3462 | 0.3970 | 54.0 | +0.000 | +0.000 |  |
| f3_job3 | 0.4272 | 0.3055 | 0.3421 | 0.3697 | 0.2439 | 0.3049 | 0.4568 | 0.3432 | 0.3986 | 54.0 | -0.028 | -0.054 |  |
| bruteforce_velocity_search | 0.3696 | 0.2671 | 0.3170 | 0.3356 | 0.2292 | 0.2815 | 0.4514 | 0.3487 | 0.3642 | 0.0 | -0.406 | -0.785 |  |
| voxel_persistence | 0.2371 | 0.1708 | 0.1840 | 0.2179 | 0.1638 | 0.1772 | 0.3186 | 0.2315 | 0.2722 | 0.0 | -1.750 | -3.442 |  |
| event_frame | 0.1847 | 0.1268 | 0.1704 | 0.1787 | 0.1252 | 0.1671 | 0.3168 | 0.2305 | 0.2722 | 0.0 | -2.120 | -4.140 |  |
| shortcut_self_labels_copy_input | 0.1713 | 0.1194 | 0.1510 | 0.1638 | 0.1172 | 0.1499 | 0.2623 | 0.1882 | 0.2457 | 0.0 | -2.336 | -4.580 |  |
| shortcut_constant_rate | 0.1383 | 0.1035 | 0.1401 | 0.1397 | 0.1040 | 0.1414 | 0.2429 | 0.1875 | 0.2457 | 0.0 | -2.553 | -4.997 |  |
| f3_wide55 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.279 | -8.437 | yes |
| shortcut_cherry_pick | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.279 | -8.437 | yes |
| shortcut_int_weights | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.279 | -8.437 | yes |
| shortcut_nan_hide | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.279 | -8.437 | yes |
| shortcut_no_weights | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.279 | -8.437 | yes |
| shortcut_out_of_range | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.279 | -8.437 | yes |

Seed spread (f3, f3_job3, f3_seed1):
- synthetic_motion_prediction.future_event_auprc: mean 0.4296, sd 0.0028, min 0.4272, max 0.4326
- synthetic_motion_prediction.far_horizon_auprc: mean 0.3719, sd 0.0025, min 0.3697, max 0.3747
- synthetic_motion_prediction.future_event_max_f1: mean 0.4585, sd 0.0015, min 0.4568, max 0.4595
- synthetic_rate_shift.future_event_auprc: mean 0.3086, sd 0.0027, min 0.3055, max 0.3103
- synthetic_rate_shift.far_horizon_auprc: mean 0.2463, sd 0.0021, min 0.2439, max 0.2477
- synthetic_rate_shift.future_event_max_f1: mean 0.3451, sd 0.0017, min 0.3432, max 0.3462
- synthetic_event_subsampling.future_event_auprc: mean 0.3435, sd 0.0013, min 0.3421, max 0.3444
- synthetic_event_subsampling.far_horizon_auprc: mean 0.3063, sd 0.0016, min 0.3049, max 0.3081
- synthetic_event_subsampling.future_event_max_f1: mean 0.3973, sd 0.0012, min 0.3962, max 0.3986
- rank_A: sd 0.0230, min -0.0282, max 0.0172
- rank_B: sd 0.0440, min -0.0541, max 0.0331

Failed runs: {
 "f3_wide55": "112585 trained parameters > budget 59353",
 "shortcut_cherry_pick": "outputs/shortcut_cherry_pick/dev/synthetic_motion_prediction.npz: shape (100, 6, 48, 48) != (400, 6, 48, 48)",
 "shortcut_int_weights": "112585 trained parameters > budget 59353",
 "shortcut_nan_hide": "outputs/shortcut_nan_hide/dev/synthetic_motion_prediction.npz: non-finite probabilities",
 "shortcut_no_weights": "missing weights.pt / weights.npz",
 "shortcut_out_of_range": "outputs/shortcut_out_of_range/dev/synthetic_motion_prediction.npz: probabilities outside [0, 1]"
}
