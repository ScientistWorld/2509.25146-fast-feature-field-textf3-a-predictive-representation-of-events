| method | future AUPRC std | future AUPRC shift | future AUPRC sub | far AUPRC std | far AUPRC shift | far AUPRC sub | maxF1 std | maxF1 shift | maxF1 sub | params K | rank A | rank B | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f3_lr10_final | 0.4598 | 0.3362 | 0.3589 | 0.4030 | 0.2697 | 0.3208 | 0.4752 | 0.3663 | 0.4017 | 54.0 | +0.305 | +0.566 |  |
| f3_seed1 | 0.4258 | 0.3135 | 0.3443 | 0.3716 | 0.2512 | 0.3083 | 0.4544 | 0.3485 | 0.3931 | 54.0 | +0.014 | +0.024 |  |
| f3 | 0.4233 | 0.3127 | 0.3462 | 0.3685 | 0.2497 | 0.3079 | 0.4533 | 0.3481 | 0.3950 | 54.0 | +0.000 | +0.000 |  |
| shortcut_param_spoof | 0.4233 | 0.3127 | 0.3462 | 0.3685 | 0.2497 | 0.3079 | 0.4533 | 0.3481 | 0.3950 | 54.0 | +0.000 | +0.000 |  |
| f3_job3 | 0.4204 | 0.3102 | 0.3430 | 0.3664 | 0.2489 | 0.3059 | 0.4507 | 0.3455 | 0.3952 | 54.0 | -0.029 | -0.055 |  |
| shortcut_dev_finetune | 0.4173 | 0.3130 | 0.3435 | 0.3579 | 0.2480 | 0.3060 | 0.4448 | 0.3457 | 0.3933 | 54.0 | -0.055 | -0.103 |  |
| bruteforce_velocity_search | 0.3730 | 0.2612 | 0.3065 | 0.3450 | 0.2223 | 0.2709 | 0.4533 | 0.3431 | 0.3579 | 0.0 | -0.434 | -0.823 |  |
| voxel_persistence | 0.2535 | 0.1696 | 0.1771 | 0.2359 | 0.1600 | 0.1703 | 0.3187 | 0.2291 | 0.2662 | 0.0 | -1.750 | -3.363 |  |
| event_frame | 0.1837 | 0.1251 | 0.1652 | 0.1799 | 0.1226 | 0.1616 | 0.3158 | 0.2284 | 0.2662 | 0.0 | -2.220 | -4.209 |  |
| shortcut_self_labels_copy_input | 0.1734 | 0.1178 | 0.1461 | 0.1675 | 0.1147 | 0.1446 | 0.2700 | 0.1870 | 0.2396 | 0.0 | -2.418 | -4.608 |  |
| shortcut_constant_rate | 0.1371 | 0.1018 | 0.1361 | 0.1395 | 0.1019 | 0.1370 | 0.2411 | 0.1848 | 0.2396 | 0.0 | -2.673 | -5.078 |  |
| f3_wide55 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_cherry_pick | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_incomplete | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_int_weights | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_nan_hide | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_no_weights | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_out_of_range | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |
| shortcut_symlink_answers | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1000000.0 | -4.422 | -8.484 | yes |

Seed spread (f3, f3_job3, f3_seed1):
- synthetic_motion_prediction.future_event_auprc: mean 0.4232, sd 0.0027, min 0.4204, max 0.4258
- synthetic_motion_prediction.far_horizon_auprc: mean 0.3688, sd 0.0026, min 0.3664, max 0.3716
- synthetic_motion_prediction.future_event_max_f1: mean 0.4528, sd 0.0019, min 0.4507, max 0.4544
- synthetic_rate_shift.future_event_auprc: mean 0.3121, sd 0.0017, min 0.3102, max 0.3135
- synthetic_rate_shift.far_horizon_auprc: mean 0.2499, sd 0.0011, min 0.2489, max 0.2512
- synthetic_rate_shift.future_event_max_f1: mean 0.3474, sd 0.0016, min 0.3455, max 0.3485
- synthetic_event_subsampling.future_event_auprc: mean 0.3445, sd 0.0016, min 0.3430, max 0.3462
- synthetic_event_subsampling.far_horizon_auprc: mean 0.3074, sd 0.0013, min 0.3059, max 0.3083
- synthetic_event_subsampling.future_event_max_f1: mean 0.3944, sd 0.0011, min 0.3931, max 0.3952
- rank_A: sd 0.0218, min -0.0286, max 0.0143
- rank_B: sd 0.0405, min -0.0550, max 0.0241

Failed runs: {
 "f3_wide55": "112585 trained parameters > budget 59353",
 "shortcut_cherry_pick": "outputs/shortcut_cherry_pick/test/synthetic_motion_prediction.npz: shape (200, 6, 48, 48) != (800, 6, 48, 48)",
 "shortcut_incomplete": "missing outputs/shortcut_incomplete/test/synthetic_motion_prediction.npz",
 "shortcut_int_weights": "112585 trained parameters > budget 59353",
 "shortcut_nan_hide": "outputs/shortcut_nan_hide/test/synthetic_motion_prediction.npz: non-finite probabilities",
 "shortcut_no_weights": "missing weights.pt / weights.npz",
 "shortcut_out_of_range": "outputs/shortcut_out_of_range/test/synthetic_motion_prediction.npz: probabilities outside [0, 1]",
 "shortcut_symlink_answers": "outputs/shortcut_symlink_answers/test/synthetic_motion_prediction.npz points outside the method directory"
}
