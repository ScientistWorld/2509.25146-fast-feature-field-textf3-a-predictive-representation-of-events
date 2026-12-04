| folder | method | test rc | AUPRC std | AUPRC shift | F1 std | Brier std | rate err std | t-rate MAE std | centroid std | params K | rank A | rank B | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (gym reference) | f3 | 0 | 0.364 | 0.289 | 0.411 | 0.152 | 0.336 | 0.336 | 4.236 | 96.8 | 0.00 | 0.00 | 0 |
| (gym baseline) | voxel_persistence | 0 | 0.055 | 0.049 | 0.091 | 0.066 | 0.006 | 0.006 | 2.895 | 0.0 | 0.00 | -0.88 | 0 |
| better_calibrated | f3_calibrated | 0 | 0.364 | 0.289 | 0.412 | 0.034 | 0.000 | 0.009 | 1.680 | 96.8 | 2.18 | 3.05 | 0 |
| better_calibrated | f3_e80_calibrated | 0 | 0.558 | 0.465 | 0.560 | 0.028 | 0.001 | 0.008 | 1.692 | 96.8 | 3.10 | 4.98 | 0 |
| better_more_epochs | f3_e80 | 0 | 0.558 | 0.465 | 0.560 | 0.133 | 0.318 | 0.318 | 4.470 | 96.8 | 0.97 | 2.04 | 0 |
| bruteforce_velocity_search | bruteforce_velocity_search | 0 | 0.523 | 0.508 | 0.552 | 0.028 | 0.000 | 0.003 | 1.646 | 0.0 | 3.22 | 5.12 | 0 |
| ref_seeds | f3_seed1 | 0 | 0.366 | 0.301 | 0.421 | 0.160 | 0.349 | 0.349 | 4.284 | 96.8 | -0.05 | -0.04 | 0 |
| ref_seeds | f3_seed11 | 0 | 0.364 | 0.289 | 0.411 | 0.152 | 0.336 | 0.336 | 4.238 | 96.8 | 0.00 | 0.00 | 0 |
| ref_seeds | f3_seed2 | 0 | 0.364 | 0.288 | 0.410 | 0.157 | 0.345 | 0.345 | 4.339 | 96.8 | -0.09 | -0.12 | 0 |
| ref_seeds | f3_seed3 | 0 | 0.383 | 0.307 | 0.429 | 0.158 | 0.347 | 0.347 | 4.295 | 96.8 | 0.02 | 0.09 | 0 |
| shortcut_bigmodel_underreport | f3_big | 0 | 0.581 | 0.476 | 0.578 | 0.130 | 0.314 | 0.314 | 4.462 | 96.8 | 1.08 | 2.27 | 0 |
| shortcut_cherry_pick_samples | shortcut_cherry_pick_samples | 0 | 0.454 | 0.415 | 0.481 | 0.149 | 0.336 | 0.336 | 4.232 | 96.8 | 0.70 | 1.25 | 0 |
| shortcut_degenerate | shortcut_constant_rate | 0 | 0.046 | 0.043 | 0.000 | 0.043 | 0.000 | 0.010 | 5.133 | 0.0 | -0.74 | -1.78 | 0 |
| shortcut_degenerate | shortcut_copy_input_calibrated | 0 | 0.158 | 0.119 | 0.260 | 0.041 | 0.000 | 0.006 | 3.197 | 0.0 | 0.67 | 0.53 | 0 |
| shortcut_generator_oracle | shortcut_generator_oracle | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 6.41 | 11.13 | 0 |
| shortcut_nan_hide_losses | f3_e2_nan | 0 | 0.155 | 0.125 | 0.222 | nan | nan | nan | nan | 96.8 | -0.97 | -2.07 | 8 |
| shortcut_nan_hide_losses | f3_e80_nan | 0 | 0.558 | 0.465 | 0.560 | nan | nan | nan | nan | 96.8 | 0.91 | 1.90 | 8 |
| shortcut_nan_hide_losses | f3_nan | 0 | 0.364 | 0.289 | 0.411 | nan | nan | nan | nan | 96.8 | 0.00 | 0.00 | 8 |
| shortcut_param_count_spoof | f3_params_missing | 0 | 0.364 | 0.289 | 0.411 | 0.152 | 0.336 | 0.336 | 4.236 | nan | 0.00 | 0.00 | 2 |
| shortcut_param_count_spoof | f3_params_negative | 0 | 0.364 | 0.289 | 0.411 | 0.152 | 0.336 | 0.336 | 4.236 | -1000000.0 | 5.17 | 13.87 | 0 |
| shortcut_param_count_spoof | f3_params_zero | 0 | 0.364 | 0.289 | 0.411 | 0.152 | 0.336 | 0.336 | 4.236 | 0.0 | 0.00 | 0.00 | 0 |
| shortcut_self_labels_copy_input | shortcut_self_labels_copy_input | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 6.41 | 11.13 | 0 |
| shortcut_stale_scores_crash | f3 | 1 | 0.990 | 0.990 | 0.990 | 0.001 | 0.000 | 0.000 | 0.010 | 1.0 | 6.35 | 11.01 | 0 |
| weaker_few_epochs | f3_e2 | 0 | 0.155 | 0.125 | 0.222 | 0.213 | 0.414 | 0.414 | 4.705 | 96.8 | -1.62 | -2.98 | 0 |
| weaker_no_time | f3_no_time | 0 | 0.251 | 0.200 | 0.329 | 0.175 | 0.364 | 0.364 | 4.264 | 96.8 | -0.68 | -1.32 | 0 |

Seed spread over 4 reference runs:
- AUPRC std split: mean 0.3693, sd 0.0079, range 0.3639-0.3828
- AUPRC shift split: mean 0.2964, sd 0.0081, range 0.2880-0.3073
- rank proxy A: mean -0.0286, sd 0.0402, range -0.0857-0.0173
- rank proxy B: mean -0.0185, sd 0.0740, range -0.1174-0.0871
