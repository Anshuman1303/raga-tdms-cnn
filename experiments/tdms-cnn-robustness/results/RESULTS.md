# TDMS-CNN: seeds, ablations and recording-level comparison

Follow-up to `experiments/tdms-cnn-pilot/results/`. Same inputs, folds and selected settings. Seeds 42, 142, 242; seed 42 of the full model and the linear model is the pilot's run (copied, not re-run). Protocols: D = recording-disjoint, E = album-grouped, F = artist-disjoint. Clip accuracy counts clips without a TDMS as incorrect. McNemar tests are exact and two-sided. Deviations and definitions are in `DEVIATIONS.md`; code in `experiments/tdms-cnn-robustness/results/code/`.

## Main findings

1. **Seeds.** The pilot's results hold: TDMS-CNN clip accuracy varies by at most 0.6 points over seeds (HMD D 81.6 ± 0.1, CMD D 66.7 ± 0.1).
2. **Position is what matters.** A translation-invariant CNN (no coordinate channels, global-average-pooling head) loses 14.4 points on HMD and 16.3 on CMD, every seed p < 1e-270. Supplying position through either the coordinate channels (GAP head kept: −2.1 / −4.7) or the flattened position-aware head (no coordinate channels: −0.9 / −0.4) recovers most of the loss.
3. **Minor choices.** Zero instead of circular padding: −0.5 (HMD), −0.2 (CMD, not significant). No square-root input: −0.4 / +0.1 (seed 42, not significant).
4. **Resolution.** The zero-padded, coordinate-free variant on a 48 × 48 grid is 2.5 (HMD) and 3.3 (CMD) points below the full model, every seed p < 1e-15.
5. **Recording level.** On CMD the TDMS-CNN beats whole-recording TDMS 1-NN (MKL and MB) by 4.0 to 7.5 points in every protocol, seed and aggregation (McNemar p ≤ 0.017). On HMD both are near ceiling and the differences are not significant.

## Clip level, selected settings (pooled clip accuracy, macro-F1, vote accuracy; %)

| Dataset | Protocol | Method | Clip acc. seed 42 / 142 / 242 | Clip acc. mean ± sd | Macro-F1 mean ± sd | Vote acc. mean ± sd |
|---|---|---|---|---|---|---|
| HMD | D | Linear softmax | 76.2 / 76.3 / 76.3 | 76.3 ± 0.0 | 75.5 ± 0.1 | 97.1 ± 0.5 |
| HMD | E | Linear softmax | 74.8 / 75.0 / 75.7 | 75.1 ± 0.5 | 73.7 ± 0.5 | 96.6 ± 0.5 |
| HMD | F | Linear softmax | 73.1 / 73.7 / 73.4 | 73.4 ± 0.3 | 71.8 ± 0.2 | 94.4 ± 0.5 |
| HMD | D | TDMS-CNN | 81.7 / 81.7 / 81.5 | 81.6 ± 0.1 | 81.0 ± 0.1 | 98.3 ± 0.3 |
| HMD | E | TDMS-CNN | 80.9 / 80.2 / 80.4 | 80.5 ± 0.3 | 79.4 ± 0.3 | 97.1 ± 1.0 |
| HMD | F | TDMS-CNN | 79.7 / 79.0 / 78.5 | 79.0 ± 0.6 | 77.8 ± 0.7 | 96.6 ± 0.5 |
| CMD | D | Linear softmax | 59.1 / 59.1 / 59.0 | 59.1 ± 0.0 | 58.6 ± 0.0 | 89.0 ± 0.3 |
| CMD | E | Linear softmax | 58.9 / 58.8 / 58.7 | 58.8 ± 0.1 | 58.3 ± 0.3 | 89.9 ± 0.6 |
| CMD | F | Linear softmax | 58.8 / 58.8 / 58.3 | 58.6 ± 0.3 | 57.6 ± 0.3 | 89.0 ± 0.6 |
| CMD | D | TDMS-CNN | 66.7 / 66.6 / 66.9 | 66.7 ± 0.1 | 66.5 ± 0.2 | 92.2 ± 1.2 |
| CMD | E | TDMS-CNN | 67.1 / 66.9 / 66.6 | 66.8 ± 0.2 | 66.8 ± 0.3 | 92.6 ± 0.5 |
| CMD | F | TDMS-CNN | 66.1 / 66.5 / 65.8 | 66.1 ± 0.4 | 65.7 ± 0.4 | 91.2 ± 0.8 |

## Drops (points)

| Dataset | Method | Comparison | Seed 42 (p) | Seed 142 (p) | Seed 242 (p) | Mean ± sd |
|---|---|---|---|---|---|---|
| HMD | TDMS MB | D - E | 1.1 (7.9e-06), deterministic |  |  | 1.1 |
| HMD | TDMS MB | D - F | 4.1 (3.3e-44), deterministic |  |  | 4.1 |
| HMD | TDMS MKL | D - E | 0.9 (0.001), deterministic |  |  | 0.9 |
| HMD | TDMS MKL | D - F | 4.2 (4.5e-45), deterministic |  |  | 4.2 |
| HMD | Linear softmax | D - E | 1.5 (5.1e-06) | 1.3 (5.5e-05) | 0.6 (0.050) | 1.1 ± 0.4 |
| HMD | Linear softmax | D - F | 3.1 (9.9e-20) | 2.6 (3.1e-15) | 2.8 (4.1e-18) | 2.9 ± 0.2 |
| HMD | TDMS-CNN | D - E | 0.8 (0.006) | 1.5 (2.2e-07) | 1.1 (1.7e-04) | 1.2 ± 0.4 |
| HMD | TDMS-CNN | D - F | 2.0 (1.5e-10) | 2.8 (1.7e-19) | 3.0 (3.0e-22) | 2.6 ± 0.5 |
| CMD | TDMS MB | D - E | 0.0 (1.000), deterministic |  |  | 0.0 |
| CMD | TDMS MB | D - F | 0.5 (0.051), deterministic |  |  | 0.5 |
| CMD | TDMS MKL | D - E | 0.2 (0.432), deterministic |  |  | 0.2 |
| CMD | TDMS MKL | D - F | 0.6 (0.019), deterministic |  |  | 0.6 |
| CMD | Linear softmax | D - E | 0.2 (0.599) | 0.2 (0.508) | 0.3 (0.358) | 0.2 ± 0.1 |
| CMD | Linear softmax | D - F | 0.3 (0.368) | 0.3 (0.401) | 0.7 (0.041) | 0.4 ± 0.2 |
| CMD | TDMS-CNN | D - E | -0.4 (0.261) | -0.3 (0.453) | 0.3 (0.454) | -0.1 ± 0.3 |
| CMD | TDMS-CNN | D - F | 0.5 (0.111) | 0.2 (0.672) | 1.1 (9.7e-04) | 0.6 ± 0.5 |

## Gain over TDMS MB (points; b / c, p)

| Dataset | Protocol | Method | Seed 42 | Seed 142 | Seed 242 | Mean ± sd |
|---|---|---|---|---|---|---|
| HMD | D | Linear softmax | +11.0 (2619 / 1106, 2.1e-139) | +11.0 (2606 / 1086, 4.8e-142) | +11.0 (2609 / 1087, 2.9e-142) | 11.0 ± 0.0 |
| HMD | E | Linear softmax | +10.6 (2596 / 1129, 6.1e-131) | +10.9 (2594 / 1096, 5.7e-138) | +11.6 (2655 / 1063, 5.9e-155) | 11.0 ± 0.5 |
| HMD | F | Linear softmax | +11.9 (2810 / 1164, 1.2e-154) | +12.5 (2842 / 1121, 7.0e-170) | +12.3 (2791 / 1100, 4.4e-167) | 12.2 ± 0.3 |
| HMD | D | TDMS-CNN | +16.4 (2959 / 694, < 1e-300) | +16.5 (2963 / 690, < 1e-300) | +16.3 (2953 / 712, 1.1e-321) | 16.4 ± 0.1 |
| HMD | E | TDMS-CNN | +16.8 (2970 / 661, < 1e-300) | +16.1 (2917 / 701, 9.8e-319) | +16.3 (2938 / 695, < 1e-300) | 16.4 ± 0.3 |
| HMD | F | TDMS-CNN | +18.5 (3239 / 686, < 1e-300) | +17.8 (3186 / 736, < 1e-300) | +17.3 (3112 / 727, < 1e-300) | 17.9 ± 0.6 |
| CMD | D | Linear softmax | +9.7 (2942 / 1522, 8.1e-102) | +9.7 (2933 / 1519, 3.1e-101) | +9.6 (2939 / 1528, 1.8e-100) | 9.7 ± 0.0 |
| CMD | E | Linear softmax | +9.5 (2927 / 1533, 3.2e-98) | +9.4 (2908 / 1527, 6.0e-97) | +9.3 (2919 / 1554, 6.6e-94) | 9.4 ± 0.1 |
| CMD | F | Linear softmax | +9.9 (2921 / 1474, 2.0e-107) | +9.9 (2910 / 1466, 1.9e-107) | +9.4 (2897 / 1517, 2.8e-97) | 9.7 ± 0.3 |
| CMD | D | TDMS-CNN | +17.3 (3434 / 904, < 1e-300) | +17.2 (3438 / 919, < 1e-300) | +17.5 (3484 / 926, < 1e-300) | 17.3 ± 0.1 |
| CMD | E | TDMS-CNN | +17.7 (3501 / 915, < 1e-300) | +17.5 (3535 / 977, < 1e-300) | +17.2 (3449 / 927, < 1e-300) | 17.5 ± 0.2 |
| CMD | F | TDMS-CNN | +17.3 (3449 / 924, < 1e-300) | +17.6 (3489 / 919, < 1e-300) | +16.9 (3411 / 944, < 1e-300) | 17.2 ± 0.4 |

## Gain over TDMS MKL (points; b / c, p)

| Dataset | Protocol | Method | Seed 42 | Seed 142 | Seed 242 | Mean ± sd |
|---|---|---|---|---|---|---|
| HMD | D | Linear softmax | +16.6 (3236 / 942, 2.4e-291) | +16.7 (3231 / 930, 1.4e-294) | +16.7 (3243 / 940, 2.3e-293) | 16.7 ± 0.0 |
| HMD | E | Linear softmax | +16.1 (3202 / 989, 3.4e-269) | +16.3 (3189 / 945, 2.0e-281) | +17.0 (3244 / 906, 1.4e-305) | 16.4 ± 0.5 |
| HMD | F | Linear softmax | +17.8 (3484 / 1036, 4.6e-306) | +18.3 (3489 / 966, < 1e-300) | +18.1 (3452 / 959, < 1e-300) | 18.1 ± 0.3 |
| HMD | D | TDMS-CNN | +22.1 (3680 / 634, < 1e-300) | +22.2 (3669 / 615, < 1e-300) | +21.9 (3649 / 627, < 1e-300) | 22.1 ± 0.1 |
| HMD | E | TDMS-CNN | +22.2 (3642 / 587, < 1e-300) | +21.5 (3614 / 652, < 1e-300) | +21.7 (3621 / 632, < 1e-300) | 21.8 ± 0.3 |
| HMD | F | TDMS-CNN | +24.3 (3968 / 613, < 1e-300) | +23.6 (3898 / 646, < 1e-300) | +23.1 (3838 / 651, < 1e-300) | 23.7 ± 0.6 |
| CMD | D | Linear softmax | +14.3 (3426 / 1332, 3.1e-209) | +14.3 (3414 / 1326, 7.6e-209) | +14.3 (3439 / 1354, 8.7e-206) | 14.3 ± 0.0 |
| CMD | E | Linear softmax | +14.3 (3464 / 1368, 3.1e-206) | +14.2 (3454 / 1371, 6.1e-204) | +14.1 (3451 / 1384, 2.7e-200) | 14.2 ± 0.1 |
| CMD | F | Linear softmax | +14.6 (3454 / 1317, 1.6e-217) | +14.6 (3431 / 1297, 5.2e-219) | +14.1 (3406 / 1336, 4.5e-205) | 14.4 ± 0.3 |
| CMD | D | TDMS-CNN | +21.9 (4017 / 813, < 1e-300) | +21.8 (4024 / 831, < 1e-300) | +22.1 (4025 / 793, < 1e-300) | 21.9 ± 0.1 |
| CMD | E | TDMS-CNN | +22.5 (4117 / 829, < 1e-300) | +22.3 (4154 / 894, < 1e-300) | +22.0 (4053 / 829, < 1e-300) | 22.3 ± 0.2 |
| CMD | F | TDMS-CNN | +22.0 (4037 / 822, < 1e-300) | +22.3 (4090 / 830, < 1e-300) | +21.6 (4013 / 856, < 1e-300) | 21.9 ± 0.4 |

## Ablations, protocol D (clip accuracy %, paired difference to the full model in points)

| Dataset | Variant | Seeds | Clip acc. mean ± sd | Full model, same seeds | Diff. seed 42 (b / c, p) | Diff. seed 142 (p) | Diff. seed 242 (p) | Diff. mean ± sd | Macro-F1 mean ± sd | Vote acc. mean ± sd |
|---|---|---|---|---|---|---|---|---|---|---|
| HMD | (a) zero padding | 3 | 81.1 ± 0.1 | 81.6 ± 0.1 | -0.6 (585 / 663, 0.029) | -0.5 (0.047) | -0.4 (0.106) | -0.5 ± 0.1 | 80.6 ± 0.1 | 98.0 ± 0.3 |
| HMD | (b) no coordinate channels | 3 | 80.8 ± 0.2 | 81.6 ± 0.1 | -0.9 (679 / 801, 0.002) | -1.2 (1.2e-05) | -0.5 (0.074) | -0.9 ± 0.4 | 80.2 ± 0.3 | 98.1 ± 0.5 |
| HMD | (c) global-average-pooling head | 3 | 79.6 ± 0.2 | 81.6 ± 0.1 | -2.1 (683 / 970, 1.8e-12) | -2.3 (9.6e-16) | -1.7 (1.4e-09) | -2.1 ± 0.3 | 78.7 ± 0.2 | 97.3 ± 0.0 |
| HMD | (d) plain CNN: (b) + (c) | 3 | 67.3 ± 0.6 | 81.6 ± 0.1 | -13.9 (621 / 2532, 8.4e-272) | -15.1 (8.2e-309) | -14.1 (4.7e-276) | -14.4 ± 0.6 | 65.7 ± 0.6 | 92.8 ± 0.7 |
| HMD | (e) no square-root input | 1 | 81.3 | 81.7 | -0.4 (619 / 677, 0.113) | not run | not run | -0.4 | 80.6 | 97.7 |
| HMD | (f) zero-padded CNN with flattened head, no coordinate channels: (a) + (b) | 3 | 80.6 ± 0.3 | 81.6 ± 0.1 | -0.8 (691 / 803, 0.004) | -1.0 (1.3e-04) | -1.2 (4.1e-05) | -1.0 ± 0.2 | 80.0 ± 0.3 | 98.0 ± 0.6 |
| HMD | (f48) as (f) on a 48 x 48 grid | 3 | 79.1 ± 0.2 | 81.6 ± 0.1 | -2.7 (665 / 1034, 3.2e-19) | -2.4 (8.8e-16) | -2.5 (1.2e-16) | -2.5 ± 0.2 | 78.3 ± 0.2 | 97.8 ± 1.3 |
| CMD | (a) zero padding | 3 | 66.5 ± 0.1 | 66.7 ± 0.1 | -0.1 (924 / 945, 0.644) | +0.0 (0.982) | -0.5 (0.099) | -0.2 ± 0.3 | 66.3 ± 0.2 | 92.1 ± 0.4 |
| CMD | (b) no coordinate channels | 3 | 66.4 ± 0.3 | 66.7 ± 0.1 | -0.3 (999 / 1046, 0.309) | -0.6 (0.058) | -0.2 (0.593) | -0.4 ± 0.2 | 66.1 ± 0.4 | 92.0 ± 0.9 |
| CMD | (c) global-average-pooling head | 3 | 62.0 ± 0.1 | 66.7 ± 0.1 | -4.7 (893 / 1580, 7.8e-44) | -4.7 (1.6e-43) | -4.8 (1.7e-45) | -4.7 ± 0.0 | 60.6 ± 0.2 | 86.9 ± 0.1 |
| CMD | (d) plain CNN: (b) + (c) | 3 | 50.4 ± 0.1 | 66.7 ± 0.1 | -16.1 (789 / 3149, < 1e-300) | -16.3 (< 1e-300) | -16.5 (< 1e-300) | -16.3 ± 0.2 | 47.5 ± 0.1 | 74.6 ± 0.4 |
| CMD | (e) no square-root input | 1 | 66.8 | 66.7 | +0.1 (937 / 919, 0.693) | not run | not run | 0.1 | 66.6 | 91.9 |
| CMD | (f) zero-padded CNN with flattened head, no coordinate channels: (a) + (b) | 3 | 66.0 ± 0.2 | 66.7 ± 0.1 | -0.7 (972 / 1074, 0.026) | -0.3 (0.282) | -1.0 (0.002) | -0.7 ± 0.3 | 65.6 ± 0.2 | 90.6 ± 1.3 |
| CMD | (f48) as (f) on a 48 x 48 grid | 3 | 63.4 ± 0.3 | 66.7 ± 0.1 | -3.3 (1002 / 1479, 9.2e-22) | -2.9 (1.6e-17) | -3.8 (1.4e-29) | -3.3 ± 0.5 | 62.5 ± 0.5 | 90.5 ± 0.7 |

## Recording level (accuracy %, 95% bootstrap CI)

| Dataset | Protocol | Method | Seed | Correct / n | Acc. [95% CI] | vs whole-rec. TDMS MKL: diff. (b / c, p) | vs whole-rec. TDMS MB: diff. (b / c, p) |
|---|---|---|---|---|---|---|---|
| HMD | D | TDMS 1-NN whole recording, MKL |  | 295 / 300 | 98.3 [96.7, 99.7] |  |  |
| HMD | D | TDMS 1-NN clip vote, MKL |  | 289 / 300 | 96.3 [94.0, 98.3] |  |  |
| HMD | D | TDMS 1-NN whole recording, MB |  | 295 / 300 | 98.3 [96.7, 99.7] |  |  |
| HMD | D | TDMS 1-NN clip vote, MB |  | 289 / 300 | 96.3 [94.0, 98.3] |  |  |
| HMD | D | TDMS-CNN, clip majority vote | 42 | 294 / 300 | 98.0 [96.3, 99.3] | -0.3 (4 / 5, 1.000) | -0.3 (4 / 5, 1.000) |
| HMD | D | TDMS-CNN, mean clip probability | 42 | 296 / 300 | 98.7 [97.3, 99.7] | +0.3 (4 / 3, 1.000) | +0.3 (4 / 3, 1.000) |
| HMD | D | TDMS-CNN, clip majority vote | 142 | 295 / 300 | 98.3 [96.7, 99.7] | +0.0 (4 / 4, 1.000) | +0.0 (4 / 4, 1.000) |
| HMD | D | TDMS-CNN, mean clip probability | 142 | 295 / 300 | 98.3 [96.7, 99.7] | +0.0 (4 / 4, 1.000) | +0.0 (4 / 4, 1.000) |
| HMD | D | TDMS-CNN, clip majority vote | 242 | 296 / 300 | 98.7 [97.3, 99.7] | +0.3 (4 / 3, 1.000) | +0.3 (4 / 3, 1.000) |
| HMD | D | TDMS-CNN, mean clip probability | 242 | 296 / 300 | 98.7 [97.3, 99.7] | +0.3 (4 / 3, 1.000) | +0.3 (4 / 3, 1.000) |
| HMD | E | TDMS 1-NN whole recording, MKL |  | 288 / 300 | 96.0 [93.7, 98.0] |  |  |
| HMD | E | TDMS 1-NN clip vote, MKL |  | 278 / 300 | 92.7 [89.7, 95.3] |  |  |
| HMD | E | TDMS 1-NN whole recording, MB |  | 288 / 300 | 96.0 [93.7, 98.0] |  |  |
| HMD | E | TDMS 1-NN clip vote, MB |  | 283 / 300 | 94.3 [91.7, 96.7] |  |  |
| HMD | E | TDMS-CNN, clip majority vote | 42 | 293 / 300 | 97.7 [96.0, 99.3] | +1.7 (9 / 4, 0.267) | +1.7 (9 / 4, 0.267) |
| HMD | E | TDMS-CNN, mean clip probability | 42 | 293 / 300 | 97.7 [96.0, 99.3] | +1.7 (9 / 4, 0.267) | +1.7 (9 / 4, 0.267) |
| HMD | E | TDMS-CNN, clip majority vote | 142 | 293 / 300 | 97.7 [96.0, 99.3] | +1.7 (10 / 5, 0.302) | +1.7 (10 / 5, 0.302) |
| HMD | E | TDMS-CNN, mean clip probability | 142 | 294 / 300 | 98.0 [96.3, 99.3] | +2.0 (10 / 4, 0.180) | +2.0 (10 / 4, 0.180) |
| HMD | E | TDMS-CNN, clip majority vote | 242 | 288 / 300 | 96.0 [93.7, 98.0] | +0.0 (7 / 7, 1.000) | +0.0 (7 / 7, 1.000) |
| HMD | E | TDMS-CNN, mean clip probability | 242 | 289 / 300 | 96.3 [94.0, 98.3] | +0.3 (8 / 7, 1.000) | +0.3 (8 / 7, 1.000) |
| HMD | F | TDMS 1-NN whole recording, MKL |  | 288 / 300 | 96.0 [93.7, 98.0] |  |  |
| HMD | F | TDMS 1-NN clip vote, MKL |  | 275 / 300 | 91.7 [88.3, 94.7] |  |  |
| HMD | F | TDMS 1-NN whole recording, MB |  | 288 / 300 | 96.0 [93.7, 98.0] |  |  |
| HMD | F | TDMS 1-NN clip vote, MB |  | 276 / 300 | 92.0 [89.0, 95.0] |  |  |
| HMD | F | TDMS-CNN, clip majority vote | 42 | 288 / 300 | 96.0 [93.7, 98.0] | +0.0 (6 / 6, 1.000) | +0.0 (6 / 6, 1.000) |
| HMD | F | TDMS-CNN, mean clip probability | 42 | 290 / 300 | 96.7 [94.7, 98.7] | +0.7 (7 / 5, 0.774) | +0.7 (7 / 5, 0.774) |
| HMD | F | TDMS-CNN, clip majority vote | 142 | 291 / 300 | 97.0 [95.0, 98.7] | +1.0 (9 / 6, 0.607) | +1.0 (9 / 6, 0.607) |
| HMD | F | TDMS-CNN, mean clip probability | 142 | 291 / 300 | 97.0 [95.0, 98.7] | +1.0 (9 / 6, 0.607) | +1.0 (9 / 6, 0.607) |
| HMD | F | TDMS-CNN, clip majority vote | 242 | 290 / 300 | 96.7 [94.3, 98.7] | +0.7 (7 / 5, 0.774) | +0.7 (7 / 5, 0.774) |
| HMD | F | TDMS-CNN, mean clip probability | 242 | 293 / 300 | 97.7 [95.7, 99.3] | +1.7 (8 / 3, 0.227) | +1.7 (8 / 3, 0.227) |
| CMD | D | TDMS 1-NN whole recording, MKL |  | 417 / 480 | 86.9 [83.8, 89.8] |  |  |
| CMD | D | TDMS 1-NN clip vote, MKL |  | 377 / 480 | 78.5 [74.8, 82.3] |  |  |
| CMD | D | TDMS 1-NN whole recording, MB |  | 416 / 480 | 86.7 [83.5, 89.6] |  |  |
| CMD | D | TDMS 1-NN clip vote, MB |  | 394 / 480 | 82.1 [78.5, 85.4] |  |  |
| CMD | D | TDMS-CNN, clip majority vote | 42 | 447 / 480 | 93.1 [90.8, 95.4] | +6.2 (44 / 14, 1.0e-04) | +6.5 (45 / 14, 6.5e-05) |
| CMD | D | TDMS-CNN, mean clip probability | 42 | 446 / 480 | 92.9 [90.4, 95.2] | +6.0 (44 / 15, 2.0e-04) | +6.2 (45 / 15, 1.3e-04) |
| CMD | D | TDMS-CNN, clip majority vote | 142 | 444 / 480 | 92.5 [90.0, 94.8] | +5.6 (40 / 13, 2.7e-04) | +5.8 (41 / 13, 1.8e-04) |
| CMD | D | TDMS-CNN, mean clip probability | 142 | 445 / 480 | 92.7 [90.2, 95.0] | +5.8 (42 / 14, 2.3e-04) | +6.0 (43 / 14, 1.5e-04) |
| CMD | D | TDMS-CNN, clip majority vote | 242 | 436 / 480 | 90.8 [88.1, 93.3] | +4.0 (38 / 19, 0.016) | +4.2 (39 / 19, 0.012) |
| CMD | D | TDMS-CNN, mean clip probability | 242 | 438 / 480 | 91.2 [88.5, 93.8] | +4.4 (38 / 17, 0.006) | +4.6 (39 / 17, 0.005) |
| CMD | E | TDMS 1-NN whole recording, MKL |  | 413 / 480 | 86.0 [82.9, 89.2] |  |  |
| CMD | E | TDMS 1-NN clip vote, MKL |  | 379 / 480 | 79.0 [75.2, 82.5] |  |  |
| CMD | E | TDMS 1-NN whole recording, MB |  | 413 / 480 | 86.0 [82.9, 89.2] |  |  |
| CMD | E | TDMS 1-NN clip vote, MB |  | 393 / 480 | 81.9 [78.3, 85.2] |  |  |
| CMD | E | TDMS-CNN, clip majority vote | 42 | 442 / 480 | 92.1 [89.6, 94.4] | +6.0 (44 / 15, 2.0e-04) | +6.0 (44 / 15, 2.0e-04) |
| CMD | E | TDMS-CNN, mean clip probability | 42 | 447 / 480 | 93.1 [90.6, 95.4] | +7.1 (47 / 13, 1.2e-05) | +7.1 (47 / 13, 1.2e-05) |
| CMD | E | TDMS-CNN, clip majority vote | 142 | 446 / 480 | 92.9 [90.6, 95.0] | +6.9 (46 / 13, 1.9e-05) | +6.9 (46 / 13, 1.9e-05) |
| CMD | E | TDMS-CNN, mean clip probability | 142 | 449 / 480 | 93.5 [91.2, 95.6] | +7.5 (46 / 10, 1.2e-06) | +7.5 (46 / 10, 1.2e-06) |
| CMD | E | TDMS-CNN, clip majority vote | 242 | 446 / 480 | 92.9 [90.6, 95.2] | +6.9 (43 / 10, 5.6e-06) | +6.9 (43 / 10, 5.6e-06) |
| CMD | E | TDMS-CNN, mean clip probability | 242 | 442 / 480 | 92.1 [89.6, 94.4] | +6.0 (40 / 11, 5.7e-05) | +6.0 (40 / 11, 5.7e-05) |
| CMD | F | TDMS 1-NN whole recording, MKL |  | 410 / 480 | 85.4 [82.1, 88.5] |  |  |
| CMD | F | TDMS 1-NN clip vote, MKL |  | 372 / 480 | 77.5 [73.8, 81.2] |  |  |
| CMD | F | TDMS 1-NN whole recording, MB |  | 410 / 480 | 85.4 [82.1, 88.5] |  |  |
| CMD | F | TDMS 1-NN clip vote, MB |  | 381 / 480 | 79.4 [75.6, 82.9] |  |  |
| CMD | F | TDMS-CNN, clip majority vote | 42 | 434 / 480 | 90.4 [87.7, 92.9] | +5.0 (48 / 24, 0.006) | +5.0 (48 / 24, 0.006) |
| CMD | F | TDMS-CNN, mean clip probability | 42 | 434 / 480 | 90.4 [87.7, 92.9] | +5.0 (48 / 24, 0.006) | +5.0 (48 / 24, 0.006) |
| CMD | F | TDMS-CNN, clip majority vote | 142 | 438 / 480 | 91.2 [88.8, 93.8] | +5.8 (48 / 20, 9.1e-04) | +5.8 (48 / 20, 9.1e-04) |
| CMD | F | TDMS-CNN, mean clip probability | 142 | 441 / 480 | 91.9 [89.4, 94.4] | +6.5 (48 / 17, 1.5e-04) | +6.5 (48 / 17, 1.5e-04) |
| CMD | F | TDMS-CNN, clip majority vote | 242 | 442 / 480 | 92.1 [89.6, 94.4] | +6.7 (49 / 17, 1.0e-04) | +6.7 (49 / 17, 1.0e-04) |
| CMD | F | TDMS-CNN, mean clip probability | 242 | 443 / 480 | 92.3 [89.8, 94.6] | +6.9 (50 / 17, 6.7e-05) | +6.9 (50 / 17, 6.7e-05) |

## Recording level, TDMS-CNN mean ± sd over seeds

| Dataset | Protocol | Aggregation | Seeds | Per seed | Mean ± sd |
|---|---|---|---|---|---|
| HMD | D | TDMS-CNN, clip majority vote | 3 | 98.00 98.33 98.67 | 98.3 ± 0.3 |
| HMD | D | TDMS-CNN, mean clip probability | 3 | 98.67 98.33 98.67 | 98.6 ± 0.2 |
| HMD | E | TDMS-CNN, clip majority vote | 3 | 97.67 97.67 96.00 | 97.1 ± 1.0 |
| HMD | E | TDMS-CNN, mean clip probability | 3 | 97.67 98.00 96.33 | 97.3 ± 0.9 |
| HMD | F | TDMS-CNN, clip majority vote | 3 | 96.00 97.00 96.67 | 96.6 ± 0.5 |
| HMD | F | TDMS-CNN, mean clip probability | 3 | 96.67 97.00 97.67 | 97.1 ± 0.5 |
| CMD | D | TDMS-CNN, clip majority vote | 3 | 93.12 92.50 90.83 | 92.2 ± 1.2 |
| CMD | D | TDMS-CNN, mean clip probability | 3 | 92.92 92.71 91.25 | 92.3 ± 0.9 |
| CMD | E | TDMS-CNN, clip majority vote | 3 | 92.08 92.92 92.92 | 92.6 ± 0.5 |
| CMD | E | TDMS-CNN, mean clip probability | 3 | 93.12 93.54 92.08 | 92.9 ± 0.8 |
| CMD | F | TDMS-CNN, clip majority vote | 3 | 90.42 91.25 92.08 | 91.2 ± 0.8 |
| CMD | F | TDMS-CNN, mean clip probability | 3 | 90.42 91.88 92.29 | 91.5 ± 1.0 |

## GPU time (new runs only; seed-42 full runs are the pilot's)

- cnn full: 60 folds, train_seconds 4.13 h, paused 0 s, mean epochs 36.5
- cnn gap: 30 folds, train_seconds 3.36 h, paused 0 s, mean epochs 68.6
- cnn nocoord: 30 folds, train_seconds 1.51 h, paused 0 s, mean epochs 31.1
- cnn nosqrt: 10 folds, train_seconds 0.62 h, paused 0 s, mean epochs 38.3
- cnn plain: 30 folds, train_seconds 2.88 h, paused 0 s, mean epochs 59.1
- cnn zeropad: 30 folds, train_seconds 1.52 h, paused 0 s, mean epochs 37.4
- cnn zpnc: 30 folds, train_seconds 1.26 h, paused 0 s, mean epochs 32.6
- cnn zpnc48: 30 folds, train_seconds 0.22 h, paused 0 s, mean epochs 30.5
- linear full: 60 folds, train_seconds 0.60 h, paused 0 s, mean epochs 56.1
- total: 310 folds, 16.09 h
- fold processes: 310 ended, wall-clock in fold processes 16.66 h, lock wait 0.00 h, failed 0, retries 0
- first start 2026-12-07 21:53:41, last end 2026-12-08 15:10:05
