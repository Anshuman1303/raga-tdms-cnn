# Learned classifiers on per-clip TDMS surfaces versus TDMS 1-NN (30 s clips, HMD and CMD): results

## 1. Setup

- **Machine:** NVIDIA GeForce RTX 5070 Laptop GPU, Windows 11. Runs on 7 Dec 2026, 16:49 to 20:44 (`driver_events.jsonl`).
- **Environment:** the Python environment of the pitch-CNN and clip-leakage runs: Python 3.12.16, torch 2.11.0+cu128, CUDA 12.8, cuDNN 91900, numpy 2.4.3, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6 (`environment.txt`).
- **Clips and TDMS surfaces:** reused unchanged from the clip-leakage run (`experiments/clip-leakage-compmusic/work/tdms_<ds>.npy`; no TDMS was recomputed). HMD 13779 clips (300 recordings, 30 rāgas), CMD 14631 clips (480 recordings, 40 rāgas). Rows follow `experiments/clip-leakage-compmusic/results/clip_folds_<ds>.csv` (sorted by `mbid`, `chunk_index`). Each stored surface is 121 × 121 float64, already power-compressed (α 0.75), Gaussian-smoothed (σ 2 bins) and L1-normalised. Clips without a TDMS (HMD 6, CMD 39) are stored as NaN rows.
- **Distance matrices:** `dist_<ds>_<MKL|MB>.npy` (clip × clip over the clips with a TDMS, rows and columns in `ok_index_<ds>.npy` order, diagonal +inf), from the same run.
- **Folds:** `fold_recording` (D), `fold_album` (E), `fold_artist` (F) per recording from `reference_folds/folds_<ds>.csv`, given to every clip of the recording. Learned classifiers: test fold k, validation fold (k + 1) % 5, training = the other three folds (as arm A of the pitch CNN). Asserted for every fold: no recording, and for E and F no album or artist, is in more than one of training, validation and test.
- **Network input** (`s01_prepare_inputs.py`, `inputs_info.json`): bin 120 (cents 1195–1199) is added to bin 0 (cents 0–4) on both axes, giving a 120 × 120 torus grid of 10-cent bins (the sum stays 1). Then x → sqrt(14400 · x). Mean input value 0.71 (HMD) and 0.72 (CMD) over the first 2,000 clips with a TDMS. Clips without a TDMS are never trained on. At test time they get no prediction and count as incorrect.
- **Models** (`train_fold.py`):
  - *Linear softmax:* one linear layer on the flattened 14,400-dimensional input, each cell standardised with the training clips' mean and sd. Parameters: 432,030 (HMD), 576,040 (CMD).
  - *TDMS-CNN:* input of 1 surface channel plus 4 coordinate channels (sin and cos of 2πj/120 for row and column). Four blocks [3 × 3 convolution with circular padding → BatchNorm → ReLU → max-pool], 32/64/128/128 channels, pools 2, 2, 2, 3 (120 → 60 → 30 → 15 → 5). Position-aware head: 1 × 1 convolution 128 → 32 (BatchNorm, ReLU), flatten (800), dropout, Linear 800 → 128, ReLU, dropout, Linear 128 → C. There is no global average pooling. Parameters: 352,702 (HMD), 353,992 (CMD).
  - *Training:* Adam, cross-entropy, batch 128 clips, fp32. ReduceLROnPlateau (patience 5, factor 0.5) and early stopping (patience 10, cap 100 epochs) on validation clip macro-F1, with the best epoch restored. BatchNorm statistics are recomputed over the training clips before every evaluation, then eval mode is used. Seed 42 (PyTorch seeded with 42 + fold).
- **Metrics** (as in the clip-leakage run): pooled clip accuracy over all clips (clips without a TDMS are incorrect); macro-F1 over the rāgas present in the test clips; recording vote accuracy (majority over the recording's clips with a prediction; ties go to the smallest mean nearest-neighbour distance for TDMS, and to the highest mean probability or fused score for the classifiers); fold mean and sample sd of clip accuracy. Exact two-sided binomial McNemar test on all clips matched on (`mbid`, `chunk_index`).

## 2. Step 0: verification and TDMS 1-NN under D, E and F

TDMS 1-NN used the clip-leakage rule (`s00_tdms_baseline.py`). The reference set is the clips with a TDMS in the four other folds. The matrix shortlists clips within 1e-7·|min| + 1e-13 of the masked minimum, and the unchanged ported distance function is evaluated on the shortlist. Ties go to `default_rng(42)`. Infinite MB distances stay in the matrix as the largest distance. No nearest neighbour was at an infinite distance (asserted).

- **Reproduction of protocol TD** (`td_reproduction.txt`): for HMD and CMD, MKL and MB, protocol D gives the same fold, prediction, nearest-neighbour clip and correctness as the published `predictions_tdms.csv` (TD) for every clip. Clip accuracy: HMD MKL 59.576167 and MB 65.244212, CMD MKL 44.781628 and MB 49.388285, equal to the published values. Macro-F1, vote accuracy and accuracy over clips with a TDMS also agree with the published TD rows of `summary.csv` for the pooled set and each fold (24 rows; largest difference 1.4e-14, from floating-point summation order; `td_metric_check.txt`).
- Shortlists with more than one candidate: 0. Ties at the nearest distance: 0, in every dataset × protocol × variant (`step0_stats.csv`).

## 3. Table 1: clip accuracy (%), all methods

| Dataset | Protocol | Method | Clip acc. | Macro-F1 | Vote acc. | Fold mean ± sd | Acc., clips with a TDMS |
|---|---|---|---|---|---|---|---|
| HMD | D: recording-disjoint | TDMS 1-NN, MKL | 59.6 | 58.7 | 96.3 | 59.6 ± 2.3 | 59.6 |
| HMD | D: recording-disjoint | TDMS 1-NN, MB | 65.2 | 64.2 | 96.3 | 65.3 ± 2.1 | 65.3 |
| HMD | D: recording-disjoint | Linear softmax | 76.2 | 75.4 | 96.7 | 76.2 ± 1.3 | 76.3 |
| HMD | D: recording-disjoint | TDMS-CNN | 81.7 | 81.1 | 98.0 | 81.7 ± 0.5 | 81.7 |
| HMD | D: recording-disjoint | Fusion (TDMS-CNN + TDMS MB) | 82.2 | 81.7 | 98.0 | 82.2 ± 0.6 | 82.2 |
| HMD | E: album-grouped | TDMS 1-NN, MKL | 58.7 | 57.5 | 92.7 | 58.7 ± 2.0 | 58.7 |
| HMD | E: album-grouped | TDMS 1-NN, MB | 64.1 | 62.7 | 94.3 | 64.1 ± 1.9 | 64.1 |
| HMD | E: album-grouped | Linear softmax | 74.8 | 73.2 | 97.0 | 74.7 ± 2.3 | 74.8 |
| HMD | E: album-grouped | TDMS-CNN | 80.9 | 79.8 | 97.7 | 80.9 ± 1.7 | 80.9 |
| HMD | E: album-grouped | Fusion (TDMS-CNN + TDMS MB) | 81.2 | 80.1 | 97.7 | 81.1 ± 1.6 | 81.2 |
| HMD | F: artist-disjoint | TDMS 1-NN, MKL | 55.4 | 53.6 | 91.7 | 55.0 ± 4.8 | 55.4 |
| HMD | F: artist-disjoint | TDMS 1-NN, MB | 61.2 | 59.2 | 92.0 | 61.0 ± 5.0 | 61.2 |
| HMD | F: artist-disjoint | Linear softmax | 73.1 | 71.7 | 95.0 | 72.7 ± 4.4 | 73.2 |
| HMD | F: artist-disjoint | TDMS-CNN | 79.7 | 78.5 | 96.0 | 79.3 ± 4.5 | 79.7 |
| HMD | F: artist-disjoint | Fusion (TDMS-CNN + TDMS MB) | 80.0 | 78.7 | 96.0 | 79.6 ± 4.5 | 80.0 |
| CMD | D: recording-disjoint | TDMS 1-NN, MKL | 44.8 | 42.9 | 78.5 | 44.7 ± 2.4 | 44.9 |
| CMD | D: recording-disjoint | TDMS 1-NN, MB | 49.4 | 48.3 | 82.1 | 49.3 ± 2.8 | 49.5 |
| CMD | D: recording-disjoint | Linear softmax | 59.1 | 58.5 | 89.0 | 59.0 ± 4.7 | 59.3 |
| CMD | D: recording-disjoint | TDMS-CNN | 66.7 | 66.4 | 93.1 | 66.6 ± 3.8 | 66.9 |
| CMD | D: recording-disjoint | Fusion (TDMS-CNN + TDMS MB) | 66.9 | 66.7 | 92.9 | 66.8 ± 3.8 | 67.1 |
| CMD | E: album-grouped | TDMS 1-NN, MKL | 44.6 | 42.7 | 79.0 | 44.6 ± 1.0 | 44.7 |
| CMD | E: album-grouped | TDMS 1-NN, MB | 49.4 | 48.2 | 81.9 | 49.4 ± 1.0 | 49.5 |
| CMD | E: album-grouped | Linear softmax | 58.9 | 58.6 | 89.8 | 58.9 ± 0.9 | 59.1 |
| CMD | E: album-grouped | TDMS-CNN | 67.1 | 67.0 | 92.1 | 67.0 ± 0.9 | 67.2 |
| CMD | E: album-grouped | Fusion (TDMS-CNN + TDMS MB) | 67.9 | 67.9 | 93.3 | 67.8 ± 0.9 | 68.0 |
| CMD | F: artist-disjoint | TDMS 1-NN, MKL | 44.2 | 42.1 | 77.5 | 44.2 ± 0.8 | 44.3 |
| CMD | F: artist-disjoint | TDMS 1-NN, MB | 48.9 | 47.3 | 79.4 | 48.9 ± 1.0 | 49.0 |
| CMD | F: artist-disjoint | Linear softmax | 58.8 | 57.8 | 88.3 | 58.9 ± 2.7 | 58.9 |
| CMD | F: artist-disjoint | TDMS-CNN | 66.1 | 65.6 | 90.4 | 66.3 ± 2.8 | 66.3 |
| CMD | F: artist-disjoint | Fusion (TDMS-CNN + TDMS MB) | 66.5 | 66.1 | 90.4 | 66.6 ± 2.7 | 66.6 |

All values are pooled over HMD 13779 and CMD 14631 test clips (every clip is tested once per protocol). Vote accuracy is over HMD 300 and CMD 480 recordings. Linear softmax and TDMS-CNN use the selected settings (Table 4). Fusion settings are in Table 5. The TDMS 1-NN rows for D are the published TD results, reproduced. Per-fold values are in `summary.csv`.

Reference (copied from `experiments/clip-leakage-compmusic/results/RESULTS.md`, protocol ND, the same recording-disjoint folds): pitch CNN arm A chunk accuracy, seed 42, HMD 51.5, CMD 40.9.

## 4. Table 2: paired McNemar tests against TDMS 1-NN (same protocol)

| Dataset | Protocol | Method | Acc. | vs TDMS MKL: diff. (b / c), p | vs TDMS MB: diff. (b / c), p |
|---|---|---|---|---|---|
| HMD | D | Linear | 76.2 | +16.6 (3236 / 942), 2.4e-291 | +11.0 (2619 / 1106), 2.1e-139 |
| HMD | D | TDMS-CNN | 81.7 | +22.1 (3680 / 634), < 1e-300 | +16.4 (2959 / 694), < 1e-300 |
| HMD | D | Fusion | 82.2 | +22.6 (3659 / 544), < 1e-300 | +16.9 (2925 / 591), < 1e-300 |
| HMD | E | Linear | 74.8 | +16.1 (3202 / 989), 3.4e-269 | +10.6 (2596 / 1129), 6.1e-131 |
| HMD | E | TDMS-CNN | 80.9 | +22.2 (3642 / 587), < 1e-300 | +16.8 (2970 / 661), < 1e-300 |
| HMD | E | Fusion | 81.2 | +22.5 (3647 / 553), < 1e-300 | +17.0 (2965 / 617), < 1e-300 |
| HMD | F | Linear | 73.1 | +17.8 (3484 / 1036), 4.6e-306 | +11.9 (2810 / 1164), 1.2e-154 |
| HMD | F | TDMS-CNN | 79.7 | +24.3 (3968 / 613), < 1e-300 | +18.5 (3239 / 686), < 1e-300 |
| HMD | F | Fusion | 80.0 | +24.6 (3910 / 518), < 1e-300 | +18.8 (3148 / 558), < 1e-300 |
| CMD | D | Linear | 59.1 | +14.3 (3426 / 1332), 3.1e-209 | +9.7 (2942 / 1522), 8.1e-102 |
| CMD | D | TDMS-CNN | 66.7 | +21.9 (4017 / 813), < 1e-300 | +17.3 (3434 / 904), < 1e-300 |
| CMD | D | Fusion | 66.9 | +22.1 (4008 / 768), < 1e-300 | +17.5 (3400 / 834), < 1e-300 |
| CMD | E | Linear | 58.9 | +14.3 (3464 / 1368), 3.1e-206 | +9.5 (2927 / 1533), 3.2e-98 |
| CMD | E | TDMS-CNN | 67.1 | +22.5 (4117 / 829), < 1e-300 | +17.7 (3501 / 915), < 1e-300 |
| CMD | E | Fusion | 67.9 | +23.3 (4065 / 660), < 1e-300 | +18.5 (3410 / 707), < 1e-300 |
| CMD | F | Linear | 58.8 | +14.6 (3454 / 1317), 1.6e-217 | +9.9 (2921 / 1474), 2.0e-107 |
| CMD | F | TDMS-CNN | 66.1 | +22.0 (4037 / 822), < 1e-300 | +17.3 (3449 / 924), < 1e-300 |
| CMD | F | Fusion | 66.5 | +22.3 (3999 / 739), < 1e-300 | +17.6 (3387 / 817), < 1e-300 |

diff. = method − TDMS, in points. b = clips correct for the method only, c = clips correct for TDMS only. All clips are matched (HMD 13779, CMD 14631). TDMS predictions: D from the published TD predictions, E and F from Step 0. "< 1e-300": `scipy.stats.binomtest` underflows to 0. File: `mcnemar_vs_tdms.csv`.

Fusion against the TDMS-CNN alone (same file, `vs` = TDMS-CNN):

| Dataset | Protocol | Fusion acc. | TDMS-CNN acc. | Diff. | b / c | p |
|---|---|---|---|---|---|---|
| HMD | D | 82.2 | 81.7 | +0.5 | 120 / 51 | 1.4e-07 |
| HMD | E | 81.2 | 80.9 | +0.3 | 48 / 9 | 1.5e-07 |
| HMD | F | 80.0 | 79.7 | +0.3 | 136 / 99 | 0.019 |
| CMD | D | 66.9 | 66.7 | +0.2 | 74 / 38 | 8.6e-04 |
| CMD | E | 67.9 | 67.1 | +0.8 | 255 / 138 | 3.8e-09 |
| CMD | F | 66.5 | 66.1 | +0.3 | 130 / 85 | 0.003 |

## 5. Table 3: drops between protocols (points)

| Dataset | Method | D | E | F | D − E (b / c, p) | D − F (b / c, p) |
|---|---|---|---|---|---|---|
| HMD | TDMS MKL | 59.6 | 58.7 | 55.4 | 0.9 (736 / 615, 0.001) | 4.2 (1158 / 576, 4.5e-45) |
| HMD | TDMS MB | 65.2 | 64.1 | 61.2 | 1.1 (681 / 525, 7.9e-06) | 4.1 (1103 / 542, 3.3e-44) |
| HMD | Linear | 76.2 | 74.8 | 73.1 | 1.5 (1073 / 871, 5.1e-06) | 3.1 (1324 / 896, 9.9e-20) |
| HMD | TDMS-CNN | 81.7 | 80.9 | 79.7 | 0.8 (859 / 747, 0.006) | 2.0 (1042 / 769, 1.5e-10) |
| HMD | Fusion | 82.2 | 81.2 | 80.0 | 1.0 (858 / 716, 3.8e-04) | 2.2 (1042 / 737, 5.0e-13) |
| CMD | TDMS MKL | 44.8 | 44.6 | 44.2 | 0.2 (648 / 619, 0.432) | 0.6 (743 / 654, 0.019) |
| CMD | TDMS MB | 49.4 | 49.4 | 48.9 | 0.0 (615 / 614, 1.000) | 0.5 (718 / 645, 0.051) |
| CMD | Linear | 59.1 | 58.9 | 58.8 | 0.2 (1237 / 1210, 0.599) | 0.3 (1273 / 1227, 0.368) |
| CMD | TDMS-CNN | 66.7 | 67.1 | 66.1 | -0.4 (1128 / 1183, 0.261) | 0.5 (1206 / 1128, 0.111) |
| CMD | Fusion | 66.9 | 67.9 | 66.5 | -0.9 (1056 / 1192, 0.004) | 0.5 (1165 / 1096, 0.153) |

Pooled clip accuracy. b = clips correct under D only, c = correct under E (or F) only; paired McNemar test on the same clips. Drops are computed from unrounded accuracies. File: `drops.csv`.

## 6. Table 4: settings tried and selection

| Dataset | Setting | Model | lr | Weight decay | Dropout | Mean val. macro-F1 (D, 5 folds) | Selected | D test clip acc. |
|---|---|---|---|---|---|---|---|---|
| HMD | lin_wd1e-4 | linear | 0.001 | 0.0001 | 0 | 72.1 | no | 73.2 |
| HMD | lin_wd1e-3 | linear | 0.001 | 0.001 | 0 | 72.5 | no | 73.1 |
| HMD | lin_wd1e-2 | linear | 0.001 | 0.01 | 0 | 73.6 | no | 74.4 |
| HMD | lin_wd1e-1 | linear | 0.001 | 0.1 | 0 | 75.2 | yes | 76.2 |
| HMD | lin_wd1e0 | linear | 0.001 | 1 | 0 | 74.9 | no | 76.4 |
| HMD | cnn_wd1e-4_do0.3 | cnn | 0.001 | 0.0001 | 0.3 | 81.1 | yes | 81.7 |
| HMD | cnn_wd1e-3_do0.5 | cnn | 0.001 | 0.001 | 0.5 | 80.9 | no | 81.5 |
| CMD | lin_wd1e-4 | linear | 0.001 | 0.0001 | 0 | 51.5 | no | 53.7 |
| CMD | lin_wd1e-3 | linear | 0.001 | 0.001 | 0 | 52.1 | no | 54.4 |
| CMD | lin_wd1e-2 | linear | 0.001 | 0.01 | 0 | 54.3 | no | 55.5 |
| CMD | lin_wd1e-1 | linear | 0.001 | 0.1 | 0 | 57.9 | yes | 59.1 |
| CMD | lin_wd1e0 | linear | 0.001 | 1 | 0 | 57.1 | no | 59.5 |
| CMD | cnn_wd1e-4_do0.3 | cnn | 0.001 | 0.0001 | 0.3 | 66.4 | yes | 66.7 |
| CMD | cnn_wd1e-3_do0.5 | cnn | 0.001 | 0.001 | 0.5 | 66.3 | no | 66.9 |

Selection rule (`s02_select.py`): per dataset and model family, the highest mean validation clip macro-F1 over the five protocol-D folds (best epoch restored). Test accuracy was not used. The selected setting was then run unchanged on E and F. Settings were added in order: the first four (`lin_wd1e-4` to `lin_wd1e-2`, both CNN settings), then `lin_wd1e-1` because `lin_wd1e-2` was at the edge of the grid, then `lin_wd1e0` because `lin_wd1e-1` was at the edge. `lin_wd1e-1` stayed selected. The D test column is shown for completeness only. Per-fold validation scores are in `selection.csv`; per-fold best epochs and timings are in `run_info.csv`.

## 7. Table 5: late fusion settings (chosen on validation clips)

Fusion score s_c = w · p_CNN(c) + (1 − w) · q(c), with q = softmax(−β · (d_c / min d − 1)), where d_c is the minimum MB distance to a reference clip of rāga c. On the test clips the TDMS reference is the four other folds. On the validation clips it is the three training folds. (w, β) maximises pooled validation macro-F1 over the five folds, on the grid w ∈ {0, 0.1, …, 1}, β ∈ {1, 3, 10, 30, 100} (`s03_fusion.py`). Checked: the argmin of the per-rāga test distances equals the stored 1-NN prediction for every clip.

| Dataset | Protocol | w | β | Val. macro-F1 | Val. acc. |
|---|---|---|---|---|---|
| HMD | D | 0.4 | 3 | 82.3 | 82.7 |
| HMD | E | 0.6 | 3 | 81.0 | 81.9 |
| HMD | F | 0.8 | 30 | 78.8 | 80.0 |
| CMD | D | 0.9 | 30 | 67.8 | 68.1 |
| CMD | E | 0.2 | 3 | 67.6 | 67.7 |
| CMD | F | 0.7 | 10 | 66.7 | 67.2 |

Full grid: `fusion_grid.csv`.

## 8. GPU time and load

- 110 fold runs (`run_info.csv`), training time 3.58 h in total (`train_seconds`; one process per fold). Selection on D: linear 0.58 h (5 settings × 2 datasets × 5 folds), CNN 1.55 h (2 settings × 2 × 5). Final E and F runs: linear 0.24 h, CNN 1.21 h. Wall-clock time of the fold processes: 3.75 h (`driver_events.jsonl`).
- GPU memory capped at 45% of the device per process, 4 CPU threads, cuDNN autotuning off, 10 ms pause after every training step. GPU temperature was read every epoch and logged every 30 s (`gpu_log.csv`). The maximum logged temperature was 73 °C. There were no temperature pauses (`paused_seconds` 0 in every fold) and no failed or re-run folds. No other GPU job ran during these runs.

## 9. Notes

- At clip level, every learned classifier is above TDMS 1-NN in every dataset × protocol (Table 2). The TDMS-CNN is 16.4 (D), 16.8 (E) and 18.5 (F) points above TDMS MB on HMD, and 17.3, 17.7 and 17.3 points above on CMD. Every McNemar p-value against TDMS MB underflows (< 1e-300).
- The linear softmax is 9.5 to 11.9 points above TDMS MB. The TDMS-CNN is a further 5.5 (HMD D) to 8.1 (CMD E) points above the linear softmax.
- HMD D − F drop: TDMS MKL 4.2, TDMS MB 4.1, linear 3.1, TDMS-CNN 2.0, fusion 2.2 points (all p ≤ 1.5e-10). On CMD every D − F drop is between 0.3 and 0.6 points (TDMS MKL p 0.019; the others p ≥ 0.051).
- Fusion with TDMS MB adds 0.2 to 0.8 points to the TDMS-CNN (p from 3.8e-09 to 0.019, Section 4).
- Recording vote accuracy of the TDMS-CNN (majority over 30 s clips) is HMD D 98.0, F 96.0 and CMD D 93.1, F 90.4. TDMS 1-NN clip votes (MKL) give HMD D 96.3, F 91.7 and CMD D 78.5, F 77.5.
- Fold sd is larger under HMD F for every method (4.4 to 5.0 points) than under HMD D (0.5 to 2.3).
- Seed 42 only. cuDNN is not set to deterministic, so a re-run is not bit-identical.
