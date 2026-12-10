# Recording-clustered bootstrap intervals for the TDMS-CNN comparisons

All intervals are computed from stored per-clip and per-recording predictions; no model was trained. Sources: `experiments/tdms-cnn-pilot/results/`, `experiments/tdms-cnn-robustness/results/`, `experiments/tdms-cnn-checks/results/`, `experiments/tdms-cnn-trf/results/`, `experiments/pitch-cnn-reevaluation/results/` (and the files they point to). Code: `code/` (`bootstrap.py`, `run_bootstrap.py`, `make_report.py`). Choices are listed in `DEVIATIONS.md`.

## Method

- **Unit of resampling:** the recording (CompMusic) or the song (TRF). All clips of a unit stay together. All test folds of a protocol are pooled; every recording is tested once per protocol.
- **Draws:** 10,000, stratified by rāga (each rāga keeps its number of test units). Units are sorted by (rāga, unit id); for each stratum in sorted order `rng.integers(0, n_s, size=(10000, n_s))` with `rng = numpy.random.default_rng(0)`, restarted for every comparison, so all comparisons on the same units use the same draws.
- **Statistic:** difference in pooled clip accuracy (all clips of the drawn units, clip-weighted, clips without a TDMS counted as incorrect), in percentage points. Three-seed models use the clip correctness averaged over seeds 42, 142, 242 (equal to the mean of the per-seed accuracies). Single-seed models (pitch CNN, variant (e)) are compared with the seed-42 TDMS-CNN. Per-seed intervals are in the `*_per_seed.csv` files.
- **Interval and p:** 95% percentile interval; two-sided bootstrap p = min(1, 2 min(share of draws ≤ 0, share ≥ 0)); "< 1e-4" means no draw reached zero.
- **Paired comparisons** (two methods on the same clips, or one method under two protocols) use the same draw for both accuracies. Recording-level comparisons use recording accuracy with the same draws, plus the exact McNemar test per seed (one recording = one item).

## Reproduction of the reported values

Every point estimate with a reported counterpart was compared with the unrounded reported value before its section was written: 1108 of 1174 rows, largest absolute difference 4.3e-14 points (tolerance 1e-6). No mismatch was found. The remaining 66 rows are the recording-averaged clip accuracies, which are not reported elsewhere. The per-seed exact McNemar counts and p-values at recording level (CompMusic) and clip level (TRF) were also asserted equal to the stored ones.

## Table 1. Clip accuracy differences (points), seed mean, 95% CI and bootstrap p

| Dataset | Protocol | Comparison | Seeds | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Per-seed CIs (42 / 142 / 242) |
|---|---|---|---|---|---|---|---|
| HMD | D | TDMS-CNN - TDMS 1-NN MB | 42 142 242 | +16.40 [+15.10, +17.69] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | D | TDMS-CNN - TDMS 1-NN MKL | 42 142 242 | +22.07 [+20.72, +23.41] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | D | Linear softmax - TDMS 1-NN MB | 42 142 242 | +11.02 [+9.59, +12.47] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | D | Linear softmax - TDMS 1-NN MKL | 42 142 242 | +16.69 [+15.24, +18.10] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | D | TDMS-CNN - Linear softmax | 42 142 242 | +5.38 [+4.57, +6.21] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | D | TDMS-CNN - pitch CNN | 42 | +30.14 [+28.30, +31.96] | < 1e-4 | yes |  |
| HMD | E | TDMS-CNN - TDMS 1-NN MB | 42 142 242 | +16.37 [+15.14, +17.58] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | E | TDMS-CNN - TDMS 1-NN MKL | 42 142 242 | +21.79 [+20.50, +23.06] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | E | Linear softmax - TDMS 1-NN MB | 42 142 242 | +11.02 [+9.67, +12.32] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | E | Linear softmax - TDMS 1-NN MKL | 42 142 242 | +16.44 [+15.08, +17.76] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | E | TDMS-CNN - Linear softmax | 42 142 242 | +5.35 [+4.51, +6.17] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | E | TDMS-CNN - pitch CNN | 42 | +32.43 [+30.49, +34.37] | < 1e-4 | yes |  |
| HMD | F | TDMS-CNN - TDMS 1-NN MB | 42 142 242 | +17.87 [+16.64, +19.11] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | F | TDMS-CNN - TDMS 1-NN MKL | 42 142 242 | +23.69 [+22.41, +24.97] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | F | Linear softmax - TDMS 1-NN MB | 42 142 242 | +12.24 [+10.84, +13.65] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | F | Linear softmax - TDMS 1-NN MKL | 42 142 242 | +18.06 [+16.63, +19.46] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | F | TDMS-CNN - Linear softmax | 42 142 242 | +5.64 [+4.84, +6.46] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | F | TDMS-CNN - pitch CNN | 42 | +31.05 [+29.18, +32.93] | < 1e-4 | yes |  |
| CMD | D | TDMS-CNN - TDMS 1-NN MB | 42 142 242 | +17.33 [+16.31, +18.40] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | D | TDMS-CNN - TDMS 1-NN MKL | 42 142 242 | +21.94 [+20.81, +23.08] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | D | Linear softmax - TDMS 1-NN MB | 42 142 242 | +9.67 [+8.53, +10.81] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | D | Linear softmax - TDMS 1-NN MKL | 42 142 242 | +14.28 [+13.04, +15.54] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | D | TDMS-CNN - Linear softmax | 42 142 242 | +7.66 [+6.85, +8.46] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | D | TDMS-CNN - pitch CNN | 42 | +25.75 [+24.17, +27.38] | < 1e-4 | yes |  |
| CMD | E | TDMS-CNN - TDMS 1-NN MB | 42 142 242 | +17.47 [+16.35, +18.60] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | E | TDMS-CNN - TDMS 1-NN MKL | 42 142 242 | +22.26 [+21.07, +23.50] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | E | Linear softmax - TDMS 1-NN MB | 42 142 242 | +9.43 [+8.31, +10.58] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | E | Linear softmax - TDMS 1-NN MKL | 42 142 242 | +14.23 [+13.00, +15.48] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | E | TDMS-CNN - Linear softmax | 42 142 242 | +8.03 [+7.28, +8.78] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | E | TDMS-CNN - pitch CNN | 42 | +25.29 [+23.66, +26.90] | < 1e-4 | yes |  |
| CMD | F | TDMS-CNN - TDMS 1-NN MB | 42 142 242 | +17.23 [+16.08, +18.37] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | F | TDMS-CNN - TDMS 1-NN MKL | 42 142 242 | +21.94 [+20.75, +23.16] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | F | Linear softmax - TDMS 1-NN MB | 42 142 242 | +9.73 [+8.55, +10.91] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | F | Linear softmax - TDMS 1-NN MKL | 42 142 242 | +14.45 [+13.20, +15.72] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | F | TDMS-CNN - Linear softmax | 42 142 242 | +7.50 [+6.63, +8.39] | < 1e-4 | yes | excl. / excl. / excl. |
| CMD | F | TDMS-CNN - pitch CNN | 42 | +25.12 [+23.42, +26.85] | < 1e-4 | yes |  |

n = 300 recordings / 13779 clips (HMD), 480 / 14631 (CMD). Pitch CNN: seed 42 against the seed-42 TDMS-CNN, the same clips (matched on recording and clip index).

## Table 2. Levels with 95% CI, and differences in macro-F1 and recording-averaged clip accuracy

Recording-averaged clip accuracy = mean over recordings of each recording's clip accuracy (each recording weighted equally). Macro-F1 over the rāgas present in the test clips; for the TDMS-CNN the mean over seeds of the per-seed macro-F1, computed on every draw.

| Dataset | Protocol | TDMS-CNN | TDMS MB | TDMS MKL | Linear softmax | Pitch CNN (seed 42) |
|---|---|---|---|---|---|---|
| HMD | D | 81.64 [79.97, 83.30] | 65.24 [63.35, 67.13] | 59.58 [57.63, 61.48] | 76.26 [74.26, 78.24] | 51.54 [49.11, 53.95] |
| HMD | E | 80.48 [78.72, 82.24] | 64.11 [62.21, 66.03] | 58.70 [56.77, 60.64] | 75.14 [73.20, 77.01] | 48.44 [46.03, 50.83] |
| HMD | F | 79.05 [77.35, 80.72] | 61.17 [59.35, 62.96] | 55.35 [53.57, 57.12] | 73.41 [71.56, 75.26] | 48.65 [46.19, 51.04] |
| CMD | D | 66.72 [64.98, 68.48] | 49.39 [47.67, 51.12] | 44.78 [43.18, 46.42] | 59.06 [57.18, 60.97] | 40.93 [39.20, 42.66] |
| CMD | E | 66.85 [65.24, 68.51] | 49.38 [47.69, 51.11] | 44.58 [42.98, 46.22] | 58.81 [57.08, 60.60] | 41.77 [40.08, 43.46] |
| CMD | F | 66.12 [64.41, 67.85] | 48.89 [47.09, 50.70] | 44.17 [42.47, 45.92] | 58.62 [56.85, 60.44] | 41.03 [39.21, 42.85] |

Clip accuracy (%), 95% CI.

| Dataset | Protocol | Macro-F1 TDMS-CNN | Macro-F1 TDMS MB | Macro-F1 TDMS MKL | Diff. CNN − MB | Diff. CNN − MKL |
|---|---|---|---|---|---|---|
| HMD | D | 81.02 [79.24, 82.46] | 64.20 [62.30, 65.76] | 58.69 [56.75, 60.27] | +16.82 [+15.53, +18.11] | +22.33 [+20.99, +23.68] |
| HMD | E | 79.42 [77.42, 80.98] | 62.69 [60.72, 64.26] | 57.47 [55.52, 59.02] | +16.74 [+15.46, +18.00] | +21.95 [+20.64, +23.24] |
| HMD | F | 77.79 [75.89, 79.23] | 59.19 [57.28, 60.60] | 53.58 [51.77, 54.94] | +18.60 [+17.36, +19.91] | +24.21 [+22.93, +25.53] |
| CMD | D | 66.50 [64.53, 68.02] | 48.27 [46.57, 49.59] | 42.94 [41.42, 44.15] | +18.24 [+16.95, +19.52] | +23.57 [+22.20, +24.86] |
| CMD | E | 66.81 [64.94, 68.19] | 48.20 [46.56, 49.47] | 42.75 [41.26, 43.90] | +18.60 [+17.36, +19.83] | +24.06 [+22.71, +25.35] |
| CMD | F | 65.71 [63.73, 67.23] | 47.31 [45.61, 48.63] | 42.12 [40.49, 43.38] | +18.39 [+17.00, +19.74] | +23.59 [+22.12, +24.97] |

| Dataset | Protocol | Rec.-avg. TDMS-CNN | Rec.-avg. TDMS MB | Rec.-avg. TDMS MKL | Diff. CNN − MB | Diff. CNN − MKL |
|---|---|---|---|---|---|---|
| HMD | D | 81.89 [80.26, 83.45] | 66.26 [64.44, 68.02] | 61.11 [59.27, 62.91] | +15.63 [+14.06, +17.12] | +20.78 [+19.18, +22.35] |
| HMD | E | 79.96 [78.17, 81.67] | 63.89 [62.04, 65.71] | 58.80 [56.92, 60.65] | +16.07 [+14.66, +17.42] | +21.17 [+19.73, +22.60] |
| HMD | F | 78.40 [76.60, 80.13] | 60.07 [58.31, 61.79] | 54.59 [52.96, 56.22] | +18.34 [+16.78, +19.87] | +23.81 [+22.34, +25.27] |
| CMD | D | 67.55 [65.87, 69.14] | 49.58 [48.03, 51.10] | 44.68 [43.25, 46.16] | +17.97 [+16.58, +19.36] | +22.87 [+21.43, +24.28] |
| CMD | E | 67.88 [66.28, 69.43] | 49.28 [47.73, 50.80] | 43.98 [42.58, 45.38] | +18.60 [+17.20, +20.02] | +23.90 [+22.56, +25.25] |
| CMD | F | 66.84 [65.16, 68.52] | 48.50 [46.92, 50.05] | 43.45 [41.98, 44.93] | +18.34 [+16.94, +19.79] | +23.38 [+21.97, +24.82] |

All 24 macro-F1 and recording-averaged differences have p < 1e-4

## Table 3. Ablations, protocol D (clip accuracy difference to the full TDMS-CNN, points)

| Dataset | Comparison | Seeds | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Per-seed CIs | Per-seed clip McNemar p |
|---|---|---|---|---|---|---|---|
| HMD | (a) zero padding - full TDMS-CNN | 42 142 242 | -0.51 [-0.95, -0.09] | 0.0178 | yes | incl. / incl. / incl. | 0.029 / 0.047 / 0.106 |
| HMD | (b) no coordinate channels - full TDMS-CNN | 42 142 242 | -0.86 [-1.40, -0.36] | < 1e-4 | yes | excl. / excl. / incl. | 0.002 / 1.2e-05 / 0.074 |
| HMD | (c) global-average-pooling head - full TDMS-CNN | 42 142 242 | -2.06 [-2.71, -1.42] | < 1e-4 | yes | excl. / excl. / excl. | 1.8e-12 / 9.6e-16 / 1.4e-09 |
| HMD | (d) plain CNN: (b) + (c) - full TDMS-CNN | 42 142 242 | -14.36 [-15.61, -13.17] | < 1e-4 | yes | excl. / excl. / excl. | 8.4e-272 / 8.2e-309 / 4.7e-276 |
| HMD | (e) no square-root input - full TDMS-CNN | 42 | -0.42 [-1.11, +0.22] | 0.2112 | **no** | incl. | 0.113 |
| HMD | (f) zero padding, no coordinate channels: (a) + (b) - full TDMS-CNN | 42 142 242 | -1.00 [-1.48, -0.53] | < 1e-4 | yes | incl. / excl. / excl. | 0.004 / 1.3e-04 / 4.1e-05 |
| HMD | (f48) as (f) on a 48 x 48 grid - full TDMS-CNN | 42 142 242 | -2.51 [-3.09, -1.93] | < 1e-4 | yes | excl. / excl. / excl. | 3.2e-19 / 8.8e-16 / 1.2e-16 |
| HMD | coordinate channels with GAP head: (c) - (d) | 42 142 242 | +12.31 [+11.15, +13.50] | < 1e-4 | yes | excl. / excl. / excl. | 1.3e-209 / 1.0e-232 / 2.0e-221 |
| HMD | grid 120 vs 48: (f) - (f48) | 42 142 242 | +1.51 [+0.93, +2.09] | < 1e-4 | yes | excl. / excl. / excl. | 4.9e-10 / 8.9e-06 / 1.8e-05 |
| CMD | (a) zero padding - full TDMS-CNN | 42 142 242 | -0.21 [-0.64, +0.24] | 0.3494 | **no** | incl. / incl. / incl. | 0.644 / 0.982 / 0.099 |
| CMD | (b) no coordinate channels - full TDMS-CNN | 42 142 242 | -0.36 [-0.88, +0.16] | 0.1694 | **no** | incl. / incl. / incl. | 0.309 / 0.058 / 0.593 |
| CMD | (c) global-average-pooling head - full TDMS-CNN | 42 142 242 | -4.73 [-5.48, -3.98] | < 1e-4 | yes | excl. / excl. / excl. | 7.8e-44 / 1.6e-43 / 1.7e-45 |
| CMD | (d) plain CNN: (b) + (c) - full TDMS-CNN | 42 142 242 | -16.33 [-17.53, -15.19] | < 1e-4 | yes | excl. / excl. / excl. | < 1e-300 / < 1e-300 / < 1e-300 |
| CMD | (e) no square-root input - full TDMS-CNN | 42 | +0.12 [-0.59, +0.84] | 0.7544 | **no** | incl. | 0.693 |
| CMD | (f) zero padding, no coordinate channels: (a) + (b) - full TDMS-CNN | 42 142 242 | -0.68 [-1.20, -0.15] | 0.0112 | yes | incl. / incl. / excl. | 0.026 / 0.282 / 0.002 |
| CMD | (f48) as (f) on a 48 x 48 grid - full TDMS-CNN | 42 142 242 | -3.33 [-3.89, -2.76] | < 1e-4 | yes | excl. / excl. / excl. | 9.2e-22 / 1.6e-17 / 1.4e-29 |
| CMD | coordinate channels with GAP head: (c) - (d) | 42 142 242 | +11.60 [+10.54, +12.72] | < 1e-4 | yes | excl. / excl. / excl. | 2.1e-188 / 1.1e-186 / 1.6e-194 |
| CMD | grid 120 vs 48: (f) - (f48) | 42 142 242 | +2.65 [+2.06, +3.27] | < 1e-4 | yes | excl. / excl. / excl. | 3.5e-14 / 5.1e-14 / 4.0e-16 |

## Table 4. One-dimensional models (clip accuracy difference, points, seed mean)

| Dataset | Protocol | Comparison | Diff. [95% CI] | p (bootstrap) | CI excludes 0 |
|---|---|---|---|---|---|
| HMD | D | TDMS marginal, h1 linear softmax - full TDMS-CNN | -8.68 [-9.75, -7.61] | < 1e-4 | yes |
| HMD | D | TDMS marginal, h1 linear softmax - TDMS 1-NN MB | +7.72 [+6.08, +9.42] | < 1e-4 | yes |
| HMD | D | TDMS marginal, h2 MLP - full TDMS-CNN | -6.91 [-7.86, -5.98] | < 1e-4 | yes |
| HMD | D | TDMS marginal, h2 MLP - TDMS 1-NN MB | +9.49 [+7.93, +11.05] | < 1e-4 | yes |
| HMD | D | TDMS marginal, h3 1-D CNN - full TDMS-CNN | -4.54 [-5.38, -3.74] | < 1e-4 | yes |
| HMD | D | TDMS marginal, h3 1-D CNN - TDMS 1-NN MB | +11.86 [+10.32, +13.39] | < 1e-4 | yes |
| HMD | D | TDMS marginal, h3 1-D CNN - 2-D linear softmax | +0.84 [-0.41, +2.02] | 0.1708 | **no** |
| HMD | D | full TDMS-CNN - TDMS marginal, 1-NN, Bhattacharyya (MB) | +18.54 [+17.44, +19.68] | < 1e-4 | yes |
| HMD | D | TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -2.14 [-3.11, -1.17] | < 1e-4 | yes |
| HMD | D | pitch histogram, h1 linear softmax - full TDMS-CNN | -9.92 [-10.99, -8.86] | < 1e-4 | yes |
| HMD | D | pitch histogram, h1 linear softmax - TDMS 1-NN MB | +6.48 [+4.89, +8.09] | < 1e-4 | yes |
| HMD | D | pitch histogram, h2 MLP - full TDMS-CNN | -6.03 [-6.95, -5.15] | < 1e-4 | yes |
| HMD | D | pitch histogram, h2 MLP - TDMS 1-NN MB | +10.37 [+8.82, +11.92] | < 1e-4 | yes |
| HMD | D | pitch histogram, h3 1-D CNN - full TDMS-CNN | -5.33 [-6.25, -4.47] | < 1e-4 | yes |
| HMD | D | pitch histogram, h3 1-D CNN - TDMS 1-NN MB | +11.07 [+9.52, +12.58] | < 1e-4 | yes |
| HMD | D | full TDMS-CNN - pitch histogram, 1-NN, Bhattacharyya (MB) | +22.49 [+21.09, +23.88] | < 1e-4 | yes |
| HMD | D | pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -6.09 [-7.31, -4.92] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h1 linear softmax - full TDMS-CNN | -8.32 [-9.34, -7.30] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h1 linear softmax - TDMS 1-NN MB | +8.05 [+6.57, +9.52] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h2 MLP - full TDMS-CNN | -5.96 [-6.83, -5.10] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h2 MLP - TDMS 1-NN MB | +10.41 [+8.99, +11.81] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h3 1-D CNN - full TDMS-CNN | -4.64 [-5.52, -3.79] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h3 1-D CNN - TDMS 1-NN MB | +11.73 [+10.37, +13.08] | < 1e-4 | yes |
| HMD | E | TDMS marginal, h3 1-D CNN - 2-D linear softmax | +0.70 [-0.45, +1.82] | 0.2358 | **no** |
| HMD | E | full TDMS-CNN - TDMS marginal, 1-NN, Bhattacharyya (MB) | +18.04 [+16.89, +19.23] | < 1e-4 | yes |
| HMD | E | TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -1.67 [-2.60, -0.74] | < 1e-4 | yes |
| HMD | E | pitch histogram, h1 linear softmax - full TDMS-CNN | -9.88 [-11.04, -8.75] | < 1e-4 | yes |
| HMD | E | pitch histogram, h1 linear softmax - TDMS 1-NN MB | +6.50 [+4.94, +8.01] | < 1e-4 | yes |
| HMD | E | pitch histogram, h2 MLP - full TDMS-CNN | -6.21 [-7.21, -5.25] | < 1e-4 | yes |
| HMD | E | pitch histogram, h2 MLP - TDMS 1-NN MB | +10.16 [+8.74, +11.54] | < 1e-4 | yes |
| HMD | E | pitch histogram, h3 1-D CNN - full TDMS-CNN | -5.36 [-6.24, -4.49] | < 1e-4 | yes |
| HMD | E | pitch histogram, h3 1-D CNN - TDMS 1-NN MB | +11.01 [+9.66, +12.33] | < 1e-4 | yes |
| HMD | E | full TDMS-CNN - pitch histogram, 1-NN, Bhattacharyya (MB) | +22.67 [+21.23, +24.12] | < 1e-4 | yes |
| HMD | E | pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -6.30 [-7.46, -5.14] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h1 linear softmax - full TDMS-CNN | -7.69 [-8.67, -6.71] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h1 linear softmax - TDMS 1-NN MB | +10.18 [+8.65, +11.74] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h2 MLP - full TDMS-CNN | -5.27 [-6.16, -4.39] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h2 MLP - TDMS 1-NN MB | +12.60 [+11.13, +14.08] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h3 1-D CNN - full TDMS-CNN | -3.71 [-4.55, -2.90] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h3 1-D CNN - TDMS 1-NN MB | +14.16 [+12.73, +15.57] | < 1e-4 | yes |
| HMD | F | TDMS marginal, h3 1-D CNN - 2-D linear softmax | +1.93 [+0.81, +2.99] | 4.0e-04 | yes |
| HMD | F | full TDMS-CNN - TDMS marginal, 1-NN, Bhattacharyya (MB) | +18.45 [+17.27, +19.66] | < 1e-4 | yes |
| HMD | F | TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -0.57 [-1.53, +0.39] | 0.2438 | **no** |
| HMD | F | pitch histogram, h1 linear softmax - full TDMS-CNN | -9.53 [-10.69, -8.37] | < 1e-4 | yes |
| HMD | F | pitch histogram, h1 linear softmax - TDMS 1-NN MB | +8.34 [+6.69, +10.02] | < 1e-4 | yes |
| HMD | F | pitch histogram, h2 MLP - full TDMS-CNN | -5.80 [-6.71, -4.93] | < 1e-4 | yes |
| HMD | F | pitch histogram, h2 MLP - TDMS 1-NN MB | +12.07 [+10.67, +13.50] | < 1e-4 | yes |
| HMD | F | pitch histogram, h3 1-D CNN - full TDMS-CNN | -4.85 [-5.76, -3.94] | < 1e-4 | yes |
| HMD | F | pitch histogram, h3 1-D CNN - TDMS 1-NN MB | +13.03 [+11.59, +14.46] | < 1e-4 | yes |
| HMD | F | full TDMS-CNN - pitch histogram, 1-NN, Bhattacharyya (MB) | +23.53 [+22.18, +24.92] | < 1e-4 | yes |
| HMD | F | pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -5.65 [-6.80, -4.51] | < 1e-4 | yes |
| CMD | D | TDMS marginal, h1 linear softmax - full TDMS-CNN | -15.78 [-16.93, -14.67] | < 1e-4 | yes |
| CMD | D | TDMS marginal, h1 linear softmax - TDMS 1-NN MB | +1.55 [+0.36, +2.78] | 0.0120 | yes |
| CMD | D | TDMS marginal, h2 MLP - full TDMS-CNN | -11.84 [-12.78, -10.91] | < 1e-4 | yes |
| CMD | D | TDMS marginal, h2 MLP - TDMS 1-NN MB | +5.50 [+4.38, +6.63] | < 1e-4 | yes |
| CMD | D | TDMS marginal, h3 1-D CNN - full TDMS-CNN | -11.06 [-11.94, -10.18] | < 1e-4 | yes |
| CMD | D | TDMS marginal, h3 1-D CNN - TDMS 1-NN MB | +6.27 [+5.17, +7.39] | < 1e-4 | yes |
| CMD | D | TDMS marginal, h3 1-D CNN - 2-D linear softmax | -3.40 [-4.44, -2.35] | < 1e-4 | yes |
| CMD | D | full TDMS-CNN - TDMS marginal, 1-NN, Bhattacharyya (MB) | +23.67 [+22.56, +24.83] | < 1e-4 | yes |
| CMD | D | TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -6.34 [-7.24, -5.48] | < 1e-4 | yes |
| CMD | D | pitch histogram, h1 linear softmax - full TDMS-CNN | -17.22 [-18.45, -16.01] | < 1e-4 | yes |
| CMD | D | pitch histogram, h1 linear softmax - TDMS 1-NN MB | +0.11 [-1.13, +1.36] | 0.8706 | **no** |
| CMD | D | pitch histogram, h2 MLP - full TDMS-CNN | -12.15 [-13.14, -11.22] | < 1e-4 | yes |
| CMD | D | pitch histogram, h2 MLP - TDMS 1-NN MB | +5.18 [+3.96, +6.35] | < 1e-4 | yes |
| CMD | D | pitch histogram, h3 1-D CNN - full TDMS-CNN | -11.96 [-12.87, -11.09] | < 1e-4 | yes |
| CMD | D | pitch histogram, h3 1-D CNN - TDMS 1-NN MB | +5.37 [+4.27, +6.48] | < 1e-4 | yes |
| CMD | D | full TDMS-CNN - pitch histogram, 1-NN, Bhattacharyya (MB) | +26.20 [+25.00, +27.46] | < 1e-4 | yes |
| CMD | D | pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -8.86 [-9.78, -7.95] | < 1e-4 | yes |
| CMD | E | TDMS marginal, h1 linear softmax - full TDMS-CNN | -16.39 [-17.50, -15.31] | < 1e-4 | yes |
| CMD | E | TDMS marginal, h1 linear softmax - TDMS 1-NN MB | +1.07 [-0.21, +2.37] | 0.0992 | **no** |
| CMD | E | TDMS marginal, h2 MLP - full TDMS-CNN | -11.84 [-12.77, -10.90] | < 1e-4 | yes |
| CMD | E | TDMS marginal, h2 MLP - TDMS 1-NN MB | +5.63 [+4.51, +6.77] | < 1e-4 | yes |
| CMD | E | TDMS marginal, h3 1-D CNN - full TDMS-CNN | -11.41 [-12.48, -10.37] | < 1e-4 | yes |
| CMD | E | TDMS marginal, h3 1-D CNN - TDMS 1-NN MB | +6.06 [+4.79, +7.32] | < 1e-4 | yes |
| CMD | E | TDMS marginal, h3 1-D CNN - 2-D linear softmax | -3.37 [-4.53, -2.28] | < 1e-4 | yes |
| CMD | E | full TDMS-CNN - TDMS marginal, 1-NN, Bhattacharyya (MB) | +23.50 [+22.31, +24.69] | < 1e-4 | yes |
| CMD | E | TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -6.04 [-6.95, -5.15] | < 1e-4 | yes |
| CMD | E | pitch histogram, h1 linear softmax - full TDMS-CNN | -17.58 [-18.77, -16.39] | < 1e-4 | yes |
| CMD | E | pitch histogram, h1 linear softmax - TDMS 1-NN MB | -0.12 [-1.47, +1.23] | 0.8684 | **no** |
| CMD | E | pitch histogram, h2 MLP - full TDMS-CNN | -11.99 [-13.07, -10.94] | < 1e-4 | yes |
| CMD | E | pitch histogram, h2 MLP - TDMS 1-NN MB | +5.47 [+4.28, +6.67] | < 1e-4 | yes |
| CMD | E | pitch histogram, h3 1-D CNN - full TDMS-CNN | -11.96 [-13.10, -10.86] | < 1e-4 | yes |
| CMD | E | pitch histogram, h3 1-D CNN - TDMS 1-NN MB | +5.50 [+4.22, +6.81] | < 1e-4 | yes |
| CMD | E | full TDMS-CNN - pitch histogram, 1-NN, Bhattacharyya (MB) | +25.71 [+24.44, +27.03] | < 1e-4 | yes |
| CMD | E | pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -8.25 [-9.19, -7.31] | < 1e-4 | yes |
| CMD | F | TDMS marginal, h1 linear softmax - full TDMS-CNN | -15.73 [-16.91, -14.55] | < 1e-4 | yes |
| CMD | F | TDMS marginal, h1 linear softmax - TDMS 1-NN MB | +1.50 [+0.11, +2.86] | 0.0352 | yes |
| CMD | F | TDMS marginal, h2 MLP - full TDMS-CNN | -11.49 [-12.44, -10.56] | < 1e-4 | yes |
| CMD | F | TDMS marginal, h2 MLP - TDMS 1-NN MB | +5.73 [+4.58, +6.90] | < 1e-4 | yes |
| CMD | F | TDMS marginal, h3 1-D CNN - full TDMS-CNN | -11.38 [-12.35, -10.42] | < 1e-4 | yes |
| CMD | F | TDMS marginal, h3 1-D CNN - TDMS 1-NN MB | +5.85 [+4.58, +7.13] | < 1e-4 | yes |
| CMD | F | TDMS marginal, h3 1-D CNN - 2-D linear softmax | -3.88 [-4.96, -2.79] | < 1e-4 | yes |
| CMD | F | full TDMS-CNN - TDMS marginal, 1-NN, Bhattacharyya (MB) | +23.36 [+22.12, +24.60] | < 1e-4 | yes |
| CMD | F | TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -6.13 [-7.02, -5.25] | < 1e-4 | yes |
| CMD | F | pitch histogram, h1 linear softmax - full TDMS-CNN | -16.39 [-17.65, -15.14] | < 1e-4 | yes |
| CMD | F | pitch histogram, h1 linear softmax - TDMS 1-NN MB | +0.83 [-0.55, +2.22] | 0.2516 | **no** |
| CMD | F | pitch histogram, h2 MLP - full TDMS-CNN | -11.78 [-12.77, -10.81] | < 1e-4 | yes |
| CMD | F | pitch histogram, h2 MLP - TDMS 1-NN MB | +5.45 [+4.23, +6.65] | < 1e-4 | yes |
| CMD | F | pitch histogram, h3 1-D CNN - full TDMS-CNN | -11.25 [-12.23, -10.28] | < 1e-4 | yes |
| CMD | F | pitch histogram, h3 1-D CNN - TDMS 1-NN MB | +5.98 [+4.77, +7.21] | < 1e-4 | yes |
| CMD | F | full TDMS-CNN - pitch histogram, 1-NN, Bhattacharyya (MB) | +25.61 [+24.30, +26.92] | < 1e-4 | yes |
| CMD | F | pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB | -8.38 [-9.32, -7.45] | < 1e-4 | yes |

Comparisons with TDMS 1-NN MKL and the per-seed intervals are in `onedim.csv` and `onedim_per_seed.csv`.

## Table 5. Drops between protocols (points), paired by recording

| Dataset | Comparison | Seeds | Drop [95% CI] | p (bootstrap) | CI excludes 0 | Per-seed CIs |
|---|---|---|---|---|---|---|
| HMD | TDMS-CNN: drop D - E | 42 142 242 | +1.16 [+0.37, +1.97] | 0.0032 | yes | incl. / excl. / excl. |
| HMD | TDMS-CNN: drop D - F | 42 142 242 | +2.60 [+1.66, +3.55] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | Linear softmax: drop D - E | 42 142 242 | +1.13 [-0.01, +2.26] | 0.0506 | **no** | excl. / excl. / incl. |
| HMD | Linear softmax: drop D - F | 42 142 242 | +2.85 [+1.72, +4.01] | < 1e-4 | yes | excl. / excl. / excl. |
| HMD | TDMS MB: drop D - E |  | +1.13 [+0.40, +1.86] | 0.0028 | yes |  |
| HMD | TDMS MB: drop D - F |  | +4.07 [+2.89, +5.35] | < 1e-4 | yes |  |
| HMD | TDMS MKL: drop D - E |  | +0.88 [+0.09, +1.65] | 0.0276 | yes |  |
| HMD | TDMS MKL: drop D - F |  | +4.22 [+2.98, +5.57] | < 1e-4 | yes |  |
| HMD | drop D - E: TDMS-CNN - TDMS MB | 42 142 242 | +0.03 [-0.94, +0.99] | 0.9486 | **no** |  |
| HMD | drop D - E: TDMS-CNN - TDMS MKL | 42 142 242 | +0.28 [-0.68, +1.24] | 0.5622 | **no** |  |
| HMD | drop D - E: Linear softmax - TDMS MB | 42 142 242 | -0.00 [-1.30, +1.30] | 0.9930 | **no** |  |
| HMD | drop D - F: TDMS-CNN - TDMS MB | 42 142 242 | -1.47 [-2.81, -0.18] | 0.0266 | yes |  |
| HMD | drop D - F: TDMS-CNN - TDMS MKL | 42 142 242 | -1.63 [-2.95, -0.31] | 0.0136 | yes |  |
| HMD | drop D - F: Linear softmax - TDMS MB | 42 142 242 | -1.22 [-2.66, +0.25] | 0.1018 | **no** |  |
| CMD | TDMS-CNN: drop D - E | 42 142 242 | -0.13 [-0.90, +0.64] | 0.7482 | **no** | incl. / incl. / incl. |
| CMD | TDMS-CNN: drop D - F | 42 142 242 | +0.60 [-0.31, +1.50] | 0.1982 | **no** | incl. / incl. / excl. |
| CMD | Linear softmax: drop D - E | 42 142 242 | +0.25 [-0.80, +1.26] | 0.6304 | **no** | incl. / incl. / incl. |
| CMD | Linear softmax: drop D - F | 42 142 242 | +0.44 [-0.59, +1.47] | 0.4050 | **no** | incl. / incl. / incl. |
| CMD | TDMS MB: drop D - E |  | +0.01 [-0.63, +0.63] | 0.9992 | **no** |  |
| CMD | TDMS MB: drop D - F |  | +0.50 [-0.23, +1.23] | 0.1834 | **no** |  |
| CMD | TDMS MKL: drop D - E |  | +0.20 [-0.45, +0.84] | 0.5536 | **no** |  |
| CMD | TDMS MKL: drop D - F |  | +0.61 [-0.10, +1.33] | 0.0944 | **no** |  |
| CMD | drop D - E: TDMS-CNN - TDMS MB | 42 142 242 | -0.13 [-1.00, +0.76] | 0.7708 | **no** |  |
| CMD | drop D - E: TDMS-CNN - TDMS MKL | 42 142 242 | -0.33 [-1.20, +0.54] | 0.4620 | **no** |  |
| CMD | drop D - E: Linear softmax - TDMS MB | 42 142 242 | +0.24 [-0.78, +1.25] | 0.6374 | **no** |  |
| CMD | drop D - F: TDMS-CNN - TDMS MB | 42 142 242 | +0.10 [-0.80, +1.01] | 0.7988 | **no** |  |
| CMD | drop D - F: TDMS-CNN - TDMS MKL | 42 142 242 | -0.01 [-0.91, +0.90] | 0.9978 | **no** |  |
| CMD | drop D - F: Linear softmax - TDMS MB | 42 142 242 | -0.06 [-1.10, +0.98] | 0.9068 | **no** |  |

A drop is accuracy under D minus accuracy under E (or F) on the same clips. "drop D − F: TDMS-CNN − TDMS MB" is the difference between the two methods' drops, computed on the same draws.

## Table 6. Whole recordings (recording accuracy difference, points)

| Dataset | Protocol | Comparison | Seeds | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Exact McNemar p (per seed) |
|---|---|---|---|---|---|---|---|
| HMD | D | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL | 42 142 242 | +0.00 [-1.56, +1.56] | 1.0000 | **no** | 1.000 / 1.000 / 1.000 |
| HMD | D | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL | 42 142 242 | +0.22 [-1.33, +1.78] | 0.8462 | **no** | 1.000 / 1.000 / 1.000 |
| HMD | D | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB | 42 142 242 | +0.00 [-1.56, +1.56] | 1.0000 | **no** | 1.000 / 1.000 / 1.000 |
| HMD | D | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB | 42 142 242 | +0.22 [-1.33, +1.78] | 0.8462 | **no** | 1.000 / 1.000 / 1.000 |
| HMD | D | TDMS-CNN, clip majority vote - pitch CNN | 42 | +15.00 [+11.33, +18.67] | < 1e-4 | yes | 5.7e-14 |
| HMD | E | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL | 42 142 242 | +1.11 [-1.00, +3.33] | 0.3320 | **no** | 0.267 / 0.302 / 1.000 |
| HMD | E | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL | 42 142 242 | +1.33 [-0.78, +3.56] | 0.2374 | **no** | 0.267 / 0.180 / 1.000 |
| HMD | E | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB | 42 142 242 | +1.11 [-1.00, +3.33] | 0.3320 | **no** | 0.267 / 0.302 / 1.000 |
| HMD | E | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB | 42 142 242 | +1.33 [-0.78, +3.56] | 0.2374 | **no** | 0.267 / 0.180 / 1.000 |
| HMD | E | TDMS-CNN, clip majority vote - pitch CNN | 42 | +17.00 [+13.33, +20.67] | < 1e-4 | yes | 1.2e-14 |
| HMD | F | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL | 42 142 242 | +0.56 [-1.33, +2.56] | 0.6202 | **no** | 1.000 / 0.607 / 0.774 |
| HMD | F | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL | 42 142 242 | +1.11 [-0.78, +3.11] | 0.2948 | **no** | 0.774 / 0.607 / 0.227 |
| HMD | F | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB | 42 142 242 | +0.56 [-1.33, +2.56] | 0.6202 | **no** | 1.000 / 0.607 / 0.774 |
| HMD | F | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB | 42 142 242 | +1.11 [-0.78, +3.11] | 0.2948 | **no** | 0.774 / 0.607 / 0.227 |
| HMD | F | TDMS-CNN, clip majority vote - pitch CNN | 42 | +21.00 [+16.67, +25.33] | < 1e-4 | yes | 1.9e-16 |
| CMD | D | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL | 42 142 242 | +5.28 [+2.64, +7.92] | < 1e-4 | yes | 1.0e-04 / 2.7e-04 / 0.016 |
| CMD | D | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL | 42 142 242 | +5.42 [+2.78, +8.06] | < 1e-4 | yes | 2.0e-04 / 2.3e-04 / 0.006 |
| CMD | D | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB | 42 142 242 | +5.49 [+2.85, +8.12] | < 1e-4 | yes | 6.5e-05 / 1.8e-04 / 0.012 |
| CMD | D | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB | 42 142 242 | +5.62 [+2.92, +8.33] | < 1e-4 | yes | 1.3e-04 / 1.5e-04 / 0.005 |
| CMD | D | TDMS-CNN, clip majority vote - pitch CNN | 42 | +22.50 [+18.96, +26.04] | < 1e-4 | yes | 1.1e-27 |
| CMD | E | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL | 42 142 242 | +6.60 [+3.89, +9.38] | < 1e-4 | yes | 2.0e-04 / 1.9e-05 / 5.6e-06 |
| CMD | E | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL | 42 142 242 | +6.88 [+4.24, +9.58] | < 1e-4 | yes | 1.2e-05 / 1.2e-06 / 5.7e-05 |
| CMD | E | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB | 42 142 242 | +6.60 [+3.89, +9.38] | < 1e-4 | yes | 2.0e-04 / 1.9e-05 / 5.6e-06 |
| CMD | E | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB | 42 142 242 | +6.88 [+4.24, +9.58] | < 1e-4 | yes | 1.2e-05 / 1.2e-06 / 5.7e-05 |
| CMD | E | TDMS-CNN, clip majority vote - pitch CNN | 42 | +17.92 [+14.38, +21.46] | < 1e-4 | yes | 8.7e-19 |
| CMD | F | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL | 42 142 242 | +5.83 [+2.92, +8.75] | < 1e-4 | yes | 0.006 / 9.1e-04 / 1.0e-04 |
| CMD | F | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL | 42 142 242 | +6.11 [+3.12, +9.10] | < 1e-4 | yes | 0.006 / 1.5e-04 / 6.7e-05 |
| CMD | F | TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB | 42 142 242 | +5.83 [+2.92, +8.75] | < 1e-4 | yes | 0.006 / 9.1e-04 / 1.0e-04 |
| CMD | F | TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB | 42 142 242 | +6.11 [+3.12, +9.10] | < 1e-4 | yes | 0.006 / 1.5e-04 / 6.7e-05 |
| CMD | F | TDMS-CNN, clip majority vote - pitch CNN | 42 | +19.58 [+16.04, +23.12] | < 1e-4 | yes | 1.8e-22 |

Seed-mean rows: recording correctness averaged over the three seeds. McNemar p is per seed (42 / 142 / 242), one recording = one item.

## Table 7. Tonic-shift check (protocol D, clip accuracy difference to shift 0, points)

| Dataset | Comparison | Diff. [95% CI] | p (bootstrap) | Clip McNemar p |
|---|---|---|---|---|
| HMD | retrained TDMS-CNN (seed 42) - original seed-42 run | -0.14 [-0.80, +0.55] | 0.7018 | 0.581 |
| HMD | TDMS-CNN: shift 1 bins - shift 0 | -1.14 [-1.71, -0.58] | 2.0e-04 | 3.5e-08 |
| HMD | TDMS-CNN: shift -1 bins - shift 0 | -1.10 [-1.59, -0.61] | < 1e-4 | 2.3e-08 |
| HMD | TDMS-CNN: shift 3 bins - shift 0 | -13.96 [-15.47, -12.45] | < 1e-4 | 2.3e-306 |
| HMD | TDMS-CNN: shift -3 bins - shift 0 | -14.17 [-15.76, -12.58] | < 1e-4 | 5.7e-316 |
| HMD | TDMS-CNN: shift 5 bins - shift 0 | -47.68 [-50.08, -45.28] | < 1e-4 | < 1e-300 |
| HMD | TDMS-CNN: shift -5 bins - shift 0 | -48.52 [-51.14, -45.84] | < 1e-4 | < 1e-300 |
| HMD | TDMS 1-NN MB: shift 1 bins - shift 0 | -1.96 [-2.60, -1.33] | < 1e-4 | 3.3e-11 |
| HMD | TDMS 1-NN MB: shift -1 bins - shift 0 | -1.26 [-1.92, -0.60] | 2.0e-04 | 2.7e-05 |
| HMD | TDMS 1-NN MB: shift 3 bins - shift 0 | -16.51 [-17.96, -15.03] | < 1e-4 | 1.1e-284 |
| HMD | TDMS 1-NN MB: shift -3 bins - shift 0 | -14.68 [-16.14, -13.21] | < 1e-4 | 2.0e-229 |
| HMD | TDMS 1-NN MB: shift 5 bins - shift 0 | -39.57 [-41.37, -37.78] | < 1e-4 | < 1e-300 |
| HMD | TDMS 1-NN MB: shift -5 bins - shift 0 | -38.68 [-40.68, -36.63] | < 1e-4 | < 1e-300 |
| HMD | TDMS 1-NN MKL: shift 1 bins - shift 0 | -1.79 [-2.39, -1.19] | < 1e-4 | 1.8e-10 |
| HMD | TDMS 1-NN MKL: shift -1 bins - shift 0 | -0.95 [-1.54, -0.37] | 0.0012 | 7.2e-04 |
| HMD | TDMS 1-NN MKL: shift 3 bins - shift 0 | -13.72 [-14.98, -12.44] | < 1e-4 | 1.2e-218 |
| HMD | TDMS 1-NN MKL: shift -3 bins - shift 0 | -12.05 [-13.29, -10.84] | < 1e-4 | 2.1e-168 |
| HMD | TDMS 1-NN MKL: shift 5 bins - shift 0 | -34.20 [-35.93, -32.49] | < 1e-4 | < 1e-300 |
| HMD | TDMS 1-NN MKL: shift -5 bins - shift 0 | -32.61 [-34.34, -30.87] | < 1e-4 | < 1e-300 |
| CMD | retrained TDMS-CNN (seed 42) - original seed-42 run | +0.18 [-0.58, +0.95] | 0.6592 | 0.533 |
| CMD | TDMS-CNN: shift 1 bins - shift 0 | -1.26 [-1.90, -0.61] | 2.0e-04 | 1.3e-07 |
| CMD | TDMS-CNN: shift -1 bins - shift 0 | -1.42 [-2.01, -0.85] | < 1e-4 | 5.0e-10 |
| CMD | TDMS-CNN: shift 3 bins - shift 0 | -14.84 [-16.52, -13.16] | < 1e-4 | 9.1e-300 |
| CMD | TDMS-CNN: shift -3 bins - shift 0 | -14.74 [-16.40, -13.14] | < 1e-4 | 1.7e-300 |
| CMD | TDMS-CNN: shift 5 bins - shift 0 | -40.17 [-42.45, -37.91] | < 1e-4 | < 1e-300 |
| CMD | TDMS-CNN: shift -5 bins - shift 0 | -38.32 [-40.58, -36.14] | < 1e-4 | < 1e-300 |
| CMD | TDMS 1-NN MB: shift 1 bins - shift 0 | -2.39 [-3.11, -1.68] | < 1e-4 | 1.8e-13 |
| CMD | TDMS 1-NN MB: shift -1 bins - shift 0 | -1.38 [-2.17, -0.59] | 0.0012 | 2.4e-05 |
| CMD | TDMS 1-NN MB: shift 3 bins - shift 0 | -15.26 [-16.65, -13.88] | < 1e-4 | 6.4e-250 |
| CMD | TDMS 1-NN MB: shift -3 bins - shift 0 | -12.65 [-14.20, -11.11] | < 1e-4 | 2.6e-170 |
| CMD | TDMS 1-NN MB: shift 5 bins - shift 0 | -32.08 [-33.83, -30.32] | < 1e-4 | < 1e-300 |
| CMD | TDMS 1-NN MB: shift -5 bins - shift 0 | -29.60 [-31.50, -27.67] | < 1e-4 | < 1e-300 |
| CMD | TDMS 1-NN MKL: shift 1 bins - shift 0 | -1.26 [-1.94, -0.60] | 4.0e-04 | 2.2e-05 |
| CMD | TDMS 1-NN MKL: shift -1 bins - shift 0 | -1.00 [-1.67, -0.33] | 0.0022 | 7.2e-04 |
| CMD | TDMS 1-NN MKL: shift 3 bins - shift 0 | -11.37 [-12.59, -10.16] | < 1e-4 | 1.2e-155 |
| CMD | TDMS 1-NN MKL: shift -3 bins - shift 0 | -9.71 [-11.00, -8.42] | < 1e-4 | 5.7e-113 |
| CMD | TDMS 1-NN MKL: shift 5 bins - shift 0 | -26.43 [-28.01, -24.83] | < 1e-4 | < 1e-300 |
| CMD | TDMS 1-NN MKL: shift -5 bins - shift 0 | -23.25 [-24.89, -21.60] | < 1e-4 | < 1e-300 |

The TDMS-CNN rows use the retrained seed-42 models of the tonic check; the first row compares them with the original seed-42 run.

## Table 8. TRF, song-disjoint S4 folds (unit = song, stratified by rāga)

| Measure | Comparison | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Per-seed CIs | Per-seed exact McNemar p |
|---|---|---|---|---|---|---|
| thaat, clip accuracy | TDMS-CNN − TDMS 1-NN MB | +6.14 [+3.24, +9.08] | < 1e-4 | yes | excl. / excl. / excl. | 0.002 / 1.6e-05 / 5.9e-07 |
| thaat, clip accuracy | TDMS-CNN − TDMS 1-NN MKL | +12.25 [+9.26, +15.09] | < 1e-4 | yes | excl. / excl. / excl. | 8.6e-13 / 9.3e-17 / 3.1e-19 |
| thaat, clip accuracy | TDMS-CNN − Majumder S4 | +29.66 [+25.87, +33.44] | < 1e-4 | yes | excl. / excl. / excl. | 7.2e-66 / 1.7e-73 / 2.8e-79 |
| thaat, clip accuracy | TDMS-CNN − Linear softmax | +9.45 [+7.25, +11.67] | < 1e-4 | yes | excl. / excl. / excl. | 4.7e-07 / 9.2e-16 / 5.4e-15 |
| thaat, clip accuracy | Linear softmax − TDMS 1-NN MB | -3.32 [-6.35, -0.29] | 0.0336 | yes | incl. / excl. / incl. | 0.206 / 0.003 / 0.031 |
| thaat, clip accuracy | Linear softmax − TDMS 1-NN MKL | +2.80 [-0.29, +5.82] | 0.0766 | **no** | excl. / incl. / incl. | 0.009 / 0.326 / 0.085 |
| thaat, song accuracy | TDMS-CNN − TDMS 1-NN MB | +4.18 [-1.10, +9.68] | 0.1314 | **no** | incl. / incl. / incl. | 0.246 / 0.184 / 0.324 |
| thaat, song accuracy | TDMS-CNN − TDMS 1-NN MKL | +12.76 [+7.48, +18.04] | < 1e-4 | yes | excl. / excl. / excl. | 4.0e-04 / 1.5e-04 / 5.7e-04 |
| thaat, song accuracy | TDMS-CNN − Majumder S4 | +40.15 [+34.98, +45.21] | < 1e-4 | yes | excl. / excl. / excl. | 1.3e-24 / 4.4e-26 / 3.1e-26 |
| thaat, song accuracy | TDMS-CNN − Linear softmax | +11.77 [+8.14, +15.40] | < 1e-4 | yes | excl. / excl. / excl. | 4.5e-04 / 2.2e-06 / 0.002 |
| thaat, song accuracy | Linear softmax − TDMS 1-NN MB | -7.59 [-13.09, -2.09] | 0.0074 | yes | incl. / excl. / excl. | 0.105 / 0.005 / 0.055 |
| thaat, song accuracy | Linear softmax − TDMS 1-NN MKL | +0.99 [-4.51, +6.49] | 0.7368 | **no** | incl. / incl. / incl. | 0.516 / 0.777 / 0.716 |
| raga within thaat, clips pooled over thaats | TDMS-CNN − TDMS 1-NN MB | -7.17 [-9.98, -4.37] | < 1e-4 | yes | excl. / excl. / excl. | 4.7e-08 / 3.4e-07 / 1.3e-07 |
| raga within thaat, clips pooled over thaats | TDMS-CNN − TDMS 1-NN MKL | -3.27 [-5.92, -0.63] | 0.0138 | yes | excl. / incl. / excl. | 0.009 / 0.034 / 0.020 |
| raga within thaat, clips pooled over thaats | TDMS-CNN − Majumder S4 | +11.85 [+8.09, +15.67] | < 1e-4 | yes | excl. / excl. / excl. | 1.1e-13 / 2.6e-15 / 1.6e-14 |
| raga within thaat, clips pooled over thaats | TDMS-CNN − Linear softmax | +0.49 [-1.80, +2.82] | 0.6778 | **no** | incl. / incl. / incl. | 0.794 / 0.100 / 0.916 |
| raga within thaat, clips pooled over thaats | Linear softmax − TDMS 1-NN MB | -7.66 [-10.74, -4.63] | < 1e-4 | yes | excl. / excl. / excl. | 4.7e-07 / 1.6e-10 / 1.3e-06 |
| raga within thaat, clips pooled over thaats | Linear softmax − TDMS 1-NN MKL | -3.76 [-6.60, -0.98] | 0.0082 | yes | excl. / excl. / excl. | 0.019 / 3.0e-04 / 0.031 |
| raga within thaat, mean over thaats | TDMS-CNN − TDMS 1-NN MB | -7.76 [-10.80, -4.75] | < 1e-4 | yes | excl. / excl. / excl. |  |
| raga within thaat, mean over thaats | TDMS-CNN − TDMS 1-NN MKL | -4.18 [-7.02, -1.27] | 0.0038 | yes | excl. / excl. / excl. |  |
| raga within thaat, mean over thaats | TDMS-CNN − Majumder S4 | +12.40 [+8.07, +16.70] | < 1e-4 | yes | excl. / excl. / excl. |  |
| raga within thaat, mean over thaats | TDMS-CNN − Linear softmax | +0.95 [-1.82, +3.74] | 0.4920 | **no** | incl. / incl. / incl. |  |
| raga within thaat, mean over thaats | Linear softmax − TDMS 1-NN MB | -8.71 [-12.16, -5.39] | < 1e-4 | yes | excl. / excl. / excl. |  |
| raga within thaat, mean over thaats | Linear softmax − TDMS 1-NN MKL | -5.13 [-8.35, -2.01] | 6.0e-04 | yes | excl. / excl. / excl. |  |

| Measure | Method | Accuracy [95% CI] |
|---|---|---|
| thaat, clip accuracy | TDMS-CNN | 43.64 [40.67, 46.61] |
| thaat, clip accuracy | Linear softmax | 34.18 [31.45, 36.93] |
| thaat, clip accuracy | TDMS 1-NN MB | 37.50 [34.42, 40.51] |
| thaat, clip accuracy | TDMS 1-NN MKL | 31.38 [28.72, 34.03] |
| thaat, clip accuracy | Majumder S4 | 13.98 [11.50, 16.52] |
| thaat, song accuracy | TDMS-CNN | 53.69 [49.61, 57.65] |
| thaat, song accuracy | Linear softmax | 41.91 [37.95, 45.98] |
| thaat, song accuracy | TDMS 1-NN MB | 49.50 [44.55, 54.46] |
| thaat, song accuracy | TDMS 1-NN MKL | 40.92 [36.30, 45.87] |
| thaat, song accuracy | Majumder S4 | 13.53 [10.23, 17.16] |
| raga within thaat, clips pooled over thaats | TDMS-CNN | 30.73 [28.08, 33.38] |
| raga within thaat, clips pooled over thaats | Linear softmax | 30.24 [27.47, 33.02] |
| raga within thaat, clips pooled over thaats | TDMS 1-NN MB | 37.90 [34.81, 40.89] |
| raga within thaat, clips pooled over thaats | TDMS 1-NN MKL | 34.01 [31.33, 36.75] |
| raga within thaat, clips pooled over thaats | Majumder S4 | 18.88 [16.02, 21.85] |
| raga within thaat, mean over thaats | TDMS-CNN | 31.72 [28.64, 34.79] |
| raga within thaat, mean over thaats | Linear softmax | 30.76 [27.75, 33.81] |
| raga within thaat, mean over thaats | TDMS 1-NN MB | 39.47 [36.06, 43.00] |
| raga within thaat, mean over thaats | TDMS 1-NN MKL | 35.89 [32.76, 39.02] |
| raga within thaat, mean over thaats | Majumder S4 | 19.31 [16.14, 22.69] |

n = 303 songs (61 rāgas), 1488 clips. Song accuracy is the majority vote over a song's clips (song-level McNemar per seed, one song = one item). "Mean over thaats" is the clip accuracy per (fold, thaat), averaged over thaats within a fold and then over folds; McNemar is not defined for it.

## Which intervals exclude zero

Of the 348 seed-mean (or single-seed) comparisons, 296 have a 95% interval that excludes zero and 52 include zero.

Intervals that **include zero** (seed mean unless a seed is named):

- HMD D: (e) no square-root input - full TDMS-CNN (seed 42): -0.42 [-1.11, +0.22], p = 0.2112
- CMD D: (a) zero padding - full TDMS-CNN (seed mean): -0.21 [-0.64, +0.24], p = 0.3494
- CMD D: (b) no coordinate channels - full TDMS-CNN (seed mean): -0.36 [-0.88, +0.16], p = 0.1694
- CMD D: (e) no square-root input - full TDMS-CNN (seed 42): +0.12 [-0.59, +0.84], p = 0.7544
- HMD D - E: Linear softmax: drop D - E (seed mean): +1.13 [-0.01, +2.26], p = 0.0506
- HMD D - E: drop D - E: TDMS-CNN - TDMS MB (seed mean): +0.03 [-0.94, +0.99], p = 0.9486
- HMD D - E: drop D - E: TDMS-CNN - TDMS MKL (seed mean): +0.28 [-0.68, +1.24], p = 0.5622
- HMD D - E: drop D - E: Linear softmax - TDMS MB (seed mean): -0.00 [-1.30, +1.30], p = 0.9930
- HMD D - F: drop D - F: Linear softmax - TDMS MB (seed mean): -1.22 [-2.66, +0.25], p = 0.1018
- CMD D - E: TDMS-CNN: drop D - E (seed mean): -0.13 [-0.90, +0.64], p = 0.7482
- CMD D - F: TDMS-CNN: drop D - F (seed mean): +0.60 [-0.31, +1.50], p = 0.1982
- CMD D - E: Linear softmax: drop D - E (seed mean): +0.25 [-0.80, +1.26], p = 0.6304
- CMD D - F: Linear softmax: drop D - F (seed mean): +0.44 [-0.59, +1.47], p = 0.4050
- CMD D - E: TDMS MB: drop D - E (deterministic): +0.01 [-0.63, +0.63], p = 0.9992
- CMD D - F: TDMS MB: drop D - F (deterministic): +0.50 [-0.23, +1.23], p = 0.1834
- CMD D - E: TDMS MKL: drop D - E (deterministic): +0.20 [-0.45, +0.84], p = 0.5536
- CMD D - F: TDMS MKL: drop D - F (deterministic): +0.61 [-0.10, +1.33], p = 0.0944
- CMD D - E: drop D - E: TDMS-CNN - TDMS MB (seed mean): -0.13 [-1.00, +0.76], p = 0.7708
- CMD D - E: drop D - E: TDMS-CNN - TDMS MKL (seed mean): -0.33 [-1.20, +0.54], p = 0.4620
- CMD D - E: drop D - E: Linear softmax - TDMS MB (seed mean): +0.24 [-0.78, +1.25], p = 0.6374
- CMD D - F: drop D - F: TDMS-CNN - TDMS MB (seed mean): +0.10 [-0.80, +1.01], p = 0.7988
- CMD D - F: drop D - F: TDMS-CNN - TDMS MKL (seed mean): -0.01 [-0.91, +0.90], p = 0.9978
- CMD D - F: drop D - F: Linear softmax - TDMS MB (seed mean): -0.06 [-1.10, +0.98], p = 0.9068
- HMD D: TDMS marginal, h3 1-D CNN - 2-D linear softmax (seed mean): +0.84 [-0.41, +2.02], p = 0.1708
- HMD D: pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MKL (deterministic): -0.42 [-1.72, +0.83], p = 0.5262
- HMD E: TDMS marginal, h3 1-D CNN - 2-D linear softmax (seed mean): +0.70 [-0.45, +1.82], p = 0.2358
- HMD E: pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MKL (deterministic): -0.89 [-2.14, +0.35], p = 0.1648
- HMD F: TDMS marginal, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MB (deterministic): -0.57 [-1.53, +0.39], p = 0.2438
- HMD F: pitch histogram, 1-NN, Bhattacharyya (MB) - TDMS 1-NN MKL (deterministic): +0.17 [-1.10, +1.40], p = 0.7970
- CMD D: pitch histogram, h1 linear softmax - TDMS 1-NN MB (seed mean): +0.11 [-1.13, +1.36], p = 0.8706
- CMD E: TDMS marginal, h1 linear softmax - TDMS 1-NN MB (seed mean): +1.07 [-0.21, +2.37], p = 0.0992
- CMD E: pitch histogram, h1 linear softmax - TDMS 1-NN MB (seed mean): -0.12 [-1.47, +1.23], p = 0.8684
- CMD F: pitch histogram, h1 linear softmax - TDMS 1-NN MB (seed mean): +0.83 [-0.55, +2.22], p = 0.2516
- HMD D: TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL (seed mean): +0.00 [-1.56, +1.56], p = 1.0000
- HMD D: TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL (seed mean): +0.22 [-1.33, +1.78], p = 0.8462
- HMD D: TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB (seed mean): +0.00 [-1.56, +1.56], p = 1.0000
- HMD D: TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB (seed mean): +0.22 [-1.33, +1.78], p = 0.8462
- HMD E: TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL (seed mean): +1.11 [-1.00, +3.33], p = 0.3320
- HMD E: TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL (seed mean): +1.33 [-0.78, +3.56], p = 0.2374
- HMD E: TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB (seed mean): +1.11 [-1.00, +3.33], p = 0.3320
- HMD E: TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB (seed mean): +1.33 [-0.78, +3.56], p = 0.2374
- HMD F: TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MKL (seed mean): +0.56 [-1.33, +2.56], p = 0.6202
- HMD F: TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MKL (seed mean): +1.11 [-0.78, +3.11], p = 0.2948
- HMD F: TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB (seed mean): +0.56 [-1.33, +2.56], p = 0.6202
- HMD F: TDMS-CNN, mean clip probability - TDMS 1-NN whole recording, MB (seed mean): +1.11 [-0.78, +3.11], p = 0.2948
- HMD D: retrained TDMS-CNN (seed 42) - original seed-42 run (seed 42): -0.14 [-0.80, +0.55], p = 0.7018
- CMD D: retrained TDMS-CNN (seed 42) - original seed-42 run (seed 42): +0.18 [-0.58, +0.95], p = 0.6592
- TRF S4 song-disjoint: Linear softmax - TDMS 1-NN MKL: thaat, clip accuracy (seed mean): +2.80 [-0.29, +5.82], p = 0.0766
- TRF S4 song-disjoint: TDMS-CNN - TDMS 1-NN MB: thaat, song accuracy (seed mean): +4.18 [-1.10, +9.68], p = 0.1314
- TRF S4 song-disjoint: Linear softmax - TDMS 1-NN MKL: thaat, song accuracy (seed mean): +0.99 [-4.51, +6.49], p = 0.7368
- TRF S4 song-disjoint: TDMS-CNN - Linear softmax: raga within thaat, clips pooled over thaats (seed mean): +0.49 [-1.80, +2.82], p = 0.6778
- TRF S4 song-disjoint: TDMS-CNN - Linear softmax: raga within thaat, mean over thaats (seed mean): +0.95 [-1.82, +3.74], p = 0.4920

Every other comparison in the tables excludes zero, among them: the TDMS-CNN against TDMS 1-NN (MB and MKL) and against the linear model and the pitch CNN, in every dataset and protocol (clip accuracy, macro-F1 and recording-averaged clip accuracy); ablations (b), (c), (d), (f), (f48) on HMD and (c), (d), (f), (f48) on CMD, and (a) on HMD; the HMD drops D − F of every method and the HMD drops D − E of the TDMS-CNN and TDMS MB/MKL; the CMD whole-recording gains of the TDMS-CNN over whole-recording TDMS; and on TRF the thaat clip-accuracy gains of the TDMS-CNN over TDMS MB and MKL.

**Per seed:** 91 of 650 per-seed comparisons with an exact McNemar test have a bootstrap interval that includes zero. In 14 of them the McNemar test on clips (which treats clips as independent) gives p < 0.05:

- HMD D: (a) zero padding - full TDMS-CNN, seed 42: -0.57 [-1.26, +0.14], bootstrap p = 0.1134, McNemar p = 0.029
- HMD D: (a) zero padding - full TDMS-CNN, seed 142: -0.52 [-1.27, +0.19], bootstrap p = 0.1682, McNemar p = 0.047
- HMD D: (f) zero padding, no coordinate channels: (a) + (b) - full TDMS-CNN, seed 42: -0.81 [-1.66, +0.01], bootstrap p = 0.0542, McNemar p = 0.004
- CMD D: (f) zero padding, no coordinate channels: (a) + (b) - full TDMS-CNN, seed 42: -0.70 [-1.52, +0.14], bootstrap p = 0.1024, McNemar p = 0.026
- HMD D - E: TDMS-CNN: drop D - E, seed 42: +0.81 [-0.08, +1.72], bootstrap p = 0.0760, McNemar p = 0.006
- HMD D - E: Linear softmax: drop D - E, seed 242: +0.62 [-0.63, +1.86], bootstrap p = 0.3356, McNemar p = 0.050
- CMD D - F: Linear softmax: drop D - F, seed 242: +0.71 [-0.46, +1.88], bootstrap p = 0.2368, McNemar p = 0.041
- CMD E: TDMS marginal, h1 linear softmax - TDMS 1-NN MB, seed 42: +1.06 [-0.22, +2.37], bootstrap p = 0.1078, McNemar p = 0.018
- CMD E: TDMS marginal, h1 linear softmax - TDMS 1-NN MB, seed 142: +0.96 [-0.34, +2.25], bootstrap p = 0.1410, McNemar p = 0.033
- CMD E: TDMS marginal, h1 linear softmax - TDMS 1-NN MB, seed 242: +1.20 [-0.11, +2.52], bootstrap p = 0.0742, McNemar p = 0.007
- CMD F: pitch histogram, h1 linear softmax - TDMS 1-NN MB, seed 42: +0.89 [-0.54, +2.29], bootstrap p = 0.2342, McNemar p = 0.048
- CMD F: pitch histogram, h1 linear softmax - TDMS 1-NN MB, seed 142: +0.90 [-0.50, +2.30], bootstrap p = 0.2160, McNemar p = 0.044
- TRF S4 song-disjoint: Linear softmax - TDMS 1-NN MB: thaat, clip accuracy, seed 242: -3.36 [-6.74, +0.00], bootstrap p = 0.0548, McNemar p = 0.031
- TRF S4 song-disjoint: TDMS-CNN - TDMS 1-NN MKL: raga within thaat, clips pooled over thaats, seed 142: -2.89 [-5.82, +0.13], bootstrap p = 0.0636, McNemar p = 0.034

## Files

| File | Content |
|---|---|
| `clip_comparisons.csv` | TDMS-CNN and linear vs TDMS MB/MKL, TDMS-CNN vs linear, TDMS-CNN vs pitch CNN |
| `extra_metrics.csv` | levels with CIs (clip accuracy, macro-F1, recording-averaged clip accuracy) and macro-F1 / recording-averaged differences |
| `ablations.csv` | ablations (a)–(f48) vs the full model; (c) − (d); (f) − (f48) |
| `onedim.csv` | 1-D learned models and 1-D 1-NN vs the TDMS-CNN, TDMS 1-NN MB/MKL; h3 marginal vs 2-D linear |
| `drops.csv` | D − E and D − F per method, and differences between methods' drops |
| `recording_level.csv` | whole-recording TDMS-CNN (vote, mean probability) vs whole-recording TDMS; TDMS-CNN vs pitch CNN |
| `tonic_checks.csv` | retrained vs original seed-42 CNN; shifts ±1, ±3, ±5 vs 0 |
| `trf.csv` | TRF thaat clip and song accuracy, rāga within thaat (pooled and mean over thaats) |
| `*_per_seed.csv` | the same comparisons per seed, with exact McNemar b, c and p where defined |
| `code/` | `bootstrap.py` (reusable functions), `run_bootstrap.py` (all sections, resumable), `make_report.py` (this file) |

Columns: section, dataset, protocol, comparison, method_a, method_b, seeds, level, estimate, ci_lo, ci_hi, p_boot (0 = no draw reached zero), n_recordings (units: recordings or songs), n_clips, acc_a, acc_b, reported (unrounded reported value), reported_source, abs_diff_vs_reported, and where defined mcnemar_b (a only correct), mcnemar_c (b only correct), p_mcnemar. All values in % or percentage points.
