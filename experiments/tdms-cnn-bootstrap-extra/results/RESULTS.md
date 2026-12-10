# Additional cluster-bootstrap intervals for the TDMS-CNN comparisons

All intervals are computed from stored per-clip predictions; no model was trained. Code: `code/run_extra.py` (computation), `code/make_report.py` (this file). The bootstrap itself is the unchanged function `bootstrap_accuracy` of `experiments/tdms-cnn-bootstrap/results/code/bootstrap.py`. Choices are listed in `DEVIATIONS.md`.

## Inputs

- Clip 1-NN (MB) and the validation-selected clip k-NN (MB): `experiments/tdms-cnn-nn-baselines/results/predictions_best_variants.csv.gz` (rows `clip 1-NN (existing)` and `clip k-NN`, selection `best (validation)`).
- TDMS-CNN (full model), linear softmax, 1-D linear softmax on the TDMS marginal, TDMS 1-NN: the per-clip table of `experiments/tdms-cnn-bootstrap/results/code/run_bootstrap.py` (`clip_table`), built from `experiments/tdms-cnn-pilot/results/`, `experiments/tdms-cnn-robustness/results/` and `experiments/tdms-cnn-checks/results/`.
- Lead artist of each recording: `experiments/tdms2016-reevaluation/results/folds_hmd.csv` and `experiments/tdms2016-carnatic-reevaluation/results/folds_cmd.csv` (`artist_id`; HMD 56 artists, CMD 64).

## Method

- **Draws:** 10,000, `numpy.random.default_rng(0)` restarted for every comparison, 95% percentile interval, two-sided bootstrap p as in `experiments/tdms-cnn-bootstrap/results/`. Statistic: difference in pooled clip accuracy (points); three-seed models use the clip correctness averaged over seeds 42, 142 and 242.
- **(a) Recording-clustered:** unit = recording, resampled within each rāga (stratified), exactly as in `experiments/tdms-cnn-bootstrap/results/`.
- **(b) Artist-clustered:** unit = lead artist; all recordings and clips of a drawn artist enter together. **Unstratified** (one stratum): most artists sing several rāgas (HMD median 3 rāgas per artist, up to 16), so artists cannot be grouped by rāga.
- **Drops** (D − F, D − E) pair the same clips under the two protocols on the same draw. The difference between two methods' drops uses the same draws for both.

## Reproduction checks

Asserted in `run_extra.py` (tolerance 1e-9 for intervals, 1e-6 for drops): the stored clip 1-NN (MB) equals the TDMS 1-NN MB of the per-clip table for every clip; recording-clustered TDMS-CNN − linear softmax and TDMS-CNN − TDMS 1-NN MB reproduce `experiments/tdms-cnn-bootstrap/results/clip_comparisons.csv` (estimate and interval); TDMS-CNN − clip k-NN MB reproduces `experiments/tdms-cnn-nn-baselines/results/bootstrap_cnn_minus_baseline.csv`; the artist-clustered drop estimates equal `experiments/tdms-cnn-robustness/results/drops_mean_sd.csv`.

## Table 1. Recording-clustered, rāga-stratified intervals (clip accuracy, points)

| Dataset | Protocol | Comparison | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Units |
|---|---|---|---|---|---|---|
| HMD | D | clip k-NN MB - clip 1-NN MB | +5.81 [+4.85, +6.78] | < 1e-4 | yes | 300 |
| HMD | D | Linear softmax - clip k-NN MB | +5.21 [+3.86, +6.52] | < 1e-4 | yes | 300 |
| HMD | D | TDMS-CNN - Linear softmax | +5.38 [+4.57, +6.21] | < 1e-4 | yes | 300 |
| HMD | D | TDMS-CNN - clip k-NN MB | +10.59 [+9.39, +11.82] | < 1e-4 | yes | 300 |
| HMD | D | TDMS-CNN - clip 1-NN MB | +16.40 [+15.10, +17.69] | < 1e-4 | yes | 300 |
| HMD | D | Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal) | +3.30 [+2.13, +4.51] | < 1e-4 | yes | 300 |
| HMD | E | clip k-NN MB - clip 1-NN MB | +6.13 [+5.18, +7.10] | < 1e-4 | yes | 300 |
| HMD | E | Linear softmax - clip k-NN MB | +4.89 [+3.62, +6.16] | < 1e-4 | yes | 300 |
| HMD | E | TDMS-CNN - Linear softmax | +5.35 [+4.51, +6.17] | < 1e-4 | yes | 300 |
| HMD | E | TDMS-CNN - clip k-NN MB | +10.24 [+9.03, +11.46] | < 1e-4 | yes | 300 |
| HMD | E | TDMS-CNN - clip 1-NN MB | +16.37 [+15.14, +17.58] | < 1e-4 | yes | 300 |
| HMD | E | Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal) | +2.98 [+1.93, +4.04] | < 1e-4 | yes | 300 |
| HMD | F | clip k-NN MB - clip 1-NN MB | +6.02 [+5.22, +6.89] | < 1e-4 | yes | 300 |
| HMD | F | Linear softmax - clip k-NN MB | +6.21 [+4.85, +7.61] | < 1e-4 | yes | 300 |
| HMD | F | TDMS-CNN - Linear softmax | +5.64 [+4.84, +6.46] | < 1e-4 | yes | 300 |
| HMD | F | TDMS-CNN - clip k-NN MB | +11.85 [+10.63, +13.07] | < 1e-4 | yes | 300 |
| HMD | F | TDMS-CNN - clip 1-NN MB | +17.87 [+16.64, +19.11] | < 1e-4 | yes | 300 |
| HMD | F | Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal) | +2.06 [+1.00, +3.09] | 0.0002 | yes | 300 |
| CMD | D | clip k-NN MB - clip 1-NN MB | +5.76 [+5.00, +6.53] | < 1e-4 | yes | 480 |
| CMD | D | Linear softmax - clip k-NN MB | +3.91 [+2.71, +5.11] | < 1e-4 | yes | 480 |
| CMD | D | TDMS-CNN - Linear softmax | +7.66 [+6.85, +8.46] | < 1e-4 | yes | 480 |
| CMD | D | TDMS-CNN - clip k-NN MB | +11.57 [+10.48, +12.64] | < 1e-4 | yes | 480 |
| CMD | D | TDMS-CNN - clip 1-NN MB | +17.33 [+16.31, +18.40] | < 1e-4 | yes | 480 |
| CMD | D | Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal) | +8.12 [+7.07, +9.19] | < 1e-4 | yes | 480 |
| CMD | E | clip k-NN MB - clip 1-NN MB | +5.91 [+5.14, +6.69] | < 1e-4 | yes | 480 |
| CMD | E | Linear softmax - clip k-NN MB | +3.52 [+2.31, +4.75] | < 1e-4 | yes | 480 |
| CMD | E | TDMS-CNN - Linear softmax | +8.03 [+7.28, +8.78] | < 1e-4 | yes | 480 |
| CMD | E | TDMS-CNN - clip k-NN MB | +11.55 [+10.32, +12.80] | < 1e-4 | yes | 480 |
| CMD | E | TDMS-CNN - clip 1-NN MB | +17.47 [+16.35, +18.60] | < 1e-4 | yes | 480 |
| CMD | E | Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal) | +8.36 [+7.31, +9.42] | < 1e-4 | yes | 480 |
| CMD | F | clip k-NN MB - clip 1-NN MB | +5.32 [+4.60, +6.03] | < 1e-4 | yes | 480 |
| CMD | F | Linear softmax - clip k-NN MB | +4.41 [+3.15, +5.66] | < 1e-4 | yes | 480 |
| CMD | F | TDMS-CNN - Linear softmax | +7.50 [+6.63, +8.39] | < 1e-4 | yes | 480 |
| CMD | F | TDMS-CNN - clip k-NN MB | +11.91 [+10.71, +13.15] | < 1e-4 | yes | 480 |
| CMD | F | TDMS-CNN - clip 1-NN MB | +17.23 [+16.08, +18.37] | < 1e-4 | yes | 480 |
| CMD | F | Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal) | +8.23 [+7.12, +9.35] | < 1e-4 | yes | 480 |

Units = test recordings (HMD 13,779 clips, CMD 14,631).

## Table 2. Artist-clustered, unstratified intervals (clip accuracy, points)

| Dataset | Protocol | Comparison | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Units |
|---|---|---|---|---|---|---|
| HMD | D | TDMS-CNN - clip k-NN MB | +10.59 [+8.78, +12.09] | < 1e-4 | yes | 56 |
| HMD | D | TDMS-CNN - clip 1-NN MB | +16.40 [+14.67, +18.07] | < 1e-4 | yes | 56 |
| HMD | D | clip k-NN MB - clip 1-NN MB | +5.81 [+4.52, +7.14] | < 1e-4 | yes | 56 |
| HMD | D | Linear softmax - clip k-NN MB | +5.21 [+3.12, +7.03] | < 1e-4 | yes | 56 |
| HMD | D | TDMS-CNN - Linear softmax | +5.38 [+4.41, +6.48] | < 1e-4 | yes | 56 |
| HMD | E | TDMS-CNN - clip k-NN MB | +10.24 [+8.38, +11.95] | < 1e-4 | yes | 56 |
| HMD | E | TDMS-CNN - clip 1-NN MB | +16.37 [+14.65, +18.21] | < 1e-4 | yes | 56 |
| HMD | E | clip k-NN MB - clip 1-NN MB | +6.13 [+4.76, +7.54] | < 1e-4 | yes | 56 |
| HMD | E | Linear softmax - clip k-NN MB | +4.89 [+2.91, +6.63] | < 1e-4 | yes | 56 |
| HMD | E | TDMS-CNN - Linear softmax | +5.35 [+4.42, +6.27] | < 1e-4 | yes | 56 |
| HMD | F | TDMS-CNN - clip k-NN MB | +11.85 [+9.66, +13.81] | < 1e-4 | yes | 56 |
| HMD | F | TDMS-CNN - clip 1-NN MB | +17.87 [+16.15, +19.59] | < 1e-4 | yes | 56 |
| HMD | F | clip k-NN MB - clip 1-NN MB | +6.02 [+5.11, +7.16] | < 1e-4 | yes | 56 |
| HMD | F | Linear softmax - clip k-NN MB | +6.21 [+4.20, +8.13] | < 1e-4 | yes | 56 |
| HMD | F | TDMS-CNN - Linear softmax | +5.64 [+4.78, +6.51] | < 1e-4 | yes | 56 |
| HMD | D - E | TDMS-CNN: drop D - E | +1.16 [+0.09, +2.20] | 0.0306 | yes | 56 |
| HMD | D - E | TDMS 1-NN MB: drop D - E | +1.13 [-0.03, +2.54] | 0.0620 | no | 56 |
| HMD | D - E | clip k-NN MB: drop D - E | +0.81 [-0.35, +2.25] | 0.2140 | no | 56 |
| HMD | D - E | drop D - E: TDMS-CNN - TDMS 1-NN MB | +0.03 [-0.99, +1.00] | 0.9464 | no | 56 |
| HMD | D - E | drop D - E: TDMS-CNN - clip k-NN MB | +0.35 [-0.83, +1.39] | 0.5294 | no | 56 |
| HMD | D - F | TDMS-CNN: drop D - F | +2.60 [+1.26, +3.88] | < 1e-4 | yes | 56 |
| HMD | D - F | TDMS 1-NN MB: drop D - F | +4.07 [+2.13, +5.97] | < 1e-4 | yes | 56 |
| HMD | D - F | clip k-NN MB: drop D - F | +3.85 [+2.03, +5.57] | < 1e-4 | yes | 56 |
| HMD | D - F | drop D - F: TDMS-CNN - TDMS 1-NN MB | -1.47 [-3.10, +0.14] | 0.0734 | no | 56 |
| HMD | D - F | drop D - F: TDMS-CNN - clip k-NN MB | -1.26 [-2.72, +0.20] | 0.0900 | no | 56 |
| CMD | D | TDMS-CNN - clip k-NN MB | +11.57 [+10.26, +12.89] | < 1e-4 | yes | 64 |
| CMD | D | TDMS-CNN - clip 1-NN MB | +17.33 [+16.07, +18.68] | < 1e-4 | yes | 64 |
| CMD | D | clip k-NN MB - clip 1-NN MB | +5.76 [+5.12, +6.46] | < 1e-4 | yes | 64 |
| CMD | D | Linear softmax - clip k-NN MB | +3.91 [+2.37, +5.55] | < 1e-4 | yes | 64 |
| CMD | D | TDMS-CNN - Linear softmax | +7.66 [+6.55, +8.74] | < 1e-4 | yes | 64 |
| CMD | E | TDMS-CNN - clip k-NN MB | +11.55 [+10.04, +13.12] | < 1e-4 | yes | 64 |
| CMD | E | TDMS-CNN - clip 1-NN MB | +17.47 [+16.07, +19.06] | < 1e-4 | yes | 64 |
| CMD | E | clip k-NN MB - clip 1-NN MB | +5.91 [+5.28, +6.65] | < 1e-4 | yes | 64 |
| CMD | E | Linear softmax - clip k-NN MB | +3.52 [+2.09, +5.02] | < 1e-4 | yes | 64 |
| CMD | E | TDMS-CNN - Linear softmax | +8.03 [+7.06, +8.91] | < 1e-4 | yes | 64 |
| CMD | F | TDMS-CNN - clip k-NN MB | +11.91 [+10.48, +13.30] | < 1e-4 | yes | 64 |
| CMD | F | TDMS-CNN - clip 1-NN MB | +17.23 [+15.86, +18.71] | < 1e-4 | yes | 64 |
| CMD | F | clip k-NN MB - clip 1-NN MB | +5.32 [+4.64, +6.11] | < 1e-4 | yes | 64 |
| CMD | F | Linear softmax - clip k-NN MB | +4.41 [+2.86, +6.24] | < 1e-4 | yes | 64 |
| CMD | F | TDMS-CNN - Linear softmax | +7.50 [+6.27, +8.65] | < 1e-4 | yes | 64 |
| CMD | D - E | TDMS-CNN: drop D - E | -0.13 [-0.93, +0.65] | 0.7586 | no | 64 |
| CMD | D - E | TDMS 1-NN MB: drop D - E | +0.01 [-0.47, +0.67] | 1.0000 | no | 64 |
| CMD | D - E | clip k-NN MB: drop D - E | -0.14 [-0.89, +0.66] | 0.7290 | no | 64 |
| CMD | D - E | drop D - E: TDMS-CNN - TDMS 1-NN MB | -0.13 [-1.05, +0.66] | 0.7444 | no | 64 |
| CMD | D - E | drop D - E: TDMS-CNN - clip k-NN MB | +0.02 [-1.15, +1.02] | 0.9678 | no | 64 |
| CMD | D - F | TDMS-CNN: drop D - F | +0.60 [-0.42, +1.58] | 0.2408 | no | 64 |
| CMD | D - F | TDMS 1-NN MB: drop D - F | +0.50 [-0.22, +1.20] | 0.1764 | no | 64 |
| CMD | D - F | clip k-NN MB: drop D - F | +0.94 [+0.03, +1.79] | 0.0446 | yes | 64 |
| CMD | D - F | drop D - F: TDMS-CNN - TDMS 1-NN MB | +0.10 [-0.87, +1.01] | 0.8158 | no | 64 |
| CMD | D - F | drop D - F: TDMS-CNN - clip k-NN MB | -0.34 [-1.48, +0.76] | 0.5458 | no | 64 |

Units = lead artists. Rows "drop D − q" give the method's clip accuracy under D minus under protocol q (paired on the same clips); rows "drop D − q: A − B" give the difference between the two methods' drops on the same draws.

## Main points

1. **Gain breakdown (recording-clustered, protocol D).** Clip k-NN (MB) is above clip 1-NN (MB) by 5.81 (HMD) and 5.76 (CMD) points; the linear softmax above clip k-NN by 5.21 and 3.91; the TDMS-CNN above the linear softmax by 5.38 and 7.66. Every interval of these steps excludes zero in every dataset and protocol.
2. **Artist-clustered gains.** With artists resampled, every TDMS-CNN − clip k-NN and TDMS-CNN − clip 1-NN interval stays above zero under D, E and F (smallest lower end 8.38 points for k-NN).
3. **Unseen artists (artist-clustered).** HMD: the TDMS-CNN drop D − F is 2.60 [1.26, 3.88], TDMS 1-NN MB 4.07 [2.13, 5.97]; difference of drops -1.47 [-3.10, 0.14] (includes zero). CMD: difference of drops 0.10 [-0.87, 1.01].
4. **Same model, 1-D against 2-D input (recording-clustered).** The linear softmax on the 2-D surface is above the linear softmax on the 1-D TDMS marginal by 3.30 (HMD) and 8.12 (CMD) points under D; every interval excludes zero.

## Files

| File | Content |
|---|---|
| `recording_clustered.csv` | Table 1, one row per dataset, protocol and comparison (acc_a, acc_b, estimate, ci_lo, ci_hi, p_boot, n_units, n_clips) |
| `artist_clustered.csv` | Table 2, same columns |
| `code/` | `run_extra.py`, `make_report.py` (copies of the code that produced these files) |
