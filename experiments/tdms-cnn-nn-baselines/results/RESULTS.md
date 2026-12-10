# Nearest-neighbour baselines on time-delayed melody surfaces (TDMS) for 30-second clips

## What was done

The existing TDMS clip baseline labels each 30 s clip with the rāga of its single nearest training clip (1-NN), using symmetric KL (MKL) or Bhattacharyya (MB) distance. The surface settings (τ = 0.3 s, power compression α = 0.75, Gaussian smoothing σ = 2 bins, 10-cent bins, 121 × 121 octave-folded) come from Gulati et al. (2016), who tuned them for whole-recording surfaces. This experiment builds stronger nearest-neighbour baselines on the same surfaces and compares them with the TDMS-CNN on the same test clips:

1. **Clip k-NN**: majority vote among the k nearest reference clips. A tie between rāgas goes to the tied rāga whose nearest member comes first. k ∈ {1, 3, 5, 7, 9, 15, 25} is chosen on validation.
2. **Clip-to-recording 1-NN and k-NN**: the references are the whole-recording TDMS of the reference recordings, computed with the same pipeline and settings.
3. **Nearest class mean**: the reference for each rāga is the mean of its reference clip surfaces ("mean of clips") or of its whole-recording surfaces ("mean of recordings").
4. **Tuned surfaces**: α ∈ {0.5, 0.75, 1.0} × σ ∈ {1, 2, 3}, recomputed from raw pitch-pair counts and chosen on the protocol-D validation folds, then used for all protocols ("tuned" rows).

Every variant was run with both MKL and MB on HMD (300 recordings, 30 rāgas, 13,779 clips) and CMD (480 recordings, 40 rāgas, 14,631 clips), under protocols D (recording-disjoint), E (album-disjoint) and F (artist-disjoint), 5 folds each.

**References and selection.** At test time the references are the four non-test folds (training + validation folds). For selection, each clip of fold f was predicted with the three training folds of test fold (f − 1) mod 5 as references; fold f is that test fold's validation fold, as for the TDMS-CNN. k and (α, σ) were chosen on pooled validation clip accuracy only; test results were not used for any choice. The best baseline per dataset × protocol is the variant with the highest validation accuracy over all classifiers, settings and both distances. Clips without a TDMS (6 HMD, 39 CMD) count as incorrect for every method. Details are in DEVIATIONS.md.

## Reproduction of the existing 1-NN

The surfaces were recomputed from raw counts. At (0.75, 2) they equal the stored clip surfaces and the stored whole-recording surfaces bit for bit (13,773 + 300 HMD, 14,592 + 480 CMD). The clip 1-NN recomputed with this code gives, for every clip, dataset, protocol (D, E, F) and distance, the same prediction, nearest neighbour (recording and clip index) and correctness as the existing baseline (`experiments/tdms-cnn-pilot/results/predictions_tdms.csv`). Pooled and per-fold clip accuracy, macro-F1 and vote accuracy differ by at most 1.4e-14 (`reproduction_check.txt`).

## Table 1. Clip accuracy (%), pooled over the five test folds

| Classifier | Distance | HMD D | HMD E | HMD F | CMD D | CMD E | CMD F |
|---|---|---:|---:|---:|---:|---:|---:|
| clip 1-NN (existing) | MKL | 59.6 | 58.7 | 55.4 | 44.8 | 44.6 | 44.2 |
| clip 1-NN (existing) | MB | 65.2 | 64.1 | 61.2 | 49.4 | 49.4 | 48.9 |
| clip k-NN | MKL | 65.9 | 65.4 | 62.2 | 50.9 | 51.4 | 50.0 |
| clip k-NN | MB | 71.1 | 70.2 | 67.2 | 55.2 | 55.3 | 54.2 |
| clip-to-recording 1-NN | MKL | 52.7 | 52.2 | 51.1 | 33.2 | 33.1 | 32.8 |
| clip-to-recording 1-NN | MB | 62.4 | 61.8 | 60.5 | 40.4 | 40.3 | 40.2 |
| clip-to-recording k-NN | MKL | 56.0 | 55.4 | 53.6 | 35.0 | 34.9 | 34.5 |
| clip-to-recording k-NN | MB | 64.1 | 63.6 | 61.3 | 42.6 | 42.5 | 42.1 |
| nearest mean of clips | MKL | 55.6 | 56.0 | 55.4 | 35.0 | 35.0 | 35.1 |
| nearest mean of clips | MB | 63.3 | 63.8 | 63.0 | 41.2 | 41.6 | 41.0 |
| nearest mean of recordings | MKL | 54.7 | 55.3 | 54.6 | 34.2 | 34.2 | 34.0 |
| nearest mean of recordings | MB | 63.7 | 64.2 | 63.3 | 41.3 | 41.1 | 40.8 |
| clip 1-NN, tuned | MKL | 60.8 | 59.8 | 56.7 | 45.5 | 45.4 | 44.9 |
| clip 1-NN, tuned | MB | 65.2 | 64.1 | 61.2 | 49.4 | 49.4 | 48.9 |
| clip k-NN, tuned | MKL | 66.7 | 66.1 | 63.0 | 51.4 | 51.4 | 50.6 |
| clip k-NN, tuned | MB | 71.1 | 70.2 | 67.2 | 55.2 | 55.3 | 54.2 |
| clip-to-recording 1-NN, tuned | MKL | 56.0 | 55.2 | 54.3 | 35.3 | 34.8 | 35.1 |
| clip-to-recording 1-NN, tuned | MB | 64.3 | 63.3 | 62.1 | 41.4 | 41.4 | 41.7 |
| clip-to-recording k-NN, tuned | MKL | 58.2 | 57.5 | 56.1 | 37.5 | 37.4 | 36.9 |
| clip-to-recording k-NN, tuned | MB | 65.8 | 64.9 | 63.1 | 44.2 | 43.6 | 43.8 |
| nearest mean of clips, tuned | MKL | 56.7 | 57.3 | 56.6 | 35.4 | 35.5 | 35.2 |
| nearest mean of clips, tuned | MB | 65.2 | 65.6 | 64.6 | 42.3 | 42.3 | 42.1 |
| nearest mean of recordings, tuned | MKL | 56.6 | 57.0 | 56.9 | 36.5 | 36.3 | 36.4 |
| nearest mean of recordings, tuned | MB | 65.4 | 65.7 | 64.8 | 42.8 | 42.5 | 42.4 |
| TDMS-CNN (mean of 3 seeds) | - | 81.6 | 80.5 | 79.0 | 66.7 | 66.8 | 66.1 |

The "extended k" variants (k also allowed to be 35, 50, 75 or 100) selected the same k as the specified grid in every case, and so gave the same accuracies. They are omitted here and kept in `summary_variants.csv`. The TDMS-CNN row is the mean over seeds 42, 142 and 242 (`experiments/tdms-cnn-robustness/results/seeds_mean_sd.csv`; per-clip correctness averaged over seeds gives the same pooled value).

## Table 2. Selected surface setting and k

| Classifier | Distance | alpha | sigma | k HMD D | k HMD E | k HMD F | k CMD D | k CMD E | k CMD F |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| clip 1-NN (existing) | MKL | 0.75/0.75 | 2/2 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip 1-NN (existing) | MB | 0.75/0.75 | 2/2 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip k-NN | MKL | 0.75/0.75 | 2/2 | 15 | 15 | 15 | 15 | 15 | 25 |
| clip k-NN | MB | 0.75/0.75 | 2/2 | 25 | 25 | 25 | 15 | 15 | 15 |
| clip-to-recording 1-NN | MKL | 0.75/0.75 | 2/2 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip-to-recording 1-NN | MB | 0.75/0.75 | 2/2 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip-to-recording k-NN | MKL | 0.75/0.75 | 2/2 | 7 | 5 | 5 | 5 | 7 | 5 |
| clip-to-recording k-NN | MB | 0.75/0.75 | 2/2 | 5 | 5 | 3 | 5 | 7 | 5 |
| nearest mean of clips | MKL | 0.75/0.75 | 2/2 | - | - | - | - | - | - |
| nearest mean of clips | MB | 0.75/0.75 | 2/2 | - | - | - | - | - | - |
| nearest mean of recordings | MKL | 0.75/0.75 | 2/2 | - | - | - | - | - | - |
| nearest mean of recordings | MB | 0.75/0.75 | 2/2 | - | - | - | - | - | - |
| clip 1-NN, tuned | MKL | 1/0.75 | 2/3 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip 1-NN, tuned | MB | 0.75/0.75 | 2/2 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip k-NN, tuned | MKL | 1/0.75 | 2/3 | 25 | 15 | 15 | 15 | 25 | 15 |
| clip k-NN, tuned | MB | 0.75/0.75 | 2/2 | 25 | 25 | 25 | 15 | 15 | 15 |
| clip-to-recording 1-NN, tuned | MKL | 1/1 | 1/2 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip-to-recording 1-NN, tuned | MB | 0.75/1 | 1/1 | 1 | 1 | 1 | 1 | 1 | 1 |
| clip-to-recording k-NN, tuned | MKL | 1/1 | 1/2 | 5 | 5 | 5 | 5 | 7 | 7 |
| clip-to-recording k-NN, tuned | MB | 0.75/1 | 1/1 | 5 | 5 | 3 | 7 | 7 | 5 |
| nearest mean of clips, tuned | MKL | 1/0.75 | 1/3 | - | - | - | - | - | - |
| nearest mean of clips, tuned | MB | 0.75/0.75 | 1/1 | - | - | - | - | - | - |
| nearest mean of recordings, tuned | MKL | 1/1 | 1/2 | - | - | - | - | - | - |
| nearest mean of recordings, tuned | MB | 0.75/1 | 1/1 | - | - | - | - | - | - |
(alpha and sigma given as HMD/CMD; '-' = no k)

## Table 3. Best baseline and the TDMS-CNN

| Dataset | Protocol | Selection | Baseline | Distance | alpha | sigma | k | Val. acc. | Clip acc. | Vote acc. | CNN clip acc. | CNN vote acc. | CNN - baseline | 95% CI | p |
|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| HMD | D | best (validation) | clip k-NN | MB | 0.75 | 2 | 25 | 68.6 | 71.1 | 96.7 | 81.6 | 98.3 | 10.6 | [9.4, 11.8] | < 1e-4 |
| HMD | D | best (test) | clip k-NN | MB | 0.75 | 2 | 25 | 68.6 | 71.1 | 96.7 | 81.6 | 98.3 | 10.6 | [9.4, 11.8] | < 1e-4 |
| HMD | D | existing 1-NN (MB) | clip 1-NN (existing) | MB | 0.75 | 2 | 1 | 62.6 | 65.2 | 96.3 | 81.6 | 98.3 | 16.4 | [15.1, 17.7] | < 1e-4 |
| HMD | E | best (validation) | clip k-NN | MB | 0.75 | 2 | 25 | 68.3 | 70.2 | 95.7 | 80.5 | 97.1 | 10.2 | [9.0, 11.5] | < 1e-4 |
| HMD | E | best (test) | clip k-NN | MB | 0.75 | 2 | 25 | 68.3 | 70.2 | 95.7 | 80.5 | 97.1 | 10.2 | [9.0, 11.5] | < 1e-4 |
| HMD | E | existing 1-NN (MB) | clip 1-NN (existing) | MB | 0.75 | 2 | 1 | 62.7 | 64.1 | 94.3 | 80.5 | 97.1 | 16.4 | [15.1, 17.6] | < 1e-4 |
| HMD | F | best (validation) | clip k-NN | MB | 0.75 | 2 | 25 | 65.6 | 67.2 | 90.3 | 79.0 | 96.6 | 11.8 | [10.6, 13.1] | < 1e-4 |
| HMD | F | best (test) | clip k-NN | MB | 0.75 | 2 | 25 | 65.6 | 67.2 | 90.3 | 79.0 | 96.6 | 11.8 | [10.6, 13.1] | < 1e-4 |
| HMD | F | existing 1-NN (MB) | clip 1-NN (existing) | MB | 0.75 | 2 | 1 | 59.6 | 61.2 | 92.0 | 79.0 | 96.6 | 17.9 | [16.6, 19.1] | < 1e-4 |
| CMD | D | best (validation) | clip k-NN | MB | 0.75 | 2 | 15 | 52.8 | 55.2 | 80.0 | 66.7 | 92.2 | 11.6 | [10.5, 12.6] | < 1e-4 |
| CMD | D | best (test) | clip k-NN | MB | 0.75 | 2 | 15 | 52.8 | 55.2 | 80.0 | 66.7 | 92.2 | 11.6 | [10.5, 12.6] | < 1e-4 |
| CMD | D | existing 1-NN (MB) | clip 1-NN (existing) | MB | 0.75 | 2 | 1 | 46.8 | 49.4 | 82.1 | 66.7 | 92.2 | 17.3 | [16.3, 18.4] | < 1e-4 |
| CMD | E | best (validation) | clip k-NN | MB | 0.75 | 2 | 15 | 52.9 | 55.3 | 81.7 | 66.8 | 92.6 | 11.6 | [10.3, 12.8] | < 1e-4 |
| CMD | E | best (test) | clip k-NN | MB | 0.75 | 2 | 15 | 52.9 | 55.3 | 81.7 | 66.8 | 92.6 | 11.6 | [10.3, 12.8] | < 1e-4 |
| CMD | E | existing 1-NN (MB) | clip 1-NN (existing) | MB | 0.75 | 2 | 1 | 47.7 | 49.4 | 81.9 | 66.8 | 92.6 | 17.5 | [16.4, 18.6] | < 1e-4 |
| CMD | F | best (validation) | clip k-NN | MB | 0.75 | 2 | 15 | 52.5 | 54.2 | 77.1 | 66.1 | 91.2 | 11.9 | [10.7, 13.1] | < 1e-4 |
| CMD | F | best (test) | clip k-NN | MB | 0.75 | 2 | 15 | 52.5 | 54.2 | 77.1 | 66.1 | 91.2 | 11.9 | [10.7, 13.1] | < 1e-4 |
| CMD | F | existing 1-NN (MB) | clip 1-NN (existing) | MB | 0.75 | 2 | 1 | 47.0 | 48.9 | 79.4 | 66.1 | 91.2 | 17.2 | [16.1, 18.4] | < 1e-4 |
(p = 0 in all 10,000 draws is printed as < 1e-4)

"Best (validation)" is the baseline chosen on validation accuracy. "Best (test)" is the baseline with the highest test accuracy, an optimistic upper bound for the baselines. Both are the same variant in all six cases: clip k-NN with MB at the default setting (0.75, 2), with k = 25 on HMD and k = 15 on CMD. The tuned and extended-k versions of this variant select the same setting and k, so they give identical predictions. "CNN − baseline" is the difference in pooled clip accuracy, with a recording-clustered bootstrap: recordings resampled with replacement within each rāga, 10,000 draws, `numpy.random.default_rng(0)`, 95% percentile interval, two-sided p = min(1, 2 · min(share ≤ 0, share ≥ 0)). "Vote acc." is recording accuracy by majority vote over clips. The TDMS-CNN vote accuracy is the mean over the three seeds. The bootstrap for every variant is in `bootstrap_cnn_minus_baseline.csv`.

## Table 4. Recording accuracy (%) by majority vote over clips

| Classifier | Distance | HMD D | HMD E | HMD F | CMD D | CMD E | CMD F |
|---|---|---:|---:|---:|---:|---:|---:|
| clip 1-NN (existing) | MKL | 96.3 | 92.7 | 91.7 | 78.5 | 79.0 | 77.5 |
| clip 1-NN (existing) | MB | 96.3 | 94.3 | 92.0 | 82.1 | 81.9 | 79.4 |
| clip k-NN | MKL | 95.0 | 94.0 | 89.0 | 75.2 | 75.2 | 71.7 |
| clip k-NN | MB | 96.7 | 95.7 | 90.3 | 80.0 | 81.7 | 77.1 |
| clip-to-recording 1-NN | MKL | 86.3 | 85.3 | 85.3 | 70.0 | 69.0 | 68.3 |
| clip-to-recording 1-NN | MB | 95.0 | 93.7 | 93.0 | 77.3 | 78.3 | 77.7 |
| clip-to-recording k-NN | MKL | 90.0 | 88.7 | 85.3 | 71.0 | 69.8 | 71.0 |
| clip-to-recording k-NN | MB | 94.7 | 93.7 | 93.0 | 77.7 | 77.5 | 76.5 |
| nearest mean of clips | MKL | 91.0 | 91.3 | 91.3 | 70.6 | 70.2 | 69.0 |
| nearest mean of clips | MB | 93.3 | 93.3 | 93.3 | 76.5 | 76.0 | 75.0 |
| nearest mean of recordings | MKL | 89.3 | 90.0 | 90.7 | 69.4 | 68.1 | 65.6 |
| nearest mean of recordings | MB | 93.3 | 94.3 | 92.7 | 76.9 | 75.4 | 75.0 |
| clip 1-NN, tuned | MKL | 96.0 | 93.7 | 91.0 | 81.7 | 82.1 | 79.6 |
| clip 1-NN, tuned | MB | 96.3 | 94.3 | 92.0 | 82.1 | 81.9 | 79.4 |
| clip k-NN, tuned | MKL | 94.3 | 93.0 | 89.0 | 77.5 | 76.0 | 76.0 |
| clip k-NN, tuned | MB | 96.7 | 95.7 | 90.3 | 80.0 | 81.7 | 77.1 |
| clip-to-recording 1-NN, tuned | MKL | 90.7 | 89.0 | 89.7 | 73.8 | 73.3 | 71.9 |
| clip-to-recording 1-NN, tuned | MB | 95.0 | 93.3 | 92.7 | 81.5 | 80.0 | 78.5 |
| clip-to-recording k-NN, tuned | MKL | 90.0 | 90.7 | 88.3 | 76.2 | 75.0 | 74.2 |
| clip-to-recording k-NN, tuned | MB | 94.7 | 92.0 | 91.7 | 78.1 | 79.4 | 79.6 |
| nearest mean of clips, tuned | MKL | 90.0 | 90.3 | 89.3 | 72.1 | 72.7 | 70.8 |
| nearest mean of clips, tuned | MB | 94.7 | 93.7 | 92.0 | 75.2 | 76.7 | 73.3 |
| nearest mean of recordings, tuned | MKL | 89.7 | 89.7 | 90.0 | 74.2 | 72.3 | 72.1 |
| nearest mean of recordings, tuned | MB | 94.0 | 94.0 | 93.0 | 77.9 | 78.1 | 75.2 |
| TDMS-CNN (mean of 3 seeds) | - | 98.3 | 97.1 | 96.6 | 92.2 | 92.6 | 91.2 |

## Table 5. Surface-setting grid: protocol-D validation clip accuracy (%)

| Dataset | Classifier | Distance | a0.5 s1 | a0.5 s2 | a0.5 s3 | a0.75 s1 | a0.75 s2 | a0.75 s3 | a1 s1 | a1 s2 | a1 s3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HMD | clip 1-NN | MKL | 51.8 | 53.4 | 53.7 | 55.5 | 56.9 | 56.9 | 56.9 | 58.3 | 57.2 |
| HMD | clip 1-NN | MB | 59.6 | 61.4 | 60.1 | 61.0 | 62.6 | 61.1 | 58.9 | 60.7 | 59.0 |
| HMD | clip k-NN | MKL | 59.0 | 59.9 | 60.2 | 62.0 | 63.1 | 62.7 | 63.6 | 64.2 | 62.6 |
| HMD | clip k-NN | MB | 65.8 | 67.2 | 65.9 | 67.3 | 68.6 | 67.1 | 64.9 | 66.2 | 64.6 |
| HMD | clip-to-recording 1-NN | MKL | 42.9 | 43.1 | 43.2 | 51.8 | 51.2 | 49.6 | 54.3 | 52.4 | 49.8 |
| HMD | clip-to-recording 1-NN | MB | 57.8 | 55.7 | 51.6 | 62.7 | 60.8 | 57.1 | 58.9 | 57.5 | 54.1 |
| HMD | clip-to-recording k-NN | MKL | 47.6 | 47.1 | 46.9 | 54.2 | 53.6 | 52.3 | 56.0 | 54.1 | 51.3 |
| HMD | clip-to-recording k-NN | MB | 61.1 | 59.2 | 55.3 | 63.5 | 61.9 | 58.7 | 59.5 | 58.1 | 54.7 |
| HMD | nearest mean of clips | MKL | 52.4 | 51.5 | 50.5 | 54.5 | 53.5 | 51.7 | 54.9 | 53.9 | 51.0 |
| HMD | nearest mean of clips | MB | 63.2 | 61.1 | 57.4 | 63.3 | 61.4 | 57.7 | 60.3 | 58.9 | 55.2 |
| HMD | nearest mean of recordings | MKL | 46.6 | 46.3 | 45.6 | 53.3 | 52.6 | 51.1 | 54.5 | 53.0 | 50.1 |
| HMD | nearest mean of recordings | MB | 59.9 | 58.2 | 54.1 | 63.4 | 61.7 | 57.6 | 59.8 | 58.3 | 54.2 |
| CMD | clip 1-NN | MKL | 38.8 | 41.1 | 42.2 | 40.6 | 42.6 | 43.4 | 41.3 | 42.8 | 42.3 |
| CMD | clip 1-NN | MB | 45.3 | 46.2 | 45.8 | 45.8 | 46.8 | 45.9 | 44.3 | 45.3 | 44.4 |
| CMD | clip k-NN | MKL | 44.7 | 46.8 | 48.0 | 46.5 | 48.5 | 48.7 | 47.3 | 48.3 | 47.5 |
| CMD | clip k-NN | MB | 50.7 | 52.0 | 51.8 | 51.4 | 52.8 | 51.9 | 49.7 | 50.6 | 49.7 |
| CMD | clip-to-recording 1-NN | MKL | 22.9 | 26.1 | 27.5 | 29.1 | 32.6 | 33.3 | 33.1 | 34.8 | 34.1 |
| CMD | clip-to-recording 1-NN | MB | 34.3 | 34.1 | 32.3 | 40.4 | 39.8 | 37.9 | 40.8 | 39.6 | 36.9 |
| CMD | clip-to-recording k-NN | MKL | 25.3 | 28.4 | 29.7 | 31.4 | 34.5 | 35.0 | 35.1 | 36.6 | 35.9 |
| CMD | clip-to-recording k-NN | MB | 36.7 | 36.2 | 34.2 | 42.6 | 41.8 | 39.4 | 42.8 | 41.6 | 38.8 |
| CMD | nearest mean of clips | MKL | 30.3 | 33.6 | 34.7 | 31.7 | 34.6 | 35.2 | 32.4 | 34.7 | 34.4 |
| CMD | nearest mean of clips | MB | 40.9 | 40.3 | 38.3 | 41.7 | 40.9 | 38.7 | 40.6 | 39.6 | 37.1 |
| CMD | nearest mean of recordings | MKL | 24.0 | 27.3 | 28.7 | 30.4 | 34.0 | 34.5 | 34.7 | 36.3 | 35.2 |
| CMD | nearest mean of recordings | MB | 34.1 | 33.9 | 32.5 | 41.2 | 40.7 | 38.4 | 42.1 | 41.0 | 38.4 |

## Table 6. Clip accuracy against k (protocol D, default setting)

| Dataset | Classifier | Distance | Set | k=1 | k=3 | k=5 | k=7 | k=9 | k=15 | k=25 | k=35 | k=50 | k=75 | k=100 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HMD | clip k-NN | MKL | val | 56.9 | 59.6 | 61.7 | 62.5 | 62.6 | 63.1 | 62.8 | 62.3 | 61.7 | 60.1 | 58.9 |
| HMD | clip k-NN | MKL | test | 59.6 | 62.2 | 64.3 | 65.1 | 65.8 | 65.9 | 65.9 | 65.3 | 64.8 | 64.1 | 62.8 |
| HMD | clip k-NN | MB | val | 62.6 | 65.3 | 67.1 | 67.7 | 67.8 | 68.2 | 68.6 | 67.7 | 67.0 | 65.8 | 64.4 |
| HMD | clip k-NN | MB | test | 65.2 | 67.6 | 69.3 | 70.0 | 70.6 | 70.7 | 71.1 | 70.5 | 70.0 | 69.1 | 67.8 |
| HMD | clip-to-recording k-NN | MKL | val | 51.2 | 52.2 | 53.4 | 53.6 | 53.4 | 51.0 | 48.1 | 46.9 | 47.2 | 48.6 | 49.5 |
| HMD | clip-to-recording k-NN | MKL | test | 52.7 | 54.3 | 55.7 | 56.0 | 55.6 | 54.7 | 51.3 | 49.1 | 47.3 | 47.3 | 48.6 |
| HMD | clip-to-recording k-NN | MB | val | 60.8 | 61.5 | 61.9 | 61.6 | 60.8 | 58.9 | 55.6 | 54.3 | 55.3 | 57.6 | 58.6 |
| HMD | clip-to-recording k-NN | MB | test | 62.4 | 63.4 | 64.1 | 64.1 | 64.0 | 61.8 | 59.2 | 56.5 | 54.7 | 55.4 | 57.5 |
| CMD | clip k-NN | MKL | val | 42.6 | 44.8 | 46.9 | 47.9 | 48.1 | 48.5 | 47.8 | 47.6 | 46.8 | 45.7 | 44.7 |
| CMD | clip k-NN | MKL | test | 44.8 | 47.2 | 49.7 | 49.9 | 50.6 | 50.9 | 50.9 | 50.2 | 49.7 | 48.8 | 48.0 |
| CMD | clip k-NN | MB | val | 46.8 | 48.9 | 50.9 | 51.8 | 52.1 | 52.8 | 52.0 | 51.7 | 51.0 | 49.7 | 48.7 |
| CMD | clip k-NN | MB | test | 49.4 | 51.4 | 53.5 | 54.2 | 54.8 | 55.2 | 54.9 | 54.3 | 54.1 | 53.1 | 52.3 |
| CMD | clip-to-recording k-NN | MKL | val | 32.6 | 33.6 | 34.5 | 34.2 | 34.3 | 33.3 | 30.7 | 28.1 | 24.2 | 20.6 | 18.1 |
| CMD | clip-to-recording k-NN | MKL | test | 33.2 | 34.3 | 35.0 | 35.3 | 35.3 | 35.1 | 33.5 | 32.3 | 29.9 | 26.3 | 23.6 |
| CMD | clip-to-recording k-NN | MB | val | 39.8 | 40.8 | 41.8 | 41.7 | 41.4 | 40.0 | 36.5 | 33.0 | 28.9 | 24.2 | 21.5 |
| CMD | clip-to-recording k-NN | MB | test | 40.4 | 41.6 | 42.6 | 42.9 | 42.8 | 42.2 | 40.4 | 38.4 | 35.3 | 30.9 | 27.7 |

## Table 7. Per-fold test clip accuracy of the best baseline

| Dataset | Protocol | Baseline | Distance | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean | sd |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| HMD | D | clip k-NN | MB | 70.1 | 74.2 | 69.7 | 71.1 | 70.3 | 71.1 | 1.8 |
| HMD | E | clip k-NN | MB | 69.3 | 71.9 | 70.5 | 69.9 | 69.8 | 70.3 | 1.0 |
| HMD | F | clip k-NN | MB | 59.6 | 69.6 | 71.4 | 69.0 | 65.5 | 67.0 | 4.7 |
| CMD | D | clip k-NN | MB | 58.7 | 52.0 | 58.1 | 51.6 | 54.8 | 55.0 | 3.3 |
| CMD | E | clip k-NN | MB | 55.7 | 53.6 | 57.0 | 55.7 | 54.4 | 55.3 | 1.3 |
| CMD | F | clip k-NN | MB | 52.1 | 53.4 | 54.3 | 55.0 | 56.3 | 54.2 | 1.6 |

## Findings

- **k-NN voting is the only change that clearly helps.** Clip k-NN with MB raises clip accuracy over the existing MB 1-NN from 65.2 to 71.1 (HMD D), 64.1 to 70.2 (HMD E), 61.2 to 67.2 (HMD F), 49.4 to 55.2 (CMD D), 49.4 to 55.3 (CMD E) and 48.9 to 54.2 (CMD F). Validation accuracy peaks at k = 15–25 and falls for larger k (Table 6), so the edge of the specified grid did not limit the result.
- **Whole-recording references and class means do not beat clip k-NN.** With MB, clip-to-recording 1-NN and k-NN and the two nearest-mean classifiers reach 60.5–65.8% on HMD and 40.2–44.2% on CMD, including the tuned versions. On HMD they are close to the existing MB 1-NN under D and E and above it under F (up to 64.8 vs 61.2). On CMD they are well below it (existing MB 1-NN 48.9–49.4).
- **Tuning α and σ gives little.** For the MB clip classifiers the default (0.75, 2) was selected on both datasets. MKL and the whole-recording and class-mean classifiers preferred other settings, often less smoothing (σ = 1). Their test accuracy changed by between 0 and about 3 points, for example clip-to-recording 1-NN with MKL on HMD D from 52.7 to 56.0. None of them came close to MB clip k-NN.
- **The TDMS-CNN stays well ahead of the strongest baseline.** CNN minus the best baseline in clip accuracy: HMD D 10.6 [9.4, 11.8], E 10.2 [9.0, 11.5], F 11.8 [10.6, 13.1]; CMD D 11.6 [10.5, 12.6], E 11.6 [10.3, 12.8], F 11.9 [10.7, 13.1] points. In every case p < 1e-4 (no bootstrap draw at or below zero). Against the existing MB 1-NN the differences are 16.4–17.9 points. Because the best baseline was also the test-best variant, these intervals are not inflated by the selection step.
- **Recording accuracy.** Majority voting brings the baselines much closer to the CNN on HMD (best baseline 96.7 / 95.7 / 90.3% for D / E / F against the CNN's 98.3 / 97.1 / 96.6%). The gap stays large on CMD (80.0 / 81.7 / 77.1% against 92.2 / 92.6 / 91.2%). Better clip accuracy does not always give better vote accuracy: the existing MB 1-NN votes slightly better than MB clip k-NN on CMD D (82.1 vs 80.0) and HMD F (92.0 vs 90.3).

## Run time

CPU only (16 worker processes for the raw counts, then 16 OpenBLAS threads in one process; at least 6 of 24 logical cores left free at all times).

- Raw counts and surface checks: 20 s (HMD) + 23 s (CMD).
- Distances and neighbour lists, 2 datasets × 9 surface settings: 1,833 s (30.5 min) in total, 91–116 s per dataset × setting (`timing_distances.csv`). The 16 non-default settings (the α/σ tuning) took 1,607 s of this.
- Evaluation of all configurations: 129 s. Bootstrap: 5 s.

Total compute was about 34 minutes. The default setting was also computed once before the k grid was extended (about 3 minutes, not included above).

## Files

- `summary_variants.csv`: one row per dataset × protocol × variant × distance, with the selected α, σ, k, validation accuracy, test clip accuracy, macro-F1, vote accuracy and fold mean/sd. `per_fold_variants.csv` holds the same per fold.
- `all_configs_pooled.csv` / `all_configs_per_fold.csv`: every dataset × setting × distance × protocol × reference set × classifier × k (k ∈ {1, …, 25, 35, 50, 75, 100}).
- `best_variants.csv`; `predictions_best_variants.csv.gz` (per-clip predictions of the best variants and of the existing 1-NN); `bootstrap_cnn_minus_baseline.csv`; `cnn_reference.csv`.
- `reproduction_check.txt`, `checks_and_timing.json`, `timing_distances.csv`; `code/` (s01–s05, run in order).
