# Clip-level leakage on the CompMusic datasets (TDMS and pitch CNN arm A, HMD and CMD): results

## 1. Setup

- **Machine:** NVIDIA GeForce RTX 5070 Laptop GPU.
- **Data:** CompMusic features release, `<COMPMUSIC_HOME>\RagaDataset\Hindustani` and `<COMPMUSIC_HOME>\RagaDataset\Carnatic`. Pitch `.pitchSilIntrpPP`, tonic `.tonicFine`.
- **Environment:** the pitch-CNN run's Python environment, reused (`<pitch-CNN venv>/python`): python 3.12.16, torch 2.11.0+cu128 cuda 12.8 cudnn 91900; numpy 2.4.3 scipy 1.18.1 scikit-learn 1.9.1 pandas 3.0.6 (`environment.txt`). Reference code used unchanged (SHA-256 in `environment.txt`; `exp1/SHA256SUMS` all OK).
- **Clips, HMD:** 300 recordings, 13779 clips (min 3, max 142 per recording). Clips are the CNN chunk files of the pitch-CNN run (01_extract_features.py, features-only mode), reused from `<pitch-CNN folder>\work\features\hindustani\pitch`. Check against `reference_results/cnn/chunks_index.csv` (13779 clips): 0 per-recording mismatches; the 01 rule floor((last timestamp + hop)/30) recomputed from every pitch file gives the same counts.
- **Fold file checks, HMD:** every clip once: True; one `fold_recording` per recording: True; recordings whose clips fall in more than one `fold_clip` value: 300/300 = **100.0%**. Clips per fold: `fold_clip` [2756, 2756, 2756, 2756, 2755], `fold_recording` [3050, 2570, 2660, 2907, 2592].
- **Clips, CMD:** 480 recordings, 14631 clips (min 2, max 134 per recording). Clips are the CNN chunk files of the pitch-CNN run (01_extract_features.py, features-only mode), reused from `<pitch-CNN folder>\work\features\carnatic\pitch`. Check against `reference_results/cnn/chunks_index.csv` (14631 clips): 0 per-recording mismatches; the 01 rule floor((last timestamp + hop)/30) recomputed from every pitch file gives the same counts.
- **Fold file checks, CMD:** every clip once: True; one `fold_recording` per recording: True; recordings whose clips fall in more than one `fold_clip` value: 480/480 = **100.0%**. Clips per fold: `fold_clip` [2927, 2926, 2926, 2926, 2926], `fold_recording` [2953, 3080, 3198, 2643, 2757].
- **τ:** 68 frames for every clip (HMD 13779, CMD 14631). Each clip was passed with a clip-local time column (k × hop, hop = the recording's first time step); with absolute timestamps τ would have been 67 for 20 HMD and 50 CMD clips (`tdms_clip_info.csv`, column `tau_frames_abs`).
- **Clips without a TDMS** (no frame pair left after the 60 Hz cut): HMD 6, CMD 39 (listed in `tdms_clip_info.csv`, `tdms_ok = 0`); counted as incorrect in the primary clip accuracy.
- **Distance check** (`distance_check.csv`): matrix formulation vs the unchanged ported functions on 10,000 random clip pairs per dataset and distance: max absolute difference 1.3e-15, max relative difference 3.6e-13 (limit 1e-9): **pass**. Also on 2,000 nearest-neighbour pairs (max relative difference 4.2e-12). Infinite MB distances in the full matrices: HMD 3070, CMD 8464 ordered pairs, kept as the largest distance; on a sample of 1,000 of them per dataset the ported function also gives +inf. No nearest neighbour is at an infinite distance (asserted). Every final nearest neighbour and its distance come from the ported function, evaluated on the matrix shortlist (see DEVIATIONS.md).
- **Seeds:** fold_clip `StratifiedKFold(5, shuffle=True, random_state=42)`; TDMS tie RNG `np.random.default_rng(42)` (ties at the nearest distance across all TDMS protocols and variants: 0); CNN seed 42 (primary) and HMD seeds 142, 242 (03 seeds PyTorch with seed + fold; cuDNN non-deterministic, as in the pitch-CNN run).

## 2. Table 1: TDMS clip accuracy (%)

| Dataset | Protocol | MKL | MB | Macro-F1 (MKL) | Vote acc. (MKL) | Fold mean ± sd (MKL) | n test clips |
|---|---|---|---|---|---|---|---|
| HMD | TL: leave-one-clip-out | 74.6 | 80.8 | 73.7 | 98.7 | — | 13779 |
| HMD | TC: clip-random 5-fold | 73.2 | 79.5 | 72.3 | 94.0 | 73.2 ± 0.9 | 13779 |
| HMD | TD: recording-disjoint 5-fold | 59.6 | 65.2 | 58.7 | 96.3 | 59.6 ± 2.3 | 13779 |
| CMD | TL: leave-one-clip-out | 59.5 | 67.0 | 59.3 | 95.8 | — | 14631 |
| CMD | TC: clip-random 5-fold | 57.9 | 65.4 | 57.6 | 79.4 | 57.9 ± 0.6 | 14631 |
| CMD | TD: recording-disjoint 5-fold | 44.8 | 49.4 | 42.9 | 78.5 | 44.7 ± 2.4 | 14631 |

Pooled over all clips; clips without a TDMS count as incorrect. Vote accuracy: majority vote over each recording's test clips (TC: per recording and fold, HMD 1474, CMD 2281 groups; TL and TD: per recording). Fold mean and sample sd over the five folds. Accuracy over clips with a TDMS only (secondary), MKL: HMD TL 74.6; HMD TC 73.2; HMD TD 59.6; CMD TL 59.6; CMD TC 58.1; CMD TD 44.9. Per-fold values in `summary.csv`.

## 3. Table 2: CNN chunk accuracy (%), seed 42

| Dataset | Protocol | Chunk acc. | Macro-F1 | Vote acc. | Fold mean ± sd |
|---|---|---|---|---|---|
| HMD | NC: clip-random | 64.7 | 63.0 | 88.3 | 64.7 ± 0.8 |
| HMD | ND: recording-disjoint (copied) | 51.5 | 50.5 | 83.0 | 51.7 ± 3.2 |
| CMD | NC: clip-random | 50.7 | 47.5 | 68.2 | 50.7 ± 2.1 |
| CMD | ND: recording-disjoint (copied) | 40.9 | 38.4 | 70.6 | 41.0 ± 3.9 |

ND: per-chunk predictions copied from `reference_results/cnn/predictions_chunks.csv` (protocol D, seed 42); chunk accuracy per fold equals `reference_results/cnn/summary.csv` (asserted); macro-F1 here is chunk-level, computed from those copied predictions; vote accuracy = recording accuracy from the copied `predictions_recordings.csv`. NC vote accuracy: 03's majority vote per pseudo-recording (recording × fold_clip), HMD 1474, CMD 2281 pseudo-recordings. Macro-F1 averaged over the rāgas present in the test clips.

**Reference values (copied from `reference_results/`):** HMD TDMS recording accuracy, protocol D, MKL, pooled: 98.3% (`reference_results/tdms_hmd/summary.csv`); HMD CNN recording accuracy, protocol D, seed 42, pooled: 83.0% (`reference_results/cnn/predictions_recordings.csv`); CMD TDMS recording accuracy, protocol D, MKL, pooled: 86.9% (`reference_results/tdms_cmd/summary.csv`); CMD CNN recording accuracy, protocol D, seed 42, pooled: 70.6% (`reference_results/cnn/predictions_recordings.csv`).

## 4. Table 3: Leakage effect

| Dataset | Method | Clip-random − recording-disjoint (points) | McNemar b | McNemar c | McNemar p | Wilcoxon n | Median difference (points) | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| HMD | TDMS (MKL, TC − TD) | 13.6 | 2312 | 441 | 1.1e-304 | 300 | 10.8 | 6.0e-36 |
| HMD | CNN (seed 42, NC − ND) | 13.2 | 2891 | 1078 | 9.6e-189 | 300 | 10.8 | 1.5e-22 |
| CMD | TDMS (MKL, TC − TD) | 13.1 | 2425 | 502 | 1.3e-300 | 480 | 10.0 | 5.1e-50 |
| CMD | CNN (seed 42, NC − ND) | 9.7 | 2817 | 1391 | 4.7e-109 | 480 | 7.7 | 4.7e-27 |

b = clips correct under the clip-random protocol only, c = correct under the recording-disjoint protocol only; exact binomial McNemar test, two-sided, all clips matched on (`mbid`, `chunk_index`). Wilcoxon signed-rank (two-sided, `scipy.stats.wilcoxon` default zero handling) on per-recording mean clip correctness; n = recordings (recordings with a zero difference: HMD TDMS 29, HMD CNN 24, CMD TDMS 69, CMD CNN 72); median of the per-recording difference.

TDMS, other differences (points): HMD TL − TD MKL 15.0, MB 15.6; HMD TC − TD MB 14.3 (McNemar p < 1e-300); CMD TL − TD MKL 14.7, MB 17.6; CMD TC − TD MB 16.0 (McNemar p < 1e-300). File: `leakage_effect.csv`.

## 5. Same-recording neighbours and clip-level contamination

**Same-recording nearest neighbours (TDMS).** Percentage of test clips whose nearest neighbour is another clip of the same recording, and clip accuracy for those clips and for the clips whose nearest neighbour is from another recording (clips without a TDMS are in neither group).

| Dataset | Protocol | Variant | NN from same recording (%) | Acc., NN same recording | Acc., NN other recording | n test |
|---|---|---|---|---|---|---|
| HMD | TL | MKL | 40.3 | 100.0 | 57.4 | 13779 |
| HMD | TL | MB | 48.9 | 100.0 | 62.6 | 13779 |
| HMD | TC | MKL | 38.8 | 100.0 | 56.2 | 13779 |
| HMD | TC | MB | 46.9 | 100.0 | 61.5 | 13779 |
| CMD | TL | MKL | 29.7 | 100.0 | 42.5 | 14631 |
| CMD | TL | MB | 37.6 | 100.0 | 47.3 | 14631 |
| CMD | TC | MKL | 27.9 | 100.0 | 41.8 | 14631 |
| CMD | TC | MB | 35.5 | 100.0 | 46.5 | 14631 |

**Clip-level contamination.** Percentage of test clips with another clip of the same recording in their reference set (TDMS: clips with a TDMS in the reference folds) or in their training folds (CNN: the three training folds; validation fold excluded), computed from the fold files.

| Dataset | Protocol | Contaminated test clips (%) | Per fold (%) | n test |
|---|---|---|---|---|
| HMD | TL (TDMS) | 100.0 | — | 13779 |
| HMD | TC (TDMS) | 100.0 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 13779 |
| HMD | TD (TDMS) | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 13779 |
| HMD | NC (CNN) | 100.0 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 13779 |
| HMD | ND (CNN) | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 13779 |
| CMD | TL (TDMS) | 100.0 | — | 14631 |
| CMD | TC (TDMS) | 100.0 | 100.0 / 100.0 / 100.0 / 100.0 / 100.0 | 14631 |
| CMD | TD (TDMS) | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 14631 |
| CMD | NC (CNN) | 100.0 | 100.0 / 100.0 / 100.0 / 99.9 / 100.0 | 14631 |
| CMD | ND (CNN) | 0.0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 14631 |

Files: `same_recording_nn.csv`, `contamination_clip.csv`.

## 6. Extra CNN seeds (HMD)

Decision rule: estimate = 2 × measured HMD seed-42 NC training time = 2 × 3139 s = 1.74 h, budget 3.0 h → **run**.

| Seed | NC chunk acc. | ND chunk acc. (copied) | NC − ND (points) | McNemar b / c | McNemar p | Wilcoxon median diff. | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 42 | 64.7 | 51.5 | 13.2 | 2891 / 1078 | 9.6e-189 | 10.8 | 1.5e-22 |
| 142 | 65.8 | 50.8 | 15.0 | 3038 / 976 | 1.8e-243 | 13.0 | 1.1e-30 |
| 242 | 64.2 | 52.5 | 11.8 | 2768 / 1144 | 5.7e-153 | 9.1 | 6.2e-19 |

NC − ND over seeds 42, 142, 242: mean 13.3, sample sd 1.6 points. ND values copied from `reference_results/cnn/predictions_chunks.csv` for the same seed.

## 7. Notes

- TDMS (MKL) clip accuracy is higher under clip-random than recording-disjoint folds: TC − TD HMD 13.6 points (McNemar p 1.1e-304, Wilcoxon p 6.0e-36); CMD 13.1 points (McNemar p 1.3e-300, Wilcoxon p 5.1e-50). With MB: HMD 14.3; CMD 16.0 points.
- CNN chunk accuracy (seed 42) is higher under NC than under the copied ND results: NC − ND HMD 13.2 points (McNemar p 9.6e-189, Wilcoxon p 1.5e-22); CMD 9.7 points (McNemar p 4.7e-109, Wilcoxon p 4.7e-27).
- In TC (MKL), the nearest neighbour is another clip of the same recording for HMD 38.8% of test clips (accuracy 100.0%, against 56.2% for the other clips with a TDMS); CMD 27.9% of test clips (accuracy 100.0%, against 41.8% for the other clips with a TDMS).
- Clip-level contamination: HMD TC 100.0%, NC 100.0%, TD 0.0%, ND 0.0%; CMD TC 100.0%, NC 100.0%, TD 0.0%, ND 0.0% of test clips.
- TDMS (MKL) vote accuracy: HMD TC 94.0% (per recording and fold), TD 96.3% (per recording); CMD TC 79.4% (per recording and fold), TD 78.5% (per recording). The TC and TD vote groups differ in size, so the two are not paired.
