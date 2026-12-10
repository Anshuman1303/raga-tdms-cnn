# Pitch CNN (Experiment 1, arm A) re-evaluated on the TDMS folds: results

## 1. Setup

- **Code:** the team's Experiment 1 code, `<Experiment 1 code>` (no git repository, so no hash). Copied unchanged to `results/code/exp1/` (SHA-256 in `results/code/exp1/SHA256SUMS`; first 12 hex: `00_download.py` f737d6a9b1f4, `01_extract_features.py` f31fdc3c84c5, `02_build_bags.py` 8c95c5004fb5, `03_train.py` ff24cb4e2b26, `04_analyze.py` 1b6b4b2f320f, `05_predict.py` 48c35a5463e4). Arm A is run through `results/code/run_armA.py`, which imports `03_train.py` unchanged (fold source and evaluation set differ, see DEVIATIONS.md).
- **Data:** CompMusic features release, `<COMPMUSIC_HOME>\RagaDataset\Hindustani` and `...\Carnatic`, downloaded from Zenodo record 7278506 with the team's `00_download.py` (md5 verified). Pitch `.pitchSilIntrpPP`, tonic `.tonicFine` for every recording; index `_info_/path_mbid_ragaid.json`.
- **Chunks, HMD:** 300 recordings, 13779 chunks of 120 × 256 (min 3, max 142 per recording; zero-chunk recordings: 0). Per recording in `chunks_index.csv`.
- **Chunks, CMD:** 480 recordings, 14631 chunks of 120 × 256 (min 2, max 134 per recording; zero-chunk recordings: 0). Per recording in `chunks_index.csv`.
- **HMD chunks vs Experiment 1:** the 300 HMD chunk files are bit-identical to Experiment 1's (`results/code/compare_chunks.py`; output in run_log.md).
- **Arm-A settings (read from `03_train.py`):** ChunkEncoder = 4 × [Conv2d 3×3 (pad 1) → BatchNorm2d → ReLU → MaxPool 2×2] with 32/64/128/128 channels → AdaptiveAvgPool → Linear 128→128 → ReLU; classifier Linear 128→C. Parameters: 261,342 (HMD, C = 30), 262,632 (CMD, C = 40). Batch size 128 chunks; Adam lr 0.001, weight decay 0.0001; ReduceLROnPlateau (mode max on val macro-F1, patience 5, factor 0.5); early stopping patience 10 on recording-level validation macro-F1, best epoch restored; epochs cap 150 for every protocol. Recording prediction = majority vote over all chunks; ties go to the tied rāga with the highest mean chunk softmax probability.
- **fp32 / BatchNorm:** fp32 confirmed (`--amp` off: amp = False; TF32 disabled); BatchNorm statistics recomputed on the training set before every evaluation confirmed (bn_recal = True).
- **Seeds:** primary 42 (Experiment 1 default; used in every table), extra HMD seeds 142 and 242. 03 seeds PyTorch (model init and shuffling generator) with seed + fold; the wrapper also seeds Python and NumPy. cuDNN determinism **off** (`cudnn.benchmark = True`, as in 03), so a re-run with the same seed is not bit-identical (see Notes).
- **Hardware / software:** NVIDIA GeForce RTX 5070 Laptop GPU; Python 3.12.16, torch 2.11.0+cu128 cuda 12.8 cudnn 91900 (`environment.txt`).

## 2. Sanity gate

HMD protocol D pooled recording accuracy (seed 42): **83.0%**, threshold 70.0%: **PASS**.

## 3. Table 1: CNN accuracy (%), seed 42

| Dataset | Protocol | Recording acc. (pooled) | Fold mean ± sd | Macro-F1 | Chunk acc. | n test | Unseen-rāga recordings | Acc. on seen-rāga recordings |
|---|---|---|---|---|---|---|---|---|
| HMD | D: Recording-disjoint | 83.0 | 83.0 ± 5.1 | 82.9 | 51.5 | 300 | — | — |
| HMD | E: Album-grouped | 80.7 | 80.7 ± 4.8 | 79.6 | 48.4 | 300 | — | — |
| HMD | F: Artist-disjoint | 75.0 | 75.3 ± 8.3 | 73.7 | 48.7 | 300 | 0 | 75.0 |
| CMD | D: Recording-disjoint | 70.6 | 70.6 ± 3.4 | 70.2 | 40.9 | 480 | — | — |
| CMD | E: Album-grouped | 74.2 | 74.2 ± 5.4 | 73.9 | 41.8 | 480 | — | — |
| CMD | F: Artist-disjoint | 70.8 | 70.9 ± 6.7 | 69.9 | 41.0 | 480 | 0 | 70.8 |

Pooled over the five test folds; fold mean and sample sd over the five folds. Macro-F1 is averaged over the rāgas present in the test set (03's definition). Per-fold values in `summary.csv`.

## 4. Table 2: CNN versus TDMS on the same folds

| Dataset | Protocol | CNN acc. | TDMS MKL acc. (copied) | b (CNN only correct) | c (TDMS only correct) | p |
|---|---|---|---|---|---|---|
| HMD | D | 83.0 | 98.3 | 3 | 49 | 1.0e-11 |
| HMD | E | 80.7 | 96.0 | 4 | 50 | 3.8e-11 |
| HMD | F | 75.0 | 96.0 | 3 | 66 | 1.9e-16 |
| CMD | D | 70.6 | 86.9 | 23 | 101 | 7.5e-13 |
| CMD | E | 74.2 | 86.0 | 31 | 88 | 1.7e-07 |
| CMD | F | 70.8 | 85.4 | 31 | 101 | 7.6e-10 |

TDMS accuracy copied from `reference_results/tdms_<dataset>/summary.csv` (MKL, pooled). b, c and p use per-recording correctness joined on `mbid` with `reference_results/tdms_<dataset>/predictions.csv` (same protocol letter, variant MKL); all recordings matched. Exact binomial McNemar test, two-sided; seed 42. File: `paired_vs_tdms.csv`.

## 5. Table 3: Drops (points)

| Dataset | CNN D − E | CNN D − F | TDMS D − E (copied) | TDMS D − F (copied) | CNN McNemar p, D vs E | CNN McNemar p, D vs F |
|---|---|---|---|---|---|---|
| HMD | 2.3 | 8.0 | 2.3 | 2.3 | 0.401 (b 29, c 22) | 0.003 (b 42, c 18) |
| CMD | -3.5 | -0.2 | 0.8 | 1.5 | 0.122 (b 45, c 62) | 1.000 (b 58, c 59) |

Pooled recording accuracy differences, seed 42. TDMS drops computed from the pooled MKL accuracies copied from `reference_results/tdms_<dataset>/summary.csv`. b = correct under D only, c = correct under the other protocol only. Files: `drops.csv`, `mcnemar.csv`.

## 6. Contamination (copied from TDMS)

**Copied unchanged from `reference_results/tdms_<dataset>/contamination.csv`** (rows D, E, F). The folds are identical, but these percentages were computed against TDMS's reference set (the four non-test folds); the CNN trains on three of those four folds, so they are not recomputed for the CNN's training set.

| Dataset | Protocol | Same album (%) | Same artist (%) | n test |
|---|---|---|---|---|
| HMD | D | 63.0 | 91.0 | 300 |
| HMD | E | 0.0 | 82.7 | 300 |
| HMD | F | 0.0 | 0.0 | 300 |
| CMD | D | 85.6 | 95.2 | 480 |
| CMD | E | 0.0 | 85.4 | 480 |
| CMD | F | 0.0 | 0.0 | 480 |

Per-fold rows in `contamination_copied.csv`.

## 7. Extra seeds (HMD)

Decision rule: estimate = 2 × measured HMD seed-42 training time = 2 × 5297 s = 2.94 h, budget 6.0 h → **run**.

| Seed | D | E | F | D − E | D − F |
|---|---|---|---|---|---|
| 42 | 83.0 | 80.7 | 75.0 | 2.3 | 8.0 |
| 142 | 82.3 | 81.7 | 78.7 | 0.7 | 3.7 |
| 242 | 84.0 | 80.3 | 78.7 | 3.7 | 5.3 |

| Quantity | Mean ± sd over seeds |
|---|---|
| pooled rec_acc D (seeds 42 142 242) | 83.1 ± 0.8 |
| pooled rec_acc E (seeds 42 142 242) | 80.9 ± 0.7 |
| pooled rec_acc F (seeds 42 142 242) | 77.4 ± 2.1 |
| drop D-E (seeds 42 142 242) | 2.2 ± 1.5 |
| drop D-F (seeds 42 142 242) | 5.7 ± 2.2 |

Pooled recording accuracy (%) and drops (points); sd is the sample sd over the three seeds. Seed 42 stays the primary result in every other table. Files: `summary.csv`, `seeds_summary.csv`.

## 8. Notes

- The sanity gate passed: HMD D pooled recording accuracy 83.0% (threshold 70.0%).
- CNN recording accuracy is below TDMS MKL accuracy in all six dataset × protocol rows of Table 2; the largest paired McNemar p-value is 1.7e-07.
- HMD: the CNN's D − F drop is 8.0 points (McNemar p 0.003), against 2.3 for TDMS; over seeds 42 142 242 it is 5.7 ± 2.2 points.
- CMD: the CNN's D − E and D − F differences are -3.5 and -0.2 points (McNemar p 0.122 and 1.000).
- In protocol F no test recording has a rāga absent from its training folds (HMD 0, CMD 0), so the secondary accuracy equals the primary.
