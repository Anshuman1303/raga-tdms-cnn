# RESULTS: Majumder & Bhattacharya (2025) re-evaluated with song-disjoint splits

All numbers below are read from files in `results/` by `code/s07_summarize.py`, except values labelled **paper**, which are copied from the paper's Tables 3 and 4. Accuracies in %.

## 1. Setup

- Data: TRF, Kaggle `suryamajumder/thaat-and-raga-forest-trf-dataset`; sampled songs in `<TRF_WORK>/audio_src`. 305 songs (5 per raga, 61 ragas, 10 thaats), 1488 clips of 30 s. Songs with fewer than 5 full clips: 14.
- Authors' notebook: **found**: https://github.com/SuryaMajumder/Thaat_and_Raga_Identification (`Thaat_and_Raga_Identification.ipynb`, commit ad2dcbf). Its settings were used where available (see `DEVIATIONS.md`).
- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, 577.05; CPU Intel(R) Core(TM) Ultra 9 275HX; WSL2 (Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43).
- Seeds: 42 (Python, NumPy, TensorFlow via `tf.keras.utils.set_random_seed`) before every model; fp32.
- Versions: Python 3.12.16, TensorFlow 2.22.0, Keras 3.15.1, ffmpeg version n9.0.2-17-g2a571b6068-20260930 Copyright (c) 2000-2026 the FFmpeg developers (full list in `environment.txt`).
- Images, models and logs (not in `results/`): `<TRF_WORK>/images`, `<TRF_WORK>/models`, `<TRF_WORK>/logs`.

## 2. Reproduction gate (protocol O, thaat model)

- O thaat test clip accuracy: **98.1** (paper: 98.85). Threshold 95.0 → **PASS**.
- O test images that appeared in training at least once (any training epoch): **100.0%** (5 test batches of 32 from 1488 images; per-image list in `overlap_O.csv`).
- Raga models under O: test images seen in training, range 100.0–100.0% over the 10 thaats.

## 3. Validity checks (checks 1-2 on S4 rotation 0; check 3 on all S4 and S3 rotations; details in `checks.md`)

- Check 1 (label mapping): **PASS**
- Check 2 (positive control): **PASS**
- Check 3 (disjointness; exact duplicates): **PASS**; 1 exact-duplicate group(s) among the sampled files, 0 crossing a split.
- Bugs found and fixed: see `DEVIATIONS.md` section F.

## 4. Table 1: Thaat accuracy (%)

| Row | Train | Val | Test clip | Test macro-F1 | Test song | Chance |
|---|---|---|---|---|---|---|
| Paper (reported, Table 3) | – | – | 98.85 | – | – | 10.0 |
| O | 97.8 | 100.0 | 98.1 | 98.0 | 98.5 | 10.0 |
| S4 (mean ± sd, 5 folds) | 95.9 ± 4.6 | 71.1 ± 5.6 | 14.0 ± 2.8 | 11.2 ± 2.0 | 13.5 ± 4.9 | 10.0 |
| S3 (mean ± sd, 5 folds) | 43.7 ± 36.9 | 15.1 ± 3.2 | 14.6 ± 2.1 | 9.8 ± 4.5 | 15.2 ± 3.2 | 10.0 |

S3 trains on 3 songs per raga and S4 on 4 (S4's validation clips come from its training songs), so S3 has less training data by design. Pooled thaat confusion matrices: `confusion_thaat_S4.csv`, `confusion_thaat_S3.csv`.

## 5. Table 2: Raga accuracy (%) per thaat (test clip accuracy)

| Thaat | Paper (reported, Table 4) | O test | S4 test (mean ± sd) | S3 test (mean ± sd) | Ragas (chance %) |
|---|---|---|---|---|---|
| Asavari (thaat) | 98.44 | 96.9 | 30.0 ± 15.4 | 30.4 ± 12.1 | 5 (20.0) |
| Bhairav (thaat) | 99.22 | 75.0 | 17.0 ± 6.9 | 16.5 ± 8.9 | 8 (12.5) |
| Bhairavi (thaat) | 100.00 | 96.9 | 15.2 ± 10.0 | 12.0 ± 8.5 | 5 (20.0) |
| Bilaval (thaat) | 96.88 | 81.2 | 19.0 ± 9.1 | 15.7 ± 7.5 | 7 (14.3) |
| Kafi (thaat) | 97.92 | 84.4 | 15.7 ± 4.5 | 11.2 ± 4.8 | 10 (10.0) |
| Kalyan (thaat) | 96.88 | 96.9 | 23.5 ± 9.5 | 14.5 ± 6.8 | 6 (16.7) |
| Khamaj (thaat) | 94.79 | 96.9 | 13.6 ± 7.3 | 15.2 ± 11.1 | 5 (20.0) |
| Marva (thaat) | 98.96 | 100.0 | 21.6 ± 6.1 | 15.2 ± 9.5 | 5 (20.0) |
| Poorvi (thaat) | 93.75 | 87.5 | 15.4 ± 12.5 | 6.9 ± 5.3 | 6 (16.7) |
| Todi (thaat) | 100.00 | 90.6 | 22.0 ± 10.4 | 15.0 ± 12.7 | 4 (25.0) |
| **Mean** | 97.68 | 90.6 | 19.3 ± 2.5 | 15.3 ± 3.9 | mean chance 17.5 |

Mean row: paper and O are plain means over the 10 thaats; for S4/S3, the mean over thaats is taken per fold, then mean ± sd over the 5 folds.

## 6. Table 3: Per-fold thaat test clip accuracy (%)

| Protocol | k=0 | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| S4 | 11.7 | 16.5 | 17.3 | 12.7 | 11.6 |
| S3 | 16.2 | 10.9 | 15.3 | 15.1 | 15.5 |

## 7. Artist metadata

No performer/artist can be read directly from folder names, file names, metadata files or embedded tags of the sampled files. Artist-disjoint split: **not possible: no artist metadata.**
Details: `trf_artist_check.md`.

## 8. Notes

- S4 and S3 are song-disjoint. Each TRF file is one recording, so they are also recording-disjoint. Exact duplicates were checked by SHA-256 (1 group(s), 0 crossing a split); near-duplicate recordings (e.g. the same performance re-encoded as a different file) cannot be detected by this check.
- S4 thaat validation accuracy 71.1 ± 5.6 vs test clip accuracy 14.0 ± 2.8: S4 validation clips are clips of the training songs, test clips are of held-out songs.
- Ragas with no test clips in a fold (all songs of that song_index shorter than 30 s; same folds in S4 and S3): Darbari in fold 0; Darbari in fold 3. Those ragas still count as classes in the model.
- Restored (best) epoch over all 110 S4/S3 models: 6-39 (median 9), with a maximum of 60 epochs (notebook); the paper's Table 1 lists 20 epochs (**paper**).
- S3 thaat model per fold (k=0..4): restored epoch 24, 8, 6, 18, 11; train accuracy 90.7, 11.4, 12.0, 75.2, 29.1; val accuracy 17.5, 10.0, 14.4, 15.8, 17.9. S3 validation clips are of a held-out song.
