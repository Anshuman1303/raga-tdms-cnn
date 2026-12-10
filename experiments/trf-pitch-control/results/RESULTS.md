# RESULTS: TDMS pitch-based control on the TRF clips of the Majumder S4 re-evaluation

All numbers below are read from files in `results/` by `code/s05_report.py`, except values labelled **Majumder S4**, which are copied from `reference_results/majumder/summary.csv`. Accuracies in %.

## 1. Setup

- Audio: `<TRF_WORK>/audio_src`, the 305 songs sampled by the Majumder run (`song_list.csv`).
- Songs: 305; clips: 1488 (expected 1488); all clips 30,000 ms: yes; songs whose full-clip count differs from `song_list.csv` `n_clips`: 0. Clips cut as in the Majumder `s02_images.py` (ffmpeg `-c:a pcm_s16le`, pydub slicing, short clips discarded); clip identity (`song_id`, `clip_id`).
- SHA-256 check: 305/305 source files match `song_list.csv`.
- Essentia 2.1-beta6-dev (pip wheel, WSL2). Full-song WAV loaded with `MonoLoader(sampleRate=44100)` (source WAV sample rates: 44100;48000 Hz; songs resampled: 97); `EqualLoudness` → `PredominantPitchMelodia(frameSize=2048, hopSize=196)`, other parameters default; `TonicIndianArtMusic` defaults on the full song (one tonic per song). Pitch cut per clip: frames 6750 per clip, [c·30, (c+1)·30) s.
- TDMS: `reference_code/tdms/tdms_common.py` unchanged; τ = 0.3 s = 68 frames (hop 0.004444 s), α = 0.75, σ = 2 bins, 10-cent octave-folded bins (surface 121x121), frames < 60 Hz dropped, L1 normalisation; distances MKL (`kld_symm`) and MB (`bhattacharya`). 1-NN.
- Reference code (SHA-256 in `environment.txt`): `tdms_common.py` 7986a418bb5d… (port of sankalpg/Library_PythonNew commit 076b521); `s02_images.py` 226ab8201477…; `splits.py` 3949218f985e….
- Seeds: 42 (`np.random.default_rng`, only used to break exact 1-NN distance ties, as in the reference `03_evaluate.py`). Nothing is trained or tuned. Versions: Python 3.12.16, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1; ffmpeg version n9.0.2-17-g2a571b6068-20260930 Copyright (c) 2000-2026 the FFmpeg developers.

## 2. Sanity statistics

| Per song (n = 305) | mean | sd | min | 5% | 25% | median | 75% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|
| Tonic (Hz) | 164.2 | 36.7 | 99.8 | 116.7 | 138.8 | 153.2 | 184.3 | 233.6 | 277.9 |
| Voiced fraction (%, pitch ≥ 60 Hz) | 72.6 | 5.7 | 54.4 | 63.5 | 69.2 | 72.6 | 76.2 | 80.8 | 93.3 |

Flagged songs (voiced fraction < 20% or tonic outside 80–400 Hz; **not excluded**): 0 (`sanity_flagged_songs.csv`).

Clips without a TDMS (no voiced pair after the 60 Hz cut): 3: t03r01s0 clip 0, t06r02s4 clip 1, t09r02s4 clip 0. They are counted as incorrect in all accuracies; accuracies without them are in `accuracy_excl_no_tdms.csv`.

## 3. Table 1: Thaat accuracy (%)

| Row | Clip accuracy (MKL) | Clip accuracy (MB) | Macro-F1 (MKL) | Balanced accuracy (MKL) | Song accuracy (MKL) |
|---|---|---|---|---|---|
| L (leave-one-clip-out) | 59.4 | 68.8 | 59.0 | 59.5 | 77.9 |
| S (mean ± sd, 5 folds) | 31.4 ± 4.8 | 37.5 ± 4.0 | 30.0 ± 4.0 | 30.6 ± 4.1 | 40.9 ± 4.5 |
| Uniform chance | 10.0 | 10.0 | – | 10.0 | 10.0 |
| Majority-class baseline (S, mean ± sd) | 16.2 ± 0.3 | 16.2 ± 0.3 | – | – | – |
| **Majumder S4** (copied; one CNN, no MKL/MB variant) | 14.0 ± 2.8 | 14.0 ± 2.8 | 11.2 ± 2.0 | 12.1 ± 2.1 | 13.5 ± 4.9 |

S pooled over folds (all 1488 clips): MKL 31.4 (467 correct), MB 37.5 (558 correct). Exact binomial test against 10% (one-sided, greater): MKL p = 6.26e-114, MB p = 2.43e-175 (`binomial_test.csv`). Per-fold values: `summary.csv`. Pooled confusion matrices (MKL): `confusion_thaat_L.csv`, `confusion_thaat_S.csv` (MB: `*_MB.csv`).

## 4. Table 2: Rāga-within-thaat accuracy (%) under S, per thaat

Test clips are compared only with reference clips of their true thaat. TDMS and majority baseline: mean ± sd over the 5 folds. Mean row: mean over the 10 thaats per fold, then mean ± sd over folds (as in the Majumder Table 2); chance in the mean row is the plain mean.

| Thaat | Rāgas | TDMS (MKL) | TDMS (MB) | **Majumder S4** test (copied) | Chance | Majority baseline |
|---|---|---|---|---|---|---|
| Asavari (thaat) | 5 | 51.0 ± 17.7 | 53.5 ± 16.3 | 30.0 ± 15.4 | 20.0 | 23.2 ± 4.0 |
| Bhairav (thaat) | 8 | 21.5 ± 8.4 | 23.0 ± 7.4 | 17.0 ± 6.9 | 12.5 | 12.5 ± 0.0 |
| Bhairavi (thaat) | 5 | 53.6 ± 13.7 | 54.4 ± 19.7 | 15.2 ± 10.0 | 20.0 | 20.0 ± 0.0 |
| Bilaval (thaat) | 7 | 31.1 ± 10.6 | 33.4 ± 11.2 | 19.0 ± 9.1 | 14.3 | 13.2 ± 2.3 |
| Kafi (thaat) | 10 | 27.3 ± 7.6 | 32.7 ± 8.8 | 15.7 ± 4.5 | 10.0 | 10.4 ± 0.3 |
| Kalyan (thaat) | 6 | 44.2 ± 10.4 | 50.9 ± 7.3 | 23.5 ± 9.5 | 16.7 | 14.5 ± 6.0 |
| Khamaj (thaat) | 5 | 35.2 ± 6.6 | 41.6 ± 14.0 | 13.6 ± 7.3 | 20.0 | 20.0 ± 0.0 |
| Marva (thaat) | 5 | 32.8 ± 14.3 | 37.6 ± 7.3 | 21.6 ± 6.1 | 20.0 | 20.0 ± 0.0 |
| Poorvi (thaat) | 6 | 24.3 ± 9.6 | 33.7 ± 11.2 | 15.4 ± 12.5 | 16.7 | 17.2 ± 1.1 |
| Todi (thaat) | 4 | 38.0 ± 20.8 | 34.0 ± 18.8 | 22.0 ± 10.4 | 25.0 | 25.0 ± 0.0 |
| **Mean** | | 35.9 ± 4.6 | 39.5 ± 5.1 | 19.3 ± 2.5 | 17.5 | 17.6 ± 0.9 |

## 5. Table 3: Paired comparison with Majumder S4 on common clips

Join on (`song_id`, `clip_id`, fold) and model (thaat, or the rāga model of the clip's thaat). b = TDMS correct and Majumder wrong; c = TDMS wrong and Majumder correct; exact McNemar test (two-sided).

| Task | Variant | Common clips | Unmatched (TDMS / Majumder) | TDMS acc. | **Majumder S4** acc. | b | c | p |
|---|---|---|---|---|---|---|---|---|
| thaat | MKL | 1488 | 0 / 0 | 31.4 | 14.0 | 404 | 145 | 2.9e-29 |
| raga (pooled over thaats) | MKL | 1488 | 0 / 0 | 34.0 | 18.9 | 381 | 156 | 9.75e-23 |
| thaat | MB | 1488 | 0 / 0 | 37.5 | 14.0 | 475 | 125 | 5.82e-49 |
| raga (pooled over thaats) | MB | 1488 | 0 / 0 | 37.9 | 18.9 | 439 | 156 | 4.13e-32 |

Per-thaat rāga rows: `paired_vs_majumder.csv`.

## 6. Leakage within L

| Task | Variant | Test clips | NN from the same song | % | Clip acc. when NN same song | when NN other song |
|---|---|---|---|---|---|---|
| thaat | MKL | 1485 | 598 | 40.3 | 100.0 | 32.2 |
| raga (pooled over thaats) | MKL | 1485 | 799 | 53.8 | 100.0 | 33.2 |
| thaat | MB | 1485 | 758 | 51.0 | 100.0 | 36.5 |
| raga (pooled over thaats) | MB | 1485 | 943 | 63.5 | 100.0 | 34.5 |

## 7. Label inventory

Full TRF listing (Kaggle file list saved by the Majumder run): 10 thaats, 61 rāga folders, 1103 files; files per rāga folder: min 5, median 15, max 42. Rāga folders per thaat: Asavari (thaat) 5, Bhairav (thaat) 8, Bhairavi (thaat) 5, Bilaval (thaat) 7, Kafi (thaat) 10, Kalyan (thaat) 6, Khamaj (thaat) 5, Marva (thaat) 5, Poorvi (thaat) 6, Todi (thaat) 4. Full table: `label_inventory.csv`.

Rāga folder names within the same thaat that share a word (lower-cased, punctuation removed): 18 pairs (`label_name_overlaps.csv`).

| Thaat | Rāga A | Rāga B | Shared word(s) |
|---|---|---|---|
| Bhairav (thaat) | Ahir Bhairav | Bhairav | bhairav |
| Bhairav (thaat) | Ahir Bhairav | Bhairav Bahar | bhairav |
| Bhairav (thaat) | Ahir Bhairav | Komal Bhairav | bhairav |
| Bhairav (thaat) | Ahir Bhairav | Nat Bhairav | bhairav |
| Bhairav (thaat) | Bhairav | Bhairav Bahar | bhairav |
| Bhairav (thaat) | Bhairav | Komal Bhairav | bhairav |
| Bhairav (thaat) | Bhairav | Nat Bhairav | bhairav |
| Bhairav (thaat) | Bhairav Bahar | Komal Bhairav | bhairav |
| Bhairav (thaat) | Bhairav Bahar | Nat Bhairav | bhairav |
| Bhairav (thaat) | Komal Bhairav | Nat Bhairav | bhairav |
| Bhairavi (thaat) | Bhupal Todi | Bilaskhani Todi | todi |
| Bilaval (thaat) | Alhaiya Bilaval | Bilaval | bilaval |
| Kafi (thaat) | Malhar | Megh Malhar | malhar |
| Kafi (thaat) | Megh | Megh Malhar | megh |
| Kalyan (thaat) | Yaman Kalyan | Yaman or Kalyan | kalyan yaman |
| Kalyan (thaat) | Yaman Kalyan | suddha kalyan | kalyan |
| Kalyan (thaat) | Yaman or Kalyan | suddha kalyan | kalyan |
| Todi (thaat) | Gujari Todi | Miyan Ki Todi orTodi or Darbari Todi | todi |

Exact-duplicate audio among the sampled files (SHA-256, as found by the Majumder run; `duplicates.csv`): `Kafi (thaat)/Malhar/1.mp3` (t04r06s1, song_index 1) = `Kafi (thaat)/Megh Malhar/1.mp3` (t04r08s1, song_index 1).

## 8. Notes

- Within L (thaat, MKL), test clips whose nearest neighbour is another clip of the same song were 100.0% correct; the others were 32.2% correct (S, MKL, pooled: 31.4%).
- On the 1488 common thaat clips (MKL), both methods were correct on 63 and both wrong on 876.
- 3 clips have no voiced pitch frame (≥ 60 Hz) and so no TDMS. 372 of 1101870 MB distances are +∞ (the ported `bhattacharya` has no ε; the two surfaces share no non-zero cell), involving 143 clips; no nearest neighbour is at an infinite distance. MKL distances are all finite.
- Tonics are single Essentia `TonicIndianArtMusic` estimates per song, without the per-artist majority vote or manual correction used for the CompMusic tonics; 0 songs fall outside 80–400 Hz. Songs with no full 30 s clip: 2 (they have no test clips; 303 songs have at least one clip).
- The duplicate pair above has the same song_index, so under S neither is ever in the other's reference set; under L their clips are in each other's reference set (both are labelled Kafi (thaat)).