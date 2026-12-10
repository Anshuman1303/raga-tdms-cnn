# TDMS-CNN and linear softmax on the TRF clips, song-disjoint S4 folds (thaat and rāga within thaat): results

## 1. Setup

- **Data:** the 1488 30 s clips (305 songs, 61 rāgas, 10 thaats) of the Majumder S4 re-evaluation and the TRF pitch control, in `experiments/trf-pitch-control/results/clips_index.csv` order. Per-clip TDMS surfaces reused unchanged from `experiments/trf-pitch-control/results/tdms_clips.npz` (key `<song_id>__clip<clip_id>`, 121 × 121 float64, already compressed with α 0.75, Gaussian-smoothed with σ 2 bins and L1-normalised; the 3 clips without a TDMS have no key). No TDMS was recomputed.
- **Folds:** S4 song rotation: test = songs with song_index k (k = 0…4), as in the TRF pitch control and Majumder S4. Validation = one training song per rāga (61 songs), drawn with a fixed generator per fold, the same for all models and seeds; training = the other training songs. Song-disjoint in every fold (asserted). Training / validation / test clips per fold: 898 / 299 / 291, 891 / 294 / 303, 889 / 299 / 300, 906 / 291 / 291, 887 / 298 / 303 (`inputs_info.json`, `splits.csv`).
- **Input:** bin 120 folded into bin 0 on both axes (120 × 120 torus), then sqrt(14400 · x). Mean input 0.60 (sd 0.80) over the 1485 clips with a TDMS.
- **Models and training:** copied unchanged from the CompMusic pilot (`experiments/tdms-cnn-pilot/results/`), with its selected settings and no tuning on TRF: TDMS-CNN (circular padding, 4 sin/cos coordinate channels, position-aware flattened head; Adam lr 1e-3, weight decay 1e-4, dropout 0.3; 350,122 parameters for 10 classes) and linear softmax on the standardised flattened input (Adam lr 1e-3, weight decay 1e-1; 144,010 parameters for 10 classes). Batch 128, ReduceLROnPlateau (patience 5, factor 0.5), early stopping on validation clip macro-F1 (patience 10, cap 100 epochs), best epoch restored, precise BatchNorm. Seeds 42, 142, 242 (PyTorch seeded with seed + fold).
- **Rāga within thaat:** as in the TRF pitch control (test clips compared only with reference clips of their true thaat): the true thaat is given and one model per thaat and fold is trained on that thaat's clips (4 to 10 rāgas; 59 to 149 training clips and 20 to 50 validation clips per model). 50 models per method and seed (10 thaats × 5 folds).
- **Metrics** (as the TRF pitch control): clip accuracy over all 1488 clips, clips without a TDMS counted incorrect; macro-F1 per fold over the classes in y_true and y_pred; song accuracy per fold by majority vote over the song's clips (ties: highest mean probability); rāga within thaat as the mean over the 10 thaats per fold, then over folds. Each seed's value is computed first; trained-model entries are the mean ± sd over the 3 seeds. Exact two-sided McNemar test on clips matched on (song_id, clip_id, fold, task), per seed.
- **Reference rows:** TDMS 1-NN MKL and MB from `experiments/trf-pitch-control/results/predictions_clips.csv` (protocol S), Majumder S4 from `experiments/majumder2025-reevaluation/results/predictions_clips.csv` (protocol S4), recomputed here with the same metric code and checked against their `summary.csv` files (largest difference 1.4e-14). Majority-class and chance baselines copied from `experiments/trf-pitch-control/results/summary.csv`.
- **Compute:** CPU only (Intel Core Ultra 9 275HX), one training process at a time, 4 threads; the shared GPU lock was not used (DEVIATIONS 5). Python 3.12.16, torch 2.11.0+cu128, numpy 2.4.3, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6 (`environment.txt`). Runs on 7–8 Dec 2026, 22:00 to 01:00.

## 2. Step 0: TDMS reproduction check

The TRF pitch-control 1-NN rule (reference = clips with a TDMS from the other song_index values, rāga task restricted to the true thaat, ties by `default_rng(42)` per task and variant, test clips in index order) applied to the stored distance matrices (`experiments/trf-pitch-control/cache/dist_<MKL|MB>.npy`) gives the same fold, prediction, nearest-neighbour song and clip, and correctness as `experiments/trf-pitch-control/results/predictions_clips.csv` (protocol S) for all 2976 rows of each variant (thaat 1488, rāga within thaat 1488). Thaat clip accuracy MKL 31.384409, MB 37.500000; rāga pooled MKL 34.005376, MB 37.903226. The reference distance functions on the stored surfaces reproduce 3000 random matrix entries per variant (largest relative difference 3.1e-16). File: `tdms_check.txt`. Training started only after this check passed.

## 3. Results

All accuracies in %. "Fold sd" is the sd over the 5 folds (for trained models, its mean over seeds). Trained models: mean ± sd over seeds 42, 142, 242. TDMS and Majumder S4 are single deterministic runs.

### Table 1. Thaat (10 classes), song-disjoint S4 folds

| Method | Clip acc., pooled | Clip acc., fold mean | Fold sd | Macro-F1 (fold mean) | Song acc. (fold mean) | Pooled clip acc. per seed (42 / 142 / 242) |
|---|---|---|---|---|---|---|
| TDMS-CNN | 43.6 ± 1.4 | 43.7 ± 1.4 | 4.1 | 42.0 ± 1.9 | 53.7 ± 0.5 | 42.2 / 43.8 / 45.0 |
| Linear softmax | 34.2 ± 1.3 | 34.2 ± 1.3 | 4.8 | 32.7 ± 1.1 | 41.9 ± 2.1 | 35.5 / 32.9 / 34.1 |
| TDMS 1-NN, MKL | 31.4 | 31.4 | 4.8 | 30.0 | 40.9 |  |
| TDMS 1-NN, MB | 37.5 | 37.5 | 4.0 | 36.4 | 49.5 |  |
| Majumder S4 | 14.0 | 14.0 | 2.8 | 11.2 | 13.5 |  |
| Majority class | – | 16.2 ± 0.3 (fold mean ± fold sd) | – | – | – | – |
| Uniform chance | 10.0 | 10.0 | – | – | – | – |

### Table 2. Rāga within thaat (true thaat given; mean over the 10 thaats per fold, then over folds)

| Method | Clip acc., mean over thaats (fold mean) | Fold sd | Macro-F1 | Song acc. | Clip acc. pooled over all thaats' models | Mean over thaats per seed (42 / 142 / 242) |
|---|---|---|---|---|---|---|
| TDMS-CNN | 31.7 ± 0.5 | 4.2 | 28.0 ± 0.6 | 34.8 ± 0.1 | 30.7 ± 0.4 | 31.2 / 32.2 / 31.7 |
| Linear softmax | 30.8 ± 0.9 | 5.3 | 27.9 ± 1.0 | 36.2 ± 1.6 | 30.2 ± 1.1 | 31.3 / 29.8 / 31.3 |
| TDMS 1-NN, MKL | 35.9 | 4.6 | 32.9 | 42.1 | 34.0 |  |
| TDMS 1-NN, MB | 39.5 | 5.1 | 36.1 | 43.5 | 37.9 |  |
| Majumder S4 | 19.3 | 2.5 | 15.8 | 19.3 | 18.9 |  |
| Majority class | 17.6 ± 0.9 (fold mean ± fold sd) | – | – | – | – | – |
| Uniform chance | 17.5 | – | – | – | – | – |

### Table 3. Rāga within thaat, per thaat (clip acc., fold mean; trained models: 3-seed mean ± sd)

| Thaat | Rāgas | TDMS-CNN | Linear softmax | TDMS 1-NN, MKL | TDMS 1-NN, MB | Majumder S4 | Chance | Majority |
|---|---|---|---|---|---|---|---|---|
| Asavari (thaat) | 5 | 48.1 ± 1.7 | 38.6 ± 1.6 | 51.0 | 53.5 | 30.0 | 20.0 | 23.2 |
| Bhairav (thaat) | 8 | 24.7 ± 1.3 | 28.3 ± 1.6 | 21.5 | 23.0 | 17.0 | 12.5 | 12.5 |
| Bhairavi (thaat) | 5 | 51.5 ± 4.5 | 45.9 ± 1.7 | 53.6 | 54.4 | 15.2 | 20.0 | 20.0 |
| Bilaval (thaat) | 7 | 27.4 ± 2.9 | 27.8 ± 2.0 | 31.1 | 33.4 | 19.0 | 14.3 | 13.2 |
| Kafi (thaat) | 10 | 24.7 ± 2.1 | 27.0 ± 3.2 | 27.3 | 32.7 | 15.7 | 10.0 | 10.4 |
| Kalyan (thaat) | 6 | 43.6 ± 3.4 | 38.2 ± 1.9 | 44.2 | 50.9 | 23.5 | 16.7 | 14.5 |
| Khamaj (thaat) | 5 | 30.1 ± 3.3 | 29.1 ± 3.3 | 35.2 | 41.6 | 13.6 | 20.0 | 20.0 |
| Marva (thaat) | 5 | 27.2 ± 4.9 | 22.7 ± 2.0 | 32.8 | 37.6 | 21.6 | 20.0 | 20.0 |
| Poorvi (thaat) | 6 | 20.9 ± 3.9 | 23.4 ± 3.8 | 24.3 | 33.7 | 15.4 | 16.7 | 17.2 |
| Todi (thaat) | 4 | 19.0 ± 2.6 | 26.7 ± 2.3 | 38.0 | 34.0 | 22.0 | 25.0 | 25.0 |

### Table 4. Paired exact McNemar tests (all 1488 clips matched)

| Method | Task | vs | Acc. (per seed) | Acc. vs | Diff., 3-seed mean | b / c per seed | p per seed |
|---|---|---|---|---|---|---|---|
| TDMS-CNN | thaat | TDMS MKL | 42.2 / 43.8 / 45.0 | 31.4 | +12.3 | 335/174, 340/156, 359/157 | 8.6e-13, 9.3e-17, 3.1e-19 |
| TDMS-CNN | thaat | TDMS MB | 42.2 / 43.8 / 45.0 | 37.5 | +6.1 | 272/202, 275/182, 300/189 | 0.002, 1.6e-05, 5.9e-07 |
| TDMS-CNN | thaat | Majumder S4 | 42.2 / 43.8 / 45.0 | 14.0 | +29.7 | 534/114, 547/104, 559/98 | 7.2e-66, 1.7e-73, 2.8e-79 |
| TDMS-CNN | thaat | Linear softmax | 42.2 / 43.8 / 45.0 | 35.5 / 32.9 / 34.1 | +9.5 | 245/145, 284/123, 295/134 | 4.7e-07, 9.2e-16, 5.4e-15 |
| TDMS-CNN | raga (pooled over thaats) | TDMS MKL | 30.3 / 31.1 / 30.8 | 34.0 | -3.3 | 184/239, 174/217, 179/227 | 0.009, 0.034, 0.020 |
| TDMS-CNN | raga (pooled over thaats) | TDMS MB | 30.3 / 31.1 / 30.8 | 37.9 | -7.2 | 156/269, 144/245, 147/253 | 4.7e-08, 3.4e-07, 1.3e-07 |
| TDMS-CNN | raga (pooled over thaats) | Majumder S4 | 30.3 / 31.1 / 30.8 | 18.9 | +11.9 | 348/178, 358/176, 356/179 | 1.1e-13, 2.6e-15, 1.6e-14 |
| TDMS-CNN | raga (pooled over thaats) | Linear softmax | 30.3 / 31.1 / 30.8 | 30.7 / 29.0 / 31.0 | +0.5 | 180/186, 182/151, 177/180 | 0.794, 0.100, 0.916 |
| Linear softmax | thaat | TDMS MKL | 35.5 / 32.9 / 34.1 | 31.4 | +2.8 | 296/235, 262/239, 291/250 | 0.009, 0.326, 0.085 |
| Linear softmax | thaat | TDMS MB | 35.5 / 32.9 / 34.1 | 37.5 | -3.3 | 248/278, 219/287, 232/282 | 0.206, 0.003, 0.031 |
| Linear softmax | thaat | Majumder S4 | 35.5 / 32.9 / 34.1 | 14.0 | +20.2 | 446/126, 405/123, 430/130 | 6.9e-43, 4e-36, 1.8e-38 |
| Linear softmax | raga (pooled over thaats) | TDMS MKL | 30.7 / 29.0 / 31.0 | 34.0 | -3.8 | 184/233, 168/242, 187/232 | 0.019, 0.0003, 0.031 |
| Linear softmax | raga (pooled over thaats) | TDMS MB | 30.7 / 29.0 / 31.0 | 37.9 | -7.7 | 170/277, 147/279, 172/275 | 4.7e-07, 1.6e-10, 1.3e-06 |
| Linear softmax | raga (pooled over thaats) | Majumder S4 | 30.7 / 29.0 / 31.0 | 18.9 | +11.4 | 351/175, 321/170, 349/169 | 1.3e-14, 8.9e-12, 1.9e-15 |

### Table 5. Training runs

| Method | Task | Models | Best epoch: median (min–max) | Epochs run: median (max) | Training time, total (min) |
|---|---|---|---|---|---|
| TDMS-CNN | thaat | 15 | 26 (10–39) | 36 (49) | 101.1 |
| TDMS-CNN | rāga within thaat | 150 | 12 (1–49) | 22 (59) | 70.0 |
| Linear softmax | thaat | 15 | 1 (1–17) | 11 (27) | 0.1 |
| Linear softmax | rāga within thaat | 150 | 4 (1–19) | 14 (29) | 0.1 |

Training time is the sum of the per-model `train_seconds` (`run_info.csv`). Wall-clock time of the 30 CNN unit processes: 2.93 h (`driver_events.jsonl`); the 30 linear units took about 5 s each.

## 4. Notes

- **Thaat.** With the CompMusic settings unchanged, the TDMS-CNN reaches 43.6 ± 1.4% pooled clip accuracy on unseen songs, 6.1 points above TDMS 1-NN MB (37.5%) and 12.3 above MKL (31.4%), with McNemar p ≤ 0.002 for each seed against MB. Averaged over seeds, it is above TDMS MB in every fold (by 9.0, 7.0, 1.0, 10.2 and 3.6 points for folds 0–4; `summary.csv`). Song accuracy is 53.7 ± 0.5% against 49.5% (MB) and 40.9% (MKL).
- **Linear softmax, thaat:** 34.2 ± 1.3%, between TDMS MKL and MB. Against MB it is lower in all three seeds (p 0.206, 0.003, 0.031). 8 of its 15 thaat models stopped with the epoch-1 weights restored (34 of 150 for the rāga models; CNN 0 of 15 and 7 of 150).
- **Rāga within thaat.** Both learned models are below TDMS: TDMS-CNN 31.7 ± 0.5% (mean over thaats), linear 30.8 ± 0.9%, against TDMS MKL 35.9% and MB 39.5%. Pooled over thaats the CNN is 3.3 points below MKL (p 0.009 to 0.034 over seeds) and 7.2 below MB (p ≤ 3.4e-07), and does not differ from the linear model (p 0.10 to 0.92). The per-thaat models have 59 to 149 training clips; the CNN is below chance for Todi (19.0% vs 25.0%) and near chance for Poorvi (20.9% vs 16.7%).
- **Majumder S4.** Both learned models are far above it in both tasks (thaat: CNN +29.7 points; rāga pooled: CNN +11.9 points; all p ≤ 1.1e-13 for the CNN).
- Across seeds the CNN's pooled thaat accuracy ranges from 42.2 to 45.0%; the fold sd (4.1) is larger than the seed sd (1.4).
- The learned models train on about 3 songs per rāga (one training song per rāga is held out for validation), while TDMS 1-NN uses all 4 training songs as reference (DEVIATIONS 2).

## 5. Files

- `summary.csv`: per method, seed, task (thaat, raga:<thaat>, raga:mean_over_thaats, raga:pooled) and fold (0–4, pooled, mean, sd): clip accuracy, macro-F1, song accuracy, n_test. Includes the recomputed TDMS MKL/MB and Majumder S4 rows.
- `summary_seeds.csv`: 3-seed mean and sd of each per-seed value; `raga_per_thaat.csv`: the rāga rows of it.
- `predictions_models.csv`: per-clip predictions of every trained model (method, seed, fold, task, true, pred, probability of the predicted class, correct; clips without a TDMS have pred NA).
- `mcnemar.csv`: every paired test, per seed. `baselines.csv`: majority-class and chance baselines (copied).
- `run_info.csv`: per model: device, sizes, parameters, best epoch, epochs run, validation macro-F1, test accuracy on clips with a TDMS, training time.
- `confusion_thaat_cnn_seed42.csv`: pooled thaat confusion matrix of the TDMS-CNN, seed 42.
- `thaat_fold_probabilities/<setting>/seed<s>/fold<k>.npz` and `fold<k>_metrics.json`: test and validation probabilities of the thaat models (TDMS-CNN `cnn_wd1e-4_do0.3` and linear softmax `lin_wd1e-1`, seeds 42, 142, 242, folds 0–4), copied from `work/runs/thaat/`. The bootstrap analysis (`experiments/tdms-cnn-bootstrap/`) recomputes the song votes, with the probability tie-break, from them.
- `tdms_check.txt`, `inputs_info.json`, `splits.csv` (role of every clip in every fold), `driver_events.jsonl`, `environment.txt`, `code/` (`common.py`, `s00_tdms_check.py`, `s01_prepare_inputs.py`, `train_unit.py`, `run_all.py`, `s02_stats.py`, `s03_tables.py`).
