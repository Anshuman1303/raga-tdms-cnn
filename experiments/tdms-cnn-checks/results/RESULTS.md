# TDMS-CNN follow-up checks: (1) 2-D surface versus 1-D pitch distribution, (2) robustness to tonic errors

Follow-up to `experiments/tdms-cnn-pilot/results/` and `experiments/tdms-cnn-robustness/results/`. Same clips (HMD 13779 clips, 300 recordings, 30 rāgas; CMD 14631 clips, 480 recordings, 40 rāgas; 30 s each), folds and training recipe. Protocols: D = recording-disjoint, E = album-grouped, F = artist-disjoint (test fold k, validation fold (k + 1) % 5, training the other three; disjointness asserted for every fold). Clip accuracy counts clips without a TDMS (HMD 6, CMD 39) as incorrect. McNemar tests are exact and two-sided on all clips. Mean ± sd is over seeds 42, 142 and 242 (sample sd). Chance level is 3.3% (HMD, 30 rāgas) and 2.5% (CMD, 40 rāgas). Choices not fixed in advance are in `DEVIATIONS.md`. Code is in `code/`.

## Main findings

### Check 1: does the 2-D surface matter?

1. **Yes.** Every 1-D model is below the full TDMS-CNN in every dataset, protocol and seed. The largest McNemar p-value over all 1-D models, protocols and seeds is 2.0e-24 (`check1_diff_vs_full_cnn.csv`). The best 1-D model is the 1-D CNN (h3) on the marginal of the same surface:
   - HMD: 77.1 ± 0.1 against 81.6 ± 0.1 under D (−4.5 ± 0.0 points), −4.6 ± 0.5 under E and −3.7 ± 0.4 under F.
   - CMD: 55.7 ± 0.2 against 66.7 ± 0.1 under D (−11.1 ± 0.1 points), −11.4 ± 0.6 under E and −11.4 ± 0.4 under F.
2. **The 1-D distribution still carries much of the gain over TDMS 1-NN.** h3 on the marginal is above TDMS 1-NN MB by +11.9 ± 0.1 points on HMD D (the full TDMS-CNN: +16.4 ± 0.1, `experiments/tdms-cnn-robustness/results/`) and by +6.3 ± 0.2 points on CMD D (full TDMS-CNN: +17.3 ± 0.1). On HMD, h3 (77.1 ± 0.1) is above the 2-D linear softmax (76.3 ± 0.0); on CMD it is below it (55.7 ± 0.2 against 59.1 ± 0.0).
3. **Order of the 1-D models:** linear < MLP < 1-D CNN on HMD (D: 73.0 ± 0.2, 74.7 ± 0.3, 77.1 ± 0.1). On CMD the MLP and the 1-D CNN are close (D: 54.9 ± 0.1 and 55.7 ± 0.2; the linear model 50.9 ± 0.2).
4. **Marginal versus pitch histogram:** the pitch histogram computed from the pitch track gives results close to the marginal of the surface. h3 on the histogram: HMD D 76.3 ± 0.3, CMD D 54.8 ± 0.2. Its gaps to the full TDMS-CNN are −5.3 ± 0.3 (HMD D) and −12.0 ± 0.3 (CMD D).
5. **1-NN on the 1-D distribution** (Bhattacharyya, no training) is below TDMS 1-NN MB on the 2-D surface: marginal HMD D 63.1 against 65.2 (−2.1 points, p = 2.0e-07) and CMD D 43.1 against 49.4 (−6.3, p = 4.0e-54). The histogram is lower again (HMD D 59.2, CMD D 40.5).
6. **Recording vote accuracy** (majority over 30 s clips): full TDMS-CNN HMD D 98.3 ± 0.3 and CMD D 92.2 ± 1.2; h3 on the marginal 96.4 ± 0.8 and 78.7 ± 0.8.

### Check 2: tonic errors

7. **Retraining with weight saving reproduces the original run.** Pooled clip accuracy of the retrained seed-42 model: HMD 81.54 against the original 81.68 (−0.14 points), CMD 66.86 against 66.68 (+0.18). McNemar retrained vs original: p = 0.581 (HMD) and 0.533 (CMD). Shift s = 0 reproduces each fold's stored test probabilities exactly (largest absolute difference 0). For TDMS 1-NN, s = 0 reproduces the stored predictions, nearest neighbours and correctness for every clip (MKL and MB, both datasets).
8. **All three methods lose accuracy quickly and at a similar rate.** Change in clip accuracy against s = 0 (points; shift +s / −s):

   | Shift | HMD TDMS-CNN | HMD TDMS MB | HMD TDMS MKL | CMD TDMS-CNN | CMD TDMS MB | CMD TDMS MKL |
   |---|---|---|---|---|---|---|
   | ±1 bin (10 cents) | −1.1 / −1.1 | −2.0 / −1.3 | −1.8 / −1.0 | −1.3 / −1.4 | −2.4 / −1.4 | −1.3 / −1.0 |
   | ±2 bins | −5.5 / −5.3 | −7.5 / −6.1 | −6.0 / −4.9 | −6.3 / −6.4 | −7.6 / −6.0 | −5.2 / −4.7 |
   | ±3 bins | −14.0 / −14.2 | −16.5 / −14.7 | −13.7 / −12.1 | −14.8 / −14.7 | −15.3 / −12.7 | −11.4 / −9.7 |
   | ±5 bins (half a semitone) | −47.7 / −48.5 | −39.6 / −38.7 | −34.2 / −32.6 | −40.2 / −38.3 | −32.1 / −29.6 | −26.4 / −23.2 |

   As a fraction of its own s = 0 accuracy, the TDMS-CNN keeps 98.6 / 98.7% at ±1 bin on HMD (TDMS MB 97.0 / 98.1%) and 41.5 / 40.5% at ±5 bins (TDMS MB 39.4 / 40.7%, `check2_shift_curves.csv`). The CNN's higher accuracy therefore persists in absolute terms for |s| ≤ 5. At ±5 bins it is HMD 33.9 / 33.0% against TDMS MB 25.7 / 26.6%, and CMD 26.7 / 28.5% against 17.3 / 19.8%. The CNN is not more robust to tonic errors than TDMS 1-NN.
9. **A shift of a semitone or more, or Ma or Pa taken as the tonic, destroys every method.** For s = ±10, ±20, +50 (Pa as tonic) and +70 (Ma as tonic), clip accuracy is at most 7.9% for every method and dataset. Recording vote accuracy is at most 6.3%. At ±10 bins the TDMS-CNN gives 1.4 / 1.5% on HMD, below the chance level of 3.3%. Pa as tonic: TDMS-CNN 7.5% (HMD) and 6.0% (CMD). Ma as tonic: 7.9% and 7.0%.
10. **Unfold convention (TDMS 1-NN only).** Folding and unfolding the test surfaces without a roll (diagnostic shift "0u") changes TDMS 1-NN clip accuracy by at most 0.2 points (HMD MB 0.0, HMD MKL +0.2, CMD MB +0.2, CMD MKL −0.1). The shifted TDMS results are therefore not driven by the equal split of the Sa bin.

## Compute

- GPU (NVIDIA GeForce RTX 5070 Laptop GPU): 232 fold or evaluation processes, 1.95 h of wall-clock time in the processes, 0 failed, 0 retries (`work/driver_events.jsonl` in the experiment folder). Training time from `run_info.csv`: check 2 retraining 10 folds, 0.72 h; h3 1-D CNN 220 folds, 0.87 h. The maximum logged GPU temperature was 71 °C. There were no temperature pauses (`paused_seconds` 0 in every fold).
- CPU: h1 and h2, 480 folds on 2 threads, 0.48 h of training time (linear 0.08 h, MLP 0.40 h). TDMS 1-NN under shifts: 4 BLAS threads, 1.11 h (HMD MKL 1340 s, MB 614 s; CMD MKL 1338 s, MB 698 s; `check2_tdms_<ds>_check.json`).
- Runs: 8 Dec 2026, 16:20 to 18:30. The GPU lock (`experiments/gpu.lock`, owner `checks`) was taken for every GPU process, and no other job used the GPU during the runs.

## Files

| File | Content |
|---|---|
| `check1_summary_per_seed.csv` | Clip accuracy, macro-F1, vote accuracy, accuracy over clips with a TDMS; pooled and per fold; every method, protocol and seed (with the full TDMS-CNN reference rows) |
| `check1_mean_sd.csv` | Mean ± sd over seeds |
| `check1_mcnemar.csv` | McNemar per seed: each 1-D method against the full TDMS-CNN (same seed), TDMS 1-NN MB and TDMS 1-NN MKL |
| `check1_diff_vs_full_cnn.csv` | Difference to the full TDMS-CNN, per seed and mean ± sd, with per-seed p-values |
| `check1_selection.csv` | Setting grids and validation scores (protocol D, seed 42) |
| `check1_predictions_clips.csv.gz` | Per-clip predictions of the 1-D learned models (selected settings) |
| `nn1d_predictions.csv.gz` | Per-clip predictions of the 1-NN on the 1-D distributions (copy of `work/nn1d_predictions.csv.gz`; read by the bootstrap analysis) |
| `check2_retrain_vs_original.csv` | Retrained seed-42 TDMS-CNN against the original seed-42 run, pooled and per fold |
| `check2_shift_curves.csv`, `check2_shift_curves.png` | Clip and vote accuracy against shift, absolute, minus s = 0 and relative to s = 0 |
| `check2_predictions_clips.csv.gz` | Per-clip predictions under every shift (TDMS-CNN, TDMS 1-NN MKL and MB) |
| `check2_cnn_<ds>_s0_check.json`, `check2_tdms_<ds>_check.json` | s = 0 reproduction checks; TDMS matrix-vs-ported differences, tolerances, shortlist sizes and ties per shift |
| `run_info.csv` | Every fold run (grid and final): settings, parameters, best epoch, validation F1, time |
| `environment.txt`, `code/` | Software versions and the scripts used |

## Table 1. Check 1: clip accuracy, macro-F1 and recording vote accuracy (%)

Source: `check1_mean_sd.csv`, `check1_summary_per_seed.csv`. Reference rows: TDMS 1-NN from `experiments/tdms-cnn-pilot/results/summary.csv`; 2-D linear softmax from `experiments/tdms-cnn-robustness/results/seeds_mean_sd.csv`; full TDMS-CNN recomputed from the stored runs and asserted equal to `experiments/tdms-cnn-robustness/results/summary_per_seed.csv`. 1-D inputs: TDMS marginal = 120-bin marginal of the clip's folded TDMS surface; pitch histogram = 120-bin histogram from the clip's pitch track.

| Dataset | Protocol | Input | Method | Clip acc. per seed (42 / 142 / 242) | Clip acc. mean ± sd | Macro-F1 mean ± sd | Vote acc. mean ± sd |
|---|---|---|---|---|---|---|---|
| HMD | D | 2-D TDMS | TDMS 1-NN, MKL (reference) | deterministic | 59.6 | 58.7 | 96.3 |
| HMD | D | 2-D TDMS | TDMS 1-NN, MB (reference) | deterministic | 65.2 | 64.2 | 96.3 |
| HMD | D | 2-D TDMS | Linear softmax (reference) | 76.2 / 76.3 / 76.3 | 76.3 ± 0.0 | 75.5 ± 0.1 | 97.1 ± 0.5 |
| HMD | D | 2-D TDMS | **Full TDMS-CNN** (reference) | 81.7 / 81.7 / 81.5 | 81.6 ± 0.1 | 81.0 ± 0.1 | 98.3 ± 0.3 |
| HMD | D | 1-D TDMS marginal | h1 linear softmax | 73.0 / 72.7 / 73.2 | 73.0 ± 0.2 | 71.5 ± 0.2 | 94.3 ± 0.3 |
| HMD | D | 1-D TDMS marginal | h2 MLP | 74.6 / 75.1 / 74.5 | 74.7 ± 0.3 | 73.5 ± 0.4 | 94.3 ± 0.0 |
| HMD | D | 1-D TDMS marginal | h3 1-D CNN | 77.2 / 77.2 / 76.9 | 77.1 ± 0.1 | 76.1 ± 0.1 | 96.4 ± 0.8 |
| HMD | D | 1-D TDMS marginal | 1-NN, Bhattacharyya (MB) | deterministic | 63.1 | 61.8 | 96.3 |
| HMD | D | 1-D pitch histogram | h1 linear softmax | 71.9 / 71.4 / 71.9 | 71.7 ± 0.3 | 70.2 ± 0.3 | 94.6 ± 0.7 |
| HMD | D | 1-D pitch histogram | h2 MLP | 75.9 / 75.4 / 75.6 | 75.6 ± 0.2 | 74.3 ± 0.2 | 94.8 ± 1.0 |
| HMD | D | 1-D pitch histogram | h3 1-D CNN | 76.7 / 76.1 / 76.1 | 76.3 ± 0.3 | 75.2 ± 0.4 | 96.4 ± 0.7 |
| HMD | D | 1-D pitch histogram | 1-NN, Bhattacharyya (MB) | deterministic | 59.2 | 57.8 | 94.3 |
| HMD | E | 2-D TDMS | TDMS 1-NN, MKL (reference) | deterministic | 58.7 | 57.5 | 92.7 |
| HMD | E | 2-D TDMS | TDMS 1-NN, MB (reference) | deterministic | 64.1 | 62.7 | 94.3 |
| HMD | E | 2-D TDMS | Linear softmax (reference) | 74.8 / 75.0 / 75.7 | 75.1 ± 0.5 | 73.7 ± 0.5 | 96.6 ± 0.5 |
| HMD | E | 2-D TDMS | **Full TDMS-CNN** (reference) | 80.9 / 80.2 / 80.4 | 80.5 ± 0.3 | 79.4 ± 0.3 | 97.1 ± 1.0 |
| HMD | E | 1-D TDMS marginal | h1 linear softmax | 72.3 / 72.2 / 72.0 | 72.2 ± 0.2 | 70.2 ± 0.2 | 92.6 ± 0.5 |
| HMD | E | 1-D TDMS marginal | h2 MLP | 74.4 / 74.6 / 74.6 | 74.5 ± 0.1 | 73.0 ± 0.2 | 94.2 ± 1.1 |
| HMD | E | 1-D TDMS marginal | h3 1-D CNN | 75.6 / 75.9 / 76.0 | 75.8 ± 0.2 | 74.5 ± 0.2 | 95.2 ± 0.7 |
| HMD | E | 1-D TDMS marginal | 1-NN, Bhattacharyya (MB) | deterministic | 62.4 | 60.9 | 93.3 |
| HMD | E | 1-D pitch histogram | h1 linear softmax | 70.8 / 70.5 / 70.5 | 70.6 ± 0.1 | 68.5 ± 0.2 | 91.7 ± 0.6 |
| HMD | E | 1-D pitch histogram | h2 MLP | 73.7 / 74.3 / 74.8 | 74.3 ± 0.6 | 72.5 ± 0.6 | 92.9 ± 0.8 |
| HMD | E | 1-D pitch histogram | h3 1-D CNN | 75.2 / 75.4 / 74.9 | 75.1 ± 0.3 | 73.5 ± 0.2 | 94.1 ± 0.5 |
| HMD | E | 1-D pitch histogram | 1-NN, Bhattacharyya (MB) | deterministic | 57.8 | 56.0 | 91.0 |
| HMD | F | 2-D TDMS | TDMS 1-NN, MKL (reference) | deterministic | 55.4 | 53.6 | 91.7 |
| HMD | F | 2-D TDMS | TDMS 1-NN, MB (reference) | deterministic | 61.2 | 59.2 | 92.0 |
| HMD | F | 2-D TDMS | Linear softmax (reference) | 73.1 / 73.7 / 73.4 | 73.4 ± 0.3 | 71.8 ± 0.2 | 94.4 ± 0.5 |
| HMD | F | 2-D TDMS | **Full TDMS-CNN** (reference) | 79.7 / 79.0 / 78.5 | 79.0 ± 0.6 | 77.8 ± 0.7 | 96.6 ± 0.5 |
| HMD | F | 1-D TDMS marginal | h1 linear softmax | 71.5 / 71.2 / 71.4 | 71.4 ± 0.2 | 69.2 ± 0.2 | 91.6 ± 0.2 |
| HMD | F | 1-D TDMS marginal | h2 MLP | 73.9 / 73.7 / 73.7 | 73.8 ± 0.1 | 72.2 ± 0.2 | 93.6 ± 1.0 |
| HMD | F | 1-D TDMS marginal | h3 1-D CNN | 75.5 / 75.4 / 75.1 | 75.3 ± 0.2 | 73.7 ± 0.3 | 94.3 ± 1.0 |
| HMD | F | 1-D TDMS marginal | 1-NN, Bhattacharyya (MB) | deterministic | 60.6 | 58.6 | 92.3 |
| HMD | F | 1-D pitch histogram | h1 linear softmax | 69.5 / 69.7 / 69.3 | 69.5 ± 0.2 | 67.2 ± 0.2 | 90.0 ± 1.0 |
| HMD | F | 1-D pitch histogram | h2 MLP | 72.7 / 73.5 / 73.5 | 73.2 ± 0.5 | 71.4 ± 0.5 | 91.9 ± 1.5 |
| HMD | F | 1-D pitch histogram | h3 1-D CNN | 74.5 / 73.9 / 74.2 | 74.2 ± 0.3 | 72.5 ± 0.3 | 92.6 ± 1.0 |
| HMD | F | 1-D pitch histogram | 1-NN, Bhattacharyya (MB) | deterministic | 55.5 | 53.3 | 88.0 |
| CMD | D | 2-D TDMS | TDMS 1-NN, MKL (reference) | deterministic | 44.8 | 42.9 | 78.5 |
| CMD | D | 2-D TDMS | TDMS 1-NN, MB (reference) | deterministic | 49.4 | 48.3 | 82.1 |
| CMD | D | 2-D TDMS | Linear softmax (reference) | 59.1 / 59.1 / 59.0 | 59.1 ± 0.0 | 58.6 ± 0.0 | 89.0 ± 0.3 |
| CMD | D | 2-D TDMS | **Full TDMS-CNN** (reference) | 66.7 / 66.6 / 66.9 | 66.7 ± 0.1 | 66.5 ± 0.2 | 92.2 ± 1.2 |
| CMD | D | 1-D TDMS marginal | h1 linear softmax | 50.9 / 50.8 / 51.1 | 50.9 ± 0.2 | 48.7 ± 0.3 | 72.7 ± 1.0 |
| CMD | D | 1-D TDMS marginal | h2 MLP | 54.8 / 54.9 / 54.9 | 54.9 ± 0.1 | 53.1 ± 0.2 | 77.5 ± 0.8 |
| CMD | D | 1-D TDMS marginal | h3 1-D CNN | 55.5 / 55.7 / 55.8 | 55.7 ± 0.2 | 54.5 ± 0.2 | 78.7 ± 0.8 |
| CMD | D | 1-D TDMS marginal | 1-NN, Bhattacharyya (MB) | deterministic | 43.1 | 41.9 | 74.8 |
| CMD | D | 1-D pitch histogram | h1 linear softmax | 49.6 / 49.5 / 49.4 | 49.5 ± 0.1 | 47.5 ± 0.2 | 72.8 ± 0.7 |
| CMD | D | 1-D pitch histogram | h2 MLP | 54.5 / 54.8 / 54.4 | 54.6 ± 0.2 | 53.2 ± 0.4 | 78.3 ± 1.0 |
| CMD | D | 1-D pitch histogram | h3 1-D CNN | 55.0 / 54.7 / 54.6 | 54.8 ± 0.2 | 53.5 ± 0.2 | 77.6 ± 1.4 |
| CMD | D | 1-D pitch histogram | 1-NN, Bhattacharyya (MB) | deterministic | 40.5 | 39.8 | 75.0 |
| CMD | E | 2-D TDMS | TDMS 1-NN, MKL (reference) | deterministic | 44.6 | 42.7 | 79.0 |
| CMD | E | 2-D TDMS | TDMS 1-NN, MB (reference) | deterministic | 49.4 | 48.2 | 81.9 |
| CMD | E | 2-D TDMS | Linear softmax (reference) | 58.9 / 58.8 / 58.7 | 58.8 ± 0.1 | 58.3 ± 0.3 | 89.9 ± 0.6 |
| CMD | E | 2-D TDMS | **Full TDMS-CNN** (reference) | 67.1 / 66.9 / 66.6 | 66.8 ± 0.2 | 66.8 ± 0.3 | 92.6 ± 0.5 |
| CMD | E | 1-D TDMS marginal | h1 linear softmax | 50.4 / 50.3 / 50.6 | 50.5 ± 0.1 | 47.5 ± 0.1 | 70.8 ± 0.4 |
| CMD | E | 1-D TDMS marginal | h2 MLP | 55.4 / 54.7 / 54.9 | 55.0 ± 0.4 | 53.4 ± 0.3 | 78.1 ± 0.7 |
| CMD | E | 1-D TDMS marginal | h3 1-D CNN | 55.7 / 54.9 / 55.8 | 55.4 ± 0.5 | 54.2 ± 0.3 | 78.8 ± 0.6 |
| CMD | E | 1-D TDMS marginal | 1-NN, Bhattacharyya (MB) | deterministic | 43.3 | 42.4 | 76.5 |
| CMD | E | 1-D pitch histogram | h1 linear softmax | 49.2 / 49.3 / 49.4 | 49.3 ± 0.1 | 47.1 ± 0.1 | 71.7 ± 0.2 |
| CMD | E | 1-D pitch histogram | h2 MLP | 55.2 / 54.6 / 54.8 | 54.9 ± 0.3 | 53.4 ± 0.5 | 77.8 ± 0.3 |
| CMD | E | 1-D pitch histogram | h3 1-D CNN | 55.1 / 54.9 / 54.7 | 54.9 ± 0.2 | 53.7 ± 0.3 | 78.7 ± 1.2 |
| CMD | E | 1-D pitch histogram | 1-NN, Bhattacharyya (MB) | deterministic | 41.1 | 40.2 | 72.5 |
| CMD | F | 2-D TDMS | TDMS 1-NN, MKL (reference) | deterministic | 44.2 | 42.1 | 77.5 |
| CMD | F | 2-D TDMS | TDMS 1-NN, MB (reference) | deterministic | 48.9 | 47.3 | 79.4 |
| CMD | F | 2-D TDMS | Linear softmax (reference) | 58.8 / 58.8 / 58.3 | 58.6 ± 0.3 | 57.6 ± 0.3 | 89.0 ± 0.6 |
| CMD | F | 2-D TDMS | **Full TDMS-CNN** (reference) | 66.2 / 66.5 / 65.8 | 66.1 ± 0.4 | 65.7 ± 0.4 | 91.2 ± 0.8 |
| CMD | F | 1-D TDMS marginal | h1 linear softmax | 50.4 / 50.4 / 50.4 | 50.4 ± 0.0 | 47.8 ± 0.2 | 70.6 ± 0.4 |
| CMD | F | 1-D TDMS marginal | h2 MLP | 54.9 / 54.4 / 54.6 | 54.6 ± 0.3 | 52.6 ± 0.5 | 76.6 ± 0.2 |
| CMD | F | 1-D TDMS marginal | h3 1-D CNN | 54.5 / 54.9 / 54.8 | 54.7 ± 0.2 | 53.3 ± 0.2 | 77.0 ± 1.2 |
| CMD | F | 1-D TDMS marginal | 1-NN, Bhattacharyya (MB) | deterministic | 42.8 | 41.4 | 73.5 |
| CMD | F | 1-D pitch histogram | h1 linear softmax | 49.8 / 49.8 / 49.6 | 49.7 ± 0.1 | 47.6 ± 0.1 | 71.7 ± 0.3 |
| CMD | F | 1-D pitch histogram | h2 MLP | 54.1 / 54.5 / 54.3 | 54.3 ± 0.2 | 52.8 ± 0.0 | 75.6 ± 0.4 |
| CMD | F | 1-D pitch histogram | h3 1-D CNN | 54.6 / 55.1 / 54.8 | 54.9 ± 0.3 | 53.5 ± 0.4 | 77.4 ± 0.5 |
| CMD | F | 1-D pitch histogram | 1-NN, Bhattacharyya (MB) | deterministic | 40.5 | 39.3 | 70.4 |

## Table 2. Check 1: difference to the full TDMS-CNN (points; b / c, exact McNemar p)

b = clips correct for the 1-D method only, c = correct for the full TDMS-CNN only. Learned models are paired with the TDMS-CNN of the same seed; the deterministic 1-NN is paired with each seed. Source: `check1_mcnemar.csv`, `check1_diff_vs_full_cnn.csv`.

| Dataset | Protocol | Input | Method | Seed 42: diff. (b / c, p) | Seed 142: diff. (b / c, p) | Seed 242: diff. (b / c, p) | Diff. mean ± sd |
|---|---|---|---|---|---|---|---|
| HMD | D | TDMS marginal | h1 linear softmax | -8.7 (624 / 1823, 3.2e-135) | -9.0 (610 / 1850, 3.9e-144) | -8.3 (646 / 1796, 2.4e-124) | -8.7 ± 0.3 |
| HMD | D | TDMS marginal | h2 MLP | -7.1 (630 / 1607, 8.6e-98) | -6.7 (613 / 1532, 3.0e-90) | -7.0 (650 / 1611, 1.6e-93) | -6.9 ± 0.2 |
| HMD | D | TDMS marginal | h3 1-D CNN | -4.5 (731 / 1352, 1.2e-42) | -4.5 (692 / 1317, 9.2e-45) | -4.6 (732 / 1361, 1.6e-43) | -4.5 ± 0.0 |
| HMD | D | TDMS marginal | 1-NN, Bhattacharyya (MB) | -18.6 (621 / 3181, < 1e-300) | -18.6 (600 / 3168, < 1e-300) | -18.4 (630 / 3166, < 1e-300) | -18.5 ± 0.1 |
| HMD | D | pitch histogram | h1 linear softmax | -9.8 (630 / 1981, 2.0e-161) | -10.4 (617 / 2045, 2.0e-177) | -9.6 (649 / 1971, 1.0e-153) | -9.9 ± 0.4 |
| HMD | D | pitch histogram | h2 MLP | -5.8 (718 / 1519, 1.4e-65) | -6.3 (667 / 1540, 5.5e-79) | -5.9 (705 / 1524, 8.5e-69) | -6.0 ± 0.3 |
| HMD | D | pitch histogram | h3 1-D CNN | -5.0 (770 / 1461, 4.2e-49) | -5.6 (735 / 1508, 6.2e-61) | -5.4 (737 / 1478, 9.4e-57) | -5.3 ± 0.3 |
| HMD | D | pitch histogram | 1-NN, Bhattacharyya (MB) | -22.5 (632 / 3736, < 1e-300) | -22.6 (612 / 3724, < 1e-300) | -22.4 (649 / 3729, < 1e-300) | -22.5 ± 0.1 |
| HMD | E | TDMS marginal | h1 linear softmax | -8.5 (660 / 1837, 2.3e-127) | -8.0 (709 / 1815, 7.4e-111) | -8.4 (698 / 1856, 3.0e-120) | -8.3 ± 0.3 |
| HMD | E | TDMS marginal | h2 MLP | -6.5 (661 / 1557, 8.3e-83) | -5.6 (731 / 1498, 2.2e-60) | -5.8 (719 / 1519, 2.2e-65) | -6.0 ± 0.5 |
| HMD | E | TDMS marginal | h3 1-D CNN | -5.2 (711 / 1434, 7.8e-56) | -4.3 (775 / 1368, 6.5e-38) | -4.4 (767 / 1371, 2.2e-39) | -4.6 ± 0.5 |
| HMD | E | TDMS marginal | 1-NN, Bhattacharyya (MB) | -18.4 (618 / 3157, < 1e-300) | -17.8 (676 / 3122, < 1e-300) | -17.9 (673 / 3146, < 1e-300) | -18.0 ± 0.3 |
| HMD | E | pitch histogram | h1 linear softmax | -10.1 (681 / 2076, 1.3e-162) | -9.6 (713 / 2042, 3.4e-147) | -9.9 (709 / 2068, 8.1e-153) | -9.9 ± 0.2 |
| HMD | E | pitch histogram | h2 MLP | -7.2 (696 / 1686, 4.7e-94) | -5.8 (782 / 1588, 1.3e-62) | -5.6 (772 / 1545, 5.7e-59) | -6.2 ± 0.8 |
| HMD | E | pitch histogram | h3 1-D CNN | -5.7 (737 / 1525, 9.2e-63) | -4.8 (785 / 1450, 1.8e-45) | -5.5 (781 / 1543, 3.8e-57) | -5.4 ± 0.5 |
| HMD | E | pitch histogram | 1-NN, Bhattacharyya (MB) | -23.1 (607 / 3784, < 1e-300) | -22.4 (637 / 3721, < 1e-300) | -22.6 (648 / 3759, < 1e-300) | -22.7 ± 0.3 |
| HMD | F | TDMS marginal | h1 linear softmax | -8.2 (684 / 1810, 1.9e-116) | -7.8 (699 / 1772, 1.4e-106) | -7.1 (769 / 1750, 3.9e-87) | -7.7 ± 0.5 |
| HMD | F | TDMS marginal | h2 MLP | -5.8 (711 / 1507, 2.5e-65) | -5.2 (736 / 1458, 2.0e-54) | -4.8 (819 / 1479, 1.4e-43) | -5.3 ± 0.5 |
| HMD | F | TDMS marginal | h3 1-D CNN | -4.2 (816 / 1394, 5.2e-35) | -3.5 (827 / 1312, 7.8e-26) | -3.4 (835 / 1306, 2.0e-24) | -3.7 ± 0.4 |
| HMD | F | TDMS marginal | 1-NN, Bhattacharyya (MB) | -19.1 (656 / 3288, < 1e-300) | -18.4 (677 / 3206, < 1e-300) | -17.9 (698 / 3162, < 1e-300) | -18.4 ± 0.6 |
| HMD | F | pitch histogram | h1 linear softmax | -10.2 (692 / 2092, 4.4e-162) | -9.3 (725 / 2006, 9.9e-138) | -9.1 (765 / 2023, 8.1e-130) | -9.5 ± 0.6 |
| HMD | F | pitch histogram | h2 MLP | -7.0 (720 / 1689, 5.1e-89) | -5.4 (782 / 1530, 2.2e-55) | -4.9 (834 / 1515, 2.5e-45) | -5.8 ± 1.1 |
| HMD | F | pitch histogram | h3 1-D CNN | -5.2 (779 / 1501, 2.2e-52) | -5.1 (824 / 1522, 1.2e-47) | -4.2 (824 / 1407, 2.9e-35) | -4.8 ± 0.5 |
| HMD | F | pitch histogram | 1-NN, Bhattacharyya (MB) | -24.2 (574 / 3906, < 1e-300) | -23.4 (627 / 3856, < 1e-300) | -23.0 (642 / 3806, < 1e-300) | -23.5 ± 0.6 |
| CMD | D | TDMS marginal | h1 linear softmax | -15.8 (697 / 3013, < 1e-300) | -15.8 (686 / 2993, < 1e-300) | -15.7 (669 / 2972, < 1e-300) | -15.8 ± 0.0 |
| CMD | D | TDMS marginal | h2 MLP | -11.9 (791 / 2531, 3.6e-210) | -11.7 (838 / 2548, 1.7e-198) | -11.9 (772 / 2517, 8.8e-214) | -11.8 ± 0.1 |
| CMD | D | TDMS marginal | h3 1-D CNN | -11.2 (824 / 2461, 2.3e-187) | -10.9 (848 / 2449, 3.3e-178) | -11.0 (818 / 2434, 2.1e-184) | -11.1 ± 0.1 |
| CMD | D | TDMS marginal | 1-NN, Bhattacharyya (MB) | -23.6 (789 / 4246, < 1e-300) | -23.6 (797 / 4243, < 1e-300) | -23.8 (777 / 4262, < 1e-300) | -23.7 ± 0.1 |
| CMD | D | pitch histogram | h1 linear softmax | -17.0 (717 / 3211, < 1e-300) | -17.1 (684 / 3188, < 1e-300) | -17.5 (688 / 3248, < 1e-300) | -17.2 ± 0.2 |
| CMD | D | pitch histogram | h2 MLP | -12.2 (798 / 2585, 8.0e-218) | -11.8 (829 / 2554, 2.5e-202) | -12.5 (761 / 2583, 8.3e-230) | -12.2 ± 0.3 |
| CMD | D | pitch histogram | h3 1-D CNN | -11.7 (870 / 2582, 7.7e-195) | -11.9 (841 / 2584, 5.5e-204) | -12.3 (865 / 2661, 2.4e-210) | -12.0 ± 0.3 |
| CMD | D | pitch histogram | 1-NN, Bhattacharyya (MB) | -26.2 (780 / 4607, < 1e-300) | -26.1 (787 / 4603, < 1e-300) | -26.3 (777 / 4632, < 1e-300) | -26.2 ± 0.1 |
| CMD | E | TDMS marginal | h1 linear softmax | -16.6 (689 / 3120, < 1e-300) | -16.5 (683 / 3101, < 1e-300) | -16.0 (698 / 3044, < 1e-300) | -16.4 ± 0.3 |
| CMD | E | TDMS marginal | h2 MLP | -11.6 (772 / 2472, 1.7e-205) | -12.2 (769 / 2548, 1.6e-220) | -11.7 (773 / 2490, 1.8e-208) | -11.8 ± 0.3 |
| CMD | E | TDMS marginal | h3 1-D CNN | -11.4 (840 / 2507, 1.2e-190) | -12.0 (831 / 2582, 9.8e-207) | -10.9 (848 / 2437, 3.8e-176) | -11.4 ± 0.6 |
| CMD | E | TDMS marginal | 1-NN, Bhattacharyya (MB) | -23.7 (766 / 4235, < 1e-300) | -23.5 (805 / 4246, < 1e-300) | -23.3 (790 / 4195, < 1e-300) | -23.5 ± 0.2 |
| CMD | E | pitch histogram | h1 linear softmax | -17.9 (727 / 3344, < 1e-300) | -17.6 (710 / 3283, < 1e-300) | -17.3 (729 / 3256, < 1e-300) | -17.6 ± 0.3 |
| CMD | E | pitch histogram | h2 MLP | -11.8 (830 / 2562, 1.9e-203) | -12.3 (809 / 2608, 1.8e-218) | -11.8 (835 / 2567, 8.4e-203) | -12.0 ± 0.3 |
| CMD | E | pitch histogram | h3 1-D CNN | -12.0 (912 / 2666, 4.5e-197) | -11.9 (881 / 2629, 8.5e-200) | -12.0 (881 / 2630, 5.7e-200) | -12.0 ± 0.0 |
| CMD | E | pitch histogram | 1-NN, Bhattacharyya (MB) | -25.9 (772 / 4565, < 1e-300) | -25.7 (804 / 4569, < 1e-300) | -25.5 (795 / 4524, < 1e-300) | -25.7 ± 0.2 |
| CMD | F | TDMS marginal | h1 linear softmax | -15.8 (665 / 2976, < 1e-300) | -16.1 (692 / 3041, < 1e-300) | -15.3 (735 / 2979, 1.1e-317) | -15.7 ± 0.4 |
| CMD | F | TDMS marginal | h2 MLP | -11.2 (800 / 2442, 2.8e-191) | -12.1 (804 / 2575, 4.9e-214) | -11.2 (839 / 2471, 1.2e-184) | -11.5 ± 0.5 |
| CMD | F | TDMS marginal | h3 1-D CNN | -11.7 (794 / 2499, 2.2e-203) | -11.5 (826 / 2510, 2.1e-195) | -11.0 (841 / 2446, 1.0e-179) | -11.4 ± 0.4 |
| CMD | F | TDMS marginal | 1-NN, Bhattacharyya (MB) | -23.4 (789 / 4211, < 1e-300) | -23.7 (765 / 4232, < 1e-300) | -23.0 (814 / 4178, < 1e-300) | -23.4 ± 0.4 |
| CMD | F | pitch histogram | h1 linear softmax | -16.4 (718 / 3113, < 1e-300) | -16.7 (741 / 3179, < 1e-300) | -16.2 (762 / 3125, < 1e-300) | -16.4 ± 0.3 |
| CMD | F | pitch histogram | h2 MLP | -12.0 (754 / 2509, 2.9e-218) | -11.9 (817 / 2562, 1.6e-207) | -11.4 (829 / 2501, 6.7e-193) | -11.8 ± 0.3 |
| CMD | F | pitch histogram | h3 1-D CNN | -11.5 (849 / 2533, 1.6e-192) | -11.3 (858 / 2513, 2.3e-186) | -10.9 (862 / 2460, 4.4e-176) | -11.2 ± 0.3 |
| CMD | F | pitch histogram | 1-NN, Bhattacharyya (MB) | -25.6 (762 / 4513, < 1e-300) | -25.9 (781 / 4577, < 1e-300) | -25.2 (815 / 4508, < 1e-300) | -25.6 ± 0.4 |

## Table 3. Check 1: difference to TDMS 1-NN MB on the 2-D surface (points; b / c, exact McNemar p)

Same protocol. b = correct for the 1-D method only, c = correct for TDMS MB only. Source: `check1_mcnemar.csv` (which also holds the tests against TDMS MKL).

| Dataset | Protocol | Input | Method | Seed 42: diff. (b / c, p) | Seed 142: diff. (b / c, p) | Seed 242: diff. (b / c, p) | Diff. mean ± sd |
|---|---|---|---|---|---|---|---|
| HMD | D | TDMS marginal | h1 linear softmax | +7.7 (2418 / 1352, 2.7e-68) | +7.5 (2395 / 1362, 2.1e-64) | +7.9 (2425 / 1334, 1.1e-71) | +7.7 ± 0.2 |
| HMD | D | TDMS marginal | h2 MLP | +9.3 (2476 / 1188, 1.9e-102) | +9.8 (2496 / 1142, 4.1e-114) | +9.3 (2485 / 1205, 1.9e-100) | +9.5 ± 0.3 |
| HMD | D | TDMS marginal | h3 1-D CNN | +11.9 (2700 / 1056, 1.0e-163) | +12.0 (2678 / 1030, 8.5e-167) | +11.7 (2683 / 1071, 2.4e-157) | +11.9 ± 0.1 |
| HMD | D | TDMS marginal | 1-NN, Bhattacharyya (MB) | -2.1 (1452 / 1747, 2.0e-07) | deterministic | deterministic | -2.1 |
| HMD | D | pitch histogram | h1 linear softmax | +6.6 (2360 / 1446, 5.1e-50) | +6.1 (2318 / 1473, 4.1e-43) | +6.7 (2365 / 1446, 1.7e-50) | +6.5 ± 0.3 |
| HMD | D | pitch histogram | h2 MLP | +10.6 (2597 / 1133, 3.2e-130) | +10.2 (2574 / 1174, 2.3e-118) | +10.3 (2552 / 1130, 2.0e-124) | +10.4 ± 0.2 |
| HMD | D | pitch histogram | h3 1-D CNN | +11.4 (2686 / 1112, 4.7e-148) | +10.9 (2659 / 1159, 1.6e-133) | +10.9 (2647 / 1147, 2.2e-134) | +11.1 ± 0.3 |
| HMD | D | pitch histogram | 1-NN, Bhattacharyya (MB) | -6.1 (1371 / 2210, 5.9e-45) | deterministic | deterministic | -6.1 |
| HMD | E | TDMS marginal | h1 linear softmax | +8.2 (2445 / 1313, 3.7e-77) | +8.1 (2420 / 1310, 8.9e-75) | +7.9 (2410 / 1325, 2.2e-71) | +8.0 ± 0.2 |
| HMD | E | TDMS marginal | h2 MLP | +10.3 (2551 / 1138, 1.3e-122) | +10.5 (2564 / 1115, 2.3e-129) | +10.5 (2527 / 1084, 8.4e-131) | +10.4 ± 0.1 |
| HMD | E | TDMS marginal | h3 1-D CNN | +11.5 (2644 / 1058, 1.8e-154) | +11.8 (2667 / 1044, 1.6e-161) | +11.9 (2667 / 1028, 1.5e-165) | +11.7 ± 0.2 |
| HMD | E | TDMS marginal | 1-NN, Bhattacharyya (MB) | -1.7 (1499 / 1729, 5.5e-05) | deterministic | deterministic | -1.7 |
| HMD | E | pitch histogram | h1 linear softmax | +6.6 (2378 / 1464, 1.5e-49) | +6.4 (2369 / 1482, 1.2e-46) | +6.4 (2353 / 1469, 1.1e-46) | +6.5 ± 0.1 |
| HMD | E | pitch histogram | h2 MLP | +9.6 (2529 / 1210, 3.0e-105) | +10.2 (2579 / 1169, 4.4e-120) | +10.7 (2610 / 1140, 1.4e-130) | +10.2 ± 0.6 |
| HMD | E | pitch histogram | h3 1-D CNN | +11.0 (2631 / 1110, 2.8e-140) | +11.3 (2684 / 1133, 6.3e-143) | +10.7 (2662 / 1181, 3.2e-129) | +11.0 ± 0.3 |
| HMD | E | pitch histogram | 1-NN, Bhattacharyya (MB) | -6.3 (1356 / 2224, 4.9e-48) | deterministic | deterministic | -6.3 |
| HMD | F | TDMS marginal | h1 linear softmax | +10.4 (2706 / 1279, 1.8e-115) | +10.0 (2667 / 1290, 2.9e-108) | +10.2 (2683 / 1279, 2.0e-112) | +10.2 ± 0.2 |
| HMD | F | TDMS marginal | h2 MLP | +12.8 (2810 / 1053, 3.9e-182) | +12.5 (2794 / 1066, 3.7e-176) | +12.5 (2779 / 1054, 7.6e-177) | +12.6 ± 0.1 |
| HMD | F | TDMS marginal | h3 1-D CNN | +14.3 (2979 / 1004, 1.9e-224) | +14.3 (2961 / 996, 1.1e-223) | +13.9 (2919 / 1005, 1.0e-213) | +14.2 ± 0.2 |
| HMD | F | TDMS marginal | 1-NN, Bhattacharyya (MB) | -0.6 (1608 / 1687, 0.174) | deterministic | deterministic | -0.6 |
| HMD | F | pitch histogram | h1 linear softmax | +8.4 (2600 / 1447, 2.8e-74) | +8.5 (2597 / 1428, 9.3e-77) | +8.2 (2580 / 1453, 3.0e-71) | +8.3 ± 0.2 |
| HMD | F | pitch histogram | h2 MLP | +11.5 (2759 / 1175, 1.5e-144) | +12.4 (2814 / 1112, 1.0e-167) | +12.4 (2823 / 1119, 2.1e-167) | +12.1 ± 0.5 |
| HMD | F | pitch histogram | h3 1-D CNN | +13.3 (2922 / 1091, 2.3e-190) | +12.7 (2889 / 1137, 2.7e-173) | +13.1 (2900 / 1098, 5.9e-185) | +13.0 ± 0.3 |
| HMD | F | pitch histogram | 1-NN, Bhattacharyya (MB) | -5.7 (1439 / 2218, 3.7e-38) | deterministic | deterministic | -5.7 |
| CMD | D | TDMS marginal | h1 linear softmax | +1.5 (2214 / 2000, 0.001) | +1.4 (2190 / 1978, 0.001) | +1.7 (2237 / 1982, 9.2e-05) | +1.6 ± 0.2 |
| CMD | D | TDMS marginal | h2 MLP | +5.4 (2414 / 1624, 1.3e-35) | +5.5 (2434 / 1625, 4.3e-37) | +5.6 (2447 / 1634, 3.0e-37) | +5.5 ± 0.1 |
| CMD | D | TDMS marginal | h3 1-D CNN | +6.1 (2539 / 1646, 1.4e-43) | +6.3 (2502 / 1584, 4.7e-47) | +6.4 (2555 / 1613, 1.6e-48) | +6.3 ± 0.2 |
| CMD | D | TDMS marginal | 1-NN, Bhattacharyya (MB) | -6.3 (1343 / 2270, 4.0e-54) | deterministic | deterministic | -6.3 |
| CMD | D | pitch histogram | h1 linear softmax | +0.2 (2151 / 2115, 0.592) | +0.1 (2134 / 2119, 0.830) | -0.0 (2139 / 2141, 0.988) | +0.1 ± 0.1 |
| CMD | D | pitch histogram | h2 MLP | +5.1 (2459 / 1716, 1.1e-30) | +5.4 (2473 / 1679, 5.2e-35) | +5.0 (2443 / 1707, 2.7e-30) | +5.2 ± 0.2 |
| CMD | D | pitch histogram | h3 1-D CNN | +5.6 (2528 / 1710, 2.4e-36) | +5.3 (2500 / 1724, 5.9e-33) | +5.2 (2530 / 1768, 2.6e-31) | +5.4 ± 0.2 |
| CMD | D | pitch histogram | 1-NN, Bhattacharyya (MB) | -8.9 (1358 / 2655, 1.1e-94) | deterministic | deterministic | -8.9 |
| CMD | E | TDMS marginal | h1 linear softmax | +1.1 (2201 / 2046, 0.018) | +1.0 (2191 / 2051, 0.033) | +1.2 (2209 / 2033, 0.007) | +1.1 ± 0.1 |
| CMD | E | TDMS marginal | h2 MLP | +6.1 (2468 / 1582, 2.6e-44) | +5.3 (2420 / 1641, 1.8e-34) | +5.5 (2423 / 1618, 6.7e-37) | +5.6 ± 0.4 |
| CMD | E | TDMS marginal | h3 1-D CNN | +6.3 (2548 / 1629, 3.8e-46) | +5.5 (2496 / 1689, 7.7e-36) | +6.4 (2583 / 1650, 6.6e-47) | +6.1 ± 0.5 |
| CMD | E | TDMS marginal | 1-NN, Bhattacharyya (MB) | -6.0 (1369 / 2252, 4.1e-49) | deterministic | deterministic | -6.0 |
| CMD | E | pitch histogram | h1 linear softmax | -0.2 (2160 / 2191, 0.649) | -0.1 (2173 / 2188, 0.832) | -0.0 (2157 / 2162, 0.951) | -0.1 ± 0.1 |
| CMD | E | pitch histogram | h2 MLP | +5.8 (2507 / 1653, 3.4e-40) | +5.2 (2466 / 1707, 5.8e-32) | +5.4 (2478 / 1688, 1.5e-34) | +5.5 ± 0.3 |
| CMD | E | pitch histogram | h3 1-D CNN | +5.7 (2585 / 1753, 1.0e-36) | +5.5 (2555 / 1745, 3.6e-35) | +5.3 (2569 / 1796, 1.1e-31) | +5.5 ± 0.2 |
| CMD | E | pitch histogram | 1-NN, Bhattacharyya (MB) | -8.2 (1380 / 2587, 5.4e-83) | deterministic | deterministic | -8.2 |
| CMD | F | TDMS marginal | h1 linear softmax | +1.5 (2190 / 1976, 9.6e-04) | +1.5 (2215 / 1994, 6.9e-04) | +1.5 (2203 / 1980, 6.0e-04) | +1.5 ± 0.0 |
| CMD | F | TDMS marginal | h2 MLP | +6.0 (2442 / 1559, 1.5e-44) | +5.5 (2396 / 1597, 8.6e-37) | +5.7 (2451 / 1616, 2.4e-39) | +5.7 ± 0.3 |
| CMD | F | TDMS marginal | h3 1-D CNN | +5.6 (2494 / 1674, 4.2e-37) | +6.1 (2497 / 1611, 1.1e-43) | +5.9 (2521 / 1659, 9.7e-41) | +5.9 ± 0.2 |
| CMD | F | TDMS marginal | 1-NN, Bhattacharyya (MB) | -6.1 (1335 / 2232, 2.1e-51) | deterministic | deterministic | -6.1 |
| CMD | F | pitch histogram | h1 linear softmax | +0.9 (2198 / 2068, 0.048) | +0.9 (2190 / 2058, 0.044) | +0.7 (2187 / 2083, 0.115) | +0.8 ± 0.1 |
| CMD | F | pitch histogram | h2 MLP | +5.3 (2419 / 1649, 1.1e-33) | +5.6 (2458 / 1633, 3.2e-38) | +5.4 (2447 / 1652, 1.6e-35) | +5.4 ± 0.2 |
| CMD | F | pitch histogram | h3 1-D CNN | +5.7 (2511 / 1670, 7.7e-39) | +6.3 (2562 / 1647, 2.0e-45) | +5.9 (2515 / 1646, 1.5e-41) | +6.0 ± 0.3 |
| CMD | F | pitch histogram | 1-NN, Bhattacharyya (MB) | -8.4 (1359 / 2585, 4.0e-86) | deterministic | deterministic | -8.4 |

## Table 4. Check 1: setting grids (protocol D, seed 42, five validation folds)

Selection by the highest mean validation clip macro-F1 (best epoch restored); test results not used. lr 1e-3 throughout. Source: `check1_selection.csv`.

| Input | Dataset | Family | Setting | Weight decay | Dropout | Mean val. macro-F1 (D, 5 folds) | Mean best epoch | Selected |
|---|---|---|---|---|---|---|---|---|
| marg | HMD | linear | lin_wd1e-4 | 0.0001 | 0 | 70.84 | 28.0 | yes |
| marg | HMD | linear | lin_wd1e-3 | 0.001 | 0 | 70.69 | 31.8 | no |
| marg | HMD | linear | lin_wd1e-2 | 0.01 | 0 | 69.30 | 33.4 | no |
| marg | HMD | linear | lin_wd1e-1 | 0.1 | 0 | 60.31 | 15.6 | no |
| marg | HMD | mlp | mlp_wd1e-4_do0.1 | 0.0001 | 0.1 | 73.47 | 37.4 | yes |
| marg | HMD | mlp | mlp_wd1e-4_do0.3 | 0.0001 | 0.3 | 73.24 | 37.0 | no |
| marg | HMD | mlp | mlp_wd1e-3_do0.3 | 0.001 | 0.3 | 73.21 | 42.6 | no |
| marg | HMD | mlp | mlp_wd1e-3_do0.5 | 0.001 | 0.5 | 72.22 | 48.0 | no |
| marg | HMD | cnn1d | c1d_wd1e-4_do0.1 | 0.0001 | 0.1 | 74.55 | 17.6 | no |
| marg | HMD | cnn1d | c1d_wd1e-4_do0.3 | 0.0001 | 0.3 | 75.56 | 30.8 | yes |
| marg | HMD | cnn1d | c1d_wd1e-3_do0.5 | 0.001 | 0.5 | 75.27 | 37.2 | no |
| marg | CMD | linear | lin_wd1e-4 | 0.0001 | 0 | 47.93 | 39.6 | yes |
| marg | CMD | linear | lin_wd1e-3 | 0.001 | 0 | 47.61 | 36.0 | no |
| marg | CMD | linear | lin_wd1e-2 | 0.01 | 0 | 44.60 | 24.0 | no |
| marg | CMD | linear | lin_wd1e-1 | 0.1 | 0 | 32.59 | 13.8 | no |
| marg | CMD | mlp | mlp_wd1e-4_do0.1 | 0.0001 | 0.1 | 52.70 | 37.0 | yes |
| marg | CMD | mlp | mlp_wd1e-4_do0.3 | 0.0001 | 0.3 | 51.80 | 41.2 | no |
| marg | CMD | mlp | mlp_wd1e-3_do0.3 | 0.001 | 0.3 | 51.39 | 51.6 | no |
| marg | CMD | mlp | mlp_wd1e-3_do0.5 | 0.001 | 0.5 | 48.47 | 49.0 | no |
| marg | CMD | cnn1d | c1d_wd1e-4_do0.1 | 0.0001 | 0.1 | 53.41 | 28.2 | no |
| marg | CMD | cnn1d | c1d_wd1e-4_do0.3 | 0.0001 | 0.3 | 53.96 | 31.8 | yes |
| marg | CMD | cnn1d | c1d_wd1e-3_do0.5 | 0.001 | 0.5 | 52.21 | 37.0 | no |
| hist | HMD | linear | lin_wd1e-4 | 0.0001 | 0 | 69.54 | 25.8 | yes |
| hist | HMD | linear | lin_wd1e-3 | 0.001 | 0 | 69.47 | 27.0 | no |
| hist | HMD | linear | lin_wd1e-2 | 0.01 | 0 | 68.15 | 19.8 | no |
| hist | HMD | linear | lin_wd1e-1 | 0.1 | 0 | 59.88 | 15.6 | no |
| hist | HMD | mlp | mlp_wd1e-4_do0.1 | 0.0001 | 0.1 | 73.27 | 30.4 | no |
| hist | HMD | mlp | mlp_wd1e-4_do0.3 | 0.0001 | 0.3 | 73.31 | 37.4 | yes |
| hist | HMD | mlp | mlp_wd1e-3_do0.3 | 0.001 | 0.3 | 72.67 | 26.2 | no |
| hist | HMD | mlp | mlp_wd1e-3_do0.5 | 0.001 | 0.5 | 72.64 | 42.6 | no |
| hist | HMD | cnn1d | c1d_wd1e-4_do0.1 | 0.0001 | 0.1 | 74.05 | 10.8 | no |
| hist | HMD | cnn1d | c1d_wd1e-4_do0.3 | 0.0001 | 0.3 | 75.02 | 17.0 | yes |
| hist | HMD | cnn1d | c1d_wd1e-3_do0.5 | 0.001 | 0.5 | 74.52 | 20.4 | no |
| hist | CMD | linear | lin_wd1e-4 | 0.0001 | 0 | 46.65 | 26.6 | yes |
| hist | CMD | linear | lin_wd1e-3 | 0.001 | 0 | 46.62 | 25.8 | no |
| hist | CMD | linear | lin_wd1e-2 | 0.01 | 0 | 44.65 | 19.0 | no |
| hist | CMD | linear | lin_wd1e-1 | 0.1 | 0 | 33.04 | 11.2 | no |
| hist | CMD | mlp | mlp_wd1e-4_do0.1 | 0.0001 | 0.1 | 52.63 | 30.8 | yes |
| hist | CMD | mlp | mlp_wd1e-4_do0.3 | 0.0001 | 0.3 | 52.61 | 39.4 | no |
| hist | CMD | mlp | mlp_wd1e-3_do0.3 | 0.001 | 0.3 | 51.43 | 31.8 | no |
| hist | CMD | mlp | mlp_wd1e-3_do0.5 | 0.001 | 0.5 | 49.49 | 33.4 | no |
| hist | CMD | cnn1d | c1d_wd1e-4_do0.1 | 0.0001 | 0.1 | 52.91 | 19.6 | no |
| hist | CMD | cnn1d | c1d_wd1e-4_do0.3 | 0.0001 | 0.3 | 53.28 | 25.8 | yes |
| hist | CMD | cnn1d | c1d_wd1e-3_do0.5 | 0.001 | 0.5 | 51.38 | 36.2 | no |

## Table 5. Check 2: retrained seed-42 TDMS-CNN (weights saved) against the original seed-42 run, protocol D (%)

Source: `check2_retrain_vs_original.csv`; original values from `experiments/tdms-cnn-pilot/results/summary.csv`.

| Dataset | Fold | Retrained clip acc. | Original clip acc. | Diff. | Retrained vote acc. | Original vote acc. |
|---|---|---|---|---|---|---|
| HMD | pooled | 81.54 | 81.68 | -0.14 | 98.0 | 98.0 |
| HMD | 0 | 80.79 | 82.39 | -1.61 | 98.3 | 98.3 |
| HMD | 1 | 82.65 | 81.52 | +1.13 | 98.3 | 98.3 |
| HMD | 2 | 82.18 | 81.62 | +0.56 | 95.0 | 96.7 |
| HMD | 3 | 81.46 | 81.15 | +0.31 | 100.0 | 100.0 |
| HMD | 4 | 80.79 | 81.67 | -0.89 | 98.3 | 96.7 |
| CMD | pooled | 66.86 | 66.68 | +0.18 | 92.1 | 93.1 |
| CMD | 0 | 70.78 | 69.62 | +1.15 | 91.7 | 92.7 |
| CMD | 1 | 61.33 | 61.69 | -0.36 | 89.6 | 92.7 |
| CMD | 2 | 71.33 | 71.04 | +0.28 | 95.8 | 97.9 |
| CMD | 3 | 64.32 | 64.13 | +0.19 | 91.7 | 90.6 |
| CMD | 4 | 66.09 | 66.49 | -0.40 | 91.7 | 91.7 |

- HMD: same predicted raga for 12303 of 13779 clips; McNemar retrained vs original b / c = 522 / 541, p = 0.581
- CMD: same predicted raga for 11688 of 14631 clips; McNemar retrained vs original b / c = 817 / 791, p = 0.533

## Table 6. Check 2: clip accuracy (%) against the shift of the test surface, protocol D

Shift +s moves the melody up by s bins of 10 cents on both axes (tonic estimated 10 s cents too low). TDMS-CNN: the retrained seed-42 models; TDMS 1-NN: shifted test surfaces against unshifted references. '0 (fold-unfold only)' applies only to the 121-bin TDMS surfaces (DEVIATIONS.md item 12). Source: `check2_shift_curves.csv`.

| Shift (bins) | Cents | HMD TDMS-CNN | HMD TDMS 1-NN MB | HMD TDMS 1-NN MKL | CMD TDMS-CNN | CMD TDMS 1-NN MB | CMD TDMS 1-NN MKL |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 81.5 | 65.2 | 59.6 | 66.9 | 49.4 | 44.8 |
| 0 (fold-unfold only) | 0 | n/a | 65.2 | 59.8 | n/a | 49.6 | 44.7 |
| +1 | 10 | 80.4 | 63.3 | 57.8 | 65.6 | 47.0 | 43.5 |
| -1 | -10 | 80.4 | 64.0 | 58.6 | 65.4 | 48.0 | 43.8 |
| +2 | 20 | 76.0 | 57.7 | 53.6 | 60.5 | 41.8 | 39.6 |
| -2 | -20 | 76.2 | 59.2 | 54.7 | 60.4 | 43.4 | 40.1 |
| +3 | 30 | 67.6 | 48.7 | 45.9 | 52.0 | 34.1 | 33.4 |
| -3 | -30 | 67.4 | 50.6 | 47.5 | 52.1 | 36.7 | 35.1 |
| +5 | 50 | 33.9 | 25.7 | 25.4 | 26.7 | 17.3 | 18.4 |
| -5 | -50 | 33.0 | 26.6 | 27.0 | 28.5 | 19.8 | 21.5 |
| +10 | 100 | 1.4 | 3.0 | 3.3 | 5.2 | 3.6 | 3.9 |
| -10 | -100 | 1.5 | 2.9 | 3.3 | 4.5 | 4.5 | 4.7 |
| +20 | 200 | 2.1 | 3.1 | 2.8 | 1.3 | 1.7 | 1.7 |
| -20 | -200 | 2.2 | 2.4 | 2.0 | 1.2 | 1.6 | 1.7 |
| +50 (Pa as tonic) | 500 | 7.5 | 7.1 | 6.0 | 6.0 | 5.5 | 5.3 |
| +70 (Ma as tonic) | 700 | 7.9 | 6.4 | 6.0 | 7.0 | 5.7 | 5.3 |

## Table 7. Check 2: change in clip accuracy against s = 0 (points)

Source: `check2_shift_curves.csv` (column `clip_acc_minus_s0`; the ratio to s = 0 is in `clip_acc_rel_s0_pct`).

| Shift (bins) | Cents | HMD TDMS-CNN | HMD TDMS 1-NN MB | HMD TDMS 1-NN MKL | CMD TDMS-CNN | CMD TDMS 1-NN MB | CMD TDMS 1-NN MKL |
|---|---|---|---|---|---|---|---|
| 0 | 0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| 0 (fold-unfold only) | 0 | n/a | +0.0 | +0.2 | n/a | +0.2 | -0.1 |
| +1 | 10 | -1.1 | -2.0 | -1.8 | -1.3 | -2.4 | -1.3 |
| -1 | -10 | -1.1 | -1.3 | -1.0 | -1.4 | -1.4 | -1.0 |
| +2 | 20 | -5.5 | -7.5 | -6.0 | -6.3 | -7.6 | -5.2 |
| -2 | -20 | -5.3 | -6.1 | -4.9 | -6.4 | -6.0 | -4.7 |
| +3 | 30 | -14.0 | -16.5 | -13.7 | -14.8 | -15.3 | -11.4 |
| -3 | -30 | -14.2 | -14.7 | -12.1 | -14.7 | -12.7 | -9.7 |
| +5 | 50 | -47.7 | -39.6 | -34.2 | -40.2 | -32.1 | -26.4 |
| -5 | -50 | -48.5 | -38.7 | -32.6 | -38.3 | -29.6 | -23.2 |
| +10 | 100 | -80.1 | -62.2 | -56.2 | -61.7 | -45.8 | -40.9 |
| -10 | -100 | -80.1 | -62.3 | -56.3 | -62.4 | -44.9 | -40.0 |
| +20 | 200 | -79.5 | -62.1 | -56.8 | -65.5 | -47.7 | -43.1 |
| -20 | -200 | -79.4 | -62.9 | -57.5 | -65.7 | -47.8 | -43.1 |
| +50 (Pa as tonic) | 500 | -74.0 | -58.1 | -53.6 | -60.9 | -43.9 | -39.5 |
| +70 (Ma as tonic) | 700 | -73.6 | -58.9 | -53.6 | -59.9 | -43.7 | -39.5 |

## Table 8. Check 2: recording vote accuracy (%) against the shift

Majority vote over each recording's clips; ties as in the pilot. Source: `check2_shift_curves.csv`.

| Shift (bins) | Cents | HMD TDMS-CNN | HMD TDMS 1-NN MB | HMD TDMS 1-NN MKL | CMD TDMS-CNN | CMD TDMS 1-NN MB | CMD TDMS 1-NN MKL |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 98.0 | 96.3 | 96.3 | 92.1 | 82.1 | 78.5 |
| 0 (fold-unfold only) | 0 | n/a | 96.7 | 96.7 | n/a | 82.1 | 78.1 |
| +1 | 10 | 97.7 | 95.0 | 95.0 | 90.6 | 77.5 | 75.4 |
| -1 | -10 | 98.3 | 97.0 | 96.3 | 91.5 | 79.8 | 75.4 |
| +2 | 20 | 95.7 | 91.0 | 91.0 | 87.7 | 69.8 | 70.2 |
| -2 | -20 | 96.7 | 94.7 | 94.3 | 89.4 | 74.6 | 70.6 |
| +3 | 30 | 91.0 | 81.3 | 82.7 | 77.3 | 55.2 | 59.4 |
| -3 | -30 | 93.3 | 90.0 | 88.3 | 77.3 | 58.1 | 60.4 |
| +5 | 50 | 49.0 | 42.7 | 45.0 | 31.2 | 16.5 | 19.6 |
| -5 | -50 | 52.7 | 48.0 | 51.3 | 39.2 | 24.8 | 30.0 |
| +10 | 100 | 0.0 | 1.3 | 2.7 | 2.9 | 2.9 | 2.9 |
| -10 | -100 | 1.0 | 1.3 | 2.0 | 2.9 | 3.5 | 4.0 |
| +20 | 200 | 1.7 | 4.0 | 3.3 | 0.2 | 0.8 | 0.4 |
| -20 | -200 | 1.7 | 1.7 | 2.3 | 0.8 | 0.4 | 1.5 |
| +50 (Pa as tonic) | 500 | 5.3 | 5.0 | 4.0 | 6.0 | 5.2 | 4.6 |
| +70 (Ma as tonic) | 700 | 5.3 | 6.3 | 4.7 | 5.0 | 5.0 | 3.1 |

![Clip accuracy against shift](check2_shift_curves.png)

Figure 1: Clip accuracy against the shift of the test surface, protocol D. Squares: +50 (Pa as tonic); triangles: +70 (Ma as tonic). Source: `check2_shift_curves.csv`.
