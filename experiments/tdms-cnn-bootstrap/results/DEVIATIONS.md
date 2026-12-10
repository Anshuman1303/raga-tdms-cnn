# Choices not fixed in advance

1. **Draws shared across comparisons.** Units (recordings, or songs for TRF) are sorted by (rāga, unit id). For each draw, the strata are taken in sorted rāga order and `rng.integers(0, n_s, size=(10000, n_s))` is called once per stratum, with `rng = numpy.random.default_rng(0)` restarted for every comparison (`bootstrap.draw_counts`). All comparisons on the same set of units therefore use identical draws. Folds are not strata: a draw resamples recordings of a rāga across all test folds of the protocol.

2. **Seed mean.** For three-seed models the statistic uses the clip correctness averaged over seeds 42, 142 and 242. Its point estimate equals the mean of the per-seed accuracies (asserted against the reported means). The seed-mean interval reflects the sampling of recordings only, not seed-to-seed training variation. Per-seed intervals are in the `*_per_seed.csv` files. Single-seed models (pitch CNN, ablation (e)) are compared with the seed-42 TDMS-CNN only. Rows for deterministic methods (TDMS 1-NN, 1-D 1-NN, Majumder S4) have an empty `seeds` field.

3. **Clips without a TDMS** (HMD 6, CMD 39, TRF 3) count as incorrect, as in the reported accuracies. The pitch CNN predicts every chunk. Its chunks are matched to the TDMS clips on (recording, chunk index), and all 13,779 (HMD) and 14,631 (CMD) clips matched. True labels were asserted equal across all prediction files that carry them.

4. **Sources of the reported values.** Each point estimate was compared with the unrounded value in the result CSVs named in the `reported_source` column, not with the rounded values printed in the paper. Where the reported quantity is a difference of two reported accuracies (for example TDMS-CNN − linear, TDMS-CNN − pitch CNN, 1-D model − TDMS MB, ablation (c) − (d), (f) − (f48), TRF differences), the reference is the difference of the two unrounded values. The tolerance was 1e-6 points, and the largest difference found was 4.3e-14.

5. **1-NN on the 1-D distributions.** These per-clip predictions are written by `c04_nn1d.py` of the checks experiment to its `work/` folder (the file named in that folder's DEVIATIONS item 19). The file is stored in this repository as `experiments/tdms-cnn-checks/results/nn1d_predictions.csv.gz`, which is where `run_bootstrap.py` reads it. Their pooled accuracies reproduce `check1_mean_sd.csv`.

6. **Cross-protocol drops** are paired by recording: the same clips are scored under D and under E (or F) on the same draw. Differences between two methods' drops (for example the TDMS-CNN's D − F drop minus TDMS MB's) are computed on the same draws. These rows were added because the drops of different methods are compared directly.

7. **Recording level.**
   - The seed-mean recording correctness takes the values 0, 1/3, 2/3 or 1. The exact McNemar test needs 0/1 items, so it is given per seed only.
   - The TDMS-CNN against the pitch CNN at recording level uses the TDMS-CNN's clip majority vote (seed 42) and the pitch CNN's own majority vote (seed 42), each recording counted once.
   - The per-seed McNemar counts and p-values were asserted equal to `tdms-cnn-robustness/recording_mcnemar.csv`.

8. **Macro-F1.**
   - Computed over the rāgas present in the test clips, as in the reported values. Stratified resampling keeps every rāga in every draw.
   - A clip without a prediction ('<none>') counts as a miss for its true rāga and as a prediction of no rāga.
   - For the TDMS-CNN, the statistic on each draw is the mean over seeds of the per-seed macro-F1. This equals the reported mean macro-F1 on the full sample.
   - The macro-F1 intervals are slightly asymmetric, with more room below the estimate than above (for example HMD D TDMS-CNN 81.02 [79.24, 82.46]). The percentile interval is reported unchanged.

9. **Recording-averaged clip accuracy.** Each recording's clip accuracy is computed first (clips without a TDMS count as incorrect), then averaged over recordings with equal weight. On a draw, a recording drawn k times counts k times. No reported value exists for this measure.

10. **TRF.**
    - Unit = song, stratum = rāga (61 strata, 303 songs with at least one clip). The rāga Darbari has 3 such songs, and every other rāga has 5. The same unit and strata are used for thaat and for rāga within thaat.
    - Song votes of the trained models were recomputed from the stored fold probabilities (`fold<k>.npz` and `fold<k>_metrics.json`, written by the TRF run to `experiments/tdms-cnn-trf/work/runs/thaat/<setting>/seed<s>/` and stored in this repository under `experiments/tdms-cnn-trf/results/thaat_fold_probabilities/<setting>/seed<s>/`) with the run's rule: majority over the song's clips with a prediction, ties going to the highest mean probability. The pooled song accuracy of every model and seed was asserted equal to `tdms-cnn-trf/summary.csv`.
    - TDMS and Majumder S4 song predictions are taken from `trf-pitch-control/predictions_songs.csv` (protocol S) and `majumder2025-reevaluation/predictions_songs.csv` (protocol S4).
    - *Rāga within thaat, mean over thaats:* the reported statistic is the clip accuracy per (fold, thaat) cell, averaged over the 10 thaats within a fold and then over the 5 folds. On a draw, a cell can receive no song. This happened in 1,528 of the 10,000 draws (1,656 empty cells in total, at most 4 in one draw). An empty cell is skipped, so the fold mean is taken over the thaats present. The point estimate is unaffected.
    - The exact McNemar test is defined for the pooled measures only (clip level and song level, per seed). The clip-level counts and p-values were asserted equal to `tdms-cnn-trf/mcnemar.csv`. The song-level McNemar tests have no stored counterpart.

11. **Comparisons added beyond the reported ones**, at no extra assumption:
    - TDMS-CNN − pitch CNN at recording level.
    - 1-D models against TDMS MKL, and the 1-D CNN on the marginal against the 2-D linear softmax.
    - On TRF, linear − TDMS MB/MKL and TDMS-CNN − Majumder S4 / linear for every measure.
    - The tonic check: retrained against original seed-42 CNN, and shifts ±1, ±3 and ±5 against shift 0, all three methods.
    - Levels with intervals for every main accuracy.

12. **p-value resolution.** With 10,000 draws, nonzero bootstrap p-values come in steps of 2e-4. p = 0 (no draw at or beyond zero) is written "< 1e-4". The percentile interval uses `numpy.percentile` with linear interpolation (2.5th and 97.5th percentiles).

13. **Resumability.** `run_bootstrap.py` writes each section's two CSV files through a temporary file once the section has passed the reported-value check. It skips sections whose files exist (`--force` recomputes). A mismatch would have stopped the run and written `MISMATCH_<section>.txt`. None was written. Python 3.12.16, numpy 2.4.3, pandas 3.0.6, scipy 1.18.1, CPU only.
