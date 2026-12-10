# Deviations and choices not fixed in advance

1. **Seed 42 is the pilot's run.** The seed-42 runs of the selected settings (TDMS-CNN `cnn_wd1e-4_do0.3`, linear `lin_wd1e-1`; D, E, F; HMD and CMD) were copied byte for byte from `experiments/tdms-cnn-pilot/work/runs/` (`s01_copy_seed42.py`) and not re-run. Their pooled clip accuracy, macro-F1, vote accuracy and fold mean and sd were asserted equal to `experiments/tdms-cnn-pilot/results/summary.csv` (difference < 1e-9). The seed-42 full model is also the reference for the seed-42 ablations.

2. **Code.** `train_fold.py` is the pilot's script with the ablation variants added. The 'full' variant builds the same network (352,702 parameters on HMD, as in the pilot). The settings list holds only the two selected settings and the ablations. The other pilot settings are not needed. Inputs are the pilot's `x_<ds>.npy`, read in place.

3. **Seeds.** PyTorch is seeded with seed + fold, as in the pilot (seed 142 → 142–146, seed 242 → 242–246). cuDNN is not deterministic, so re-runs are not bit-identical.

4. **Ablation definitions.**
   - (a) *Zero padding:* `padding_mode='zeros'` in every 3 × 3 convolution. Everything else is unchanged.
   - (b) *No coordinate channels:* the surface is the only input channel. The position-aware head is kept. Parameters 351,550 (HMD).
   - (c) *Global-average-pooling head:* the 1 × 1 convolution and the flatten are removed. The global average over the 5 × 5 map of the last 128-channel block feeds dropout → Linear 128 → 128 → ReLU → dropout → Linear 128 → C (the same MLP widths as the full head). The coordinate channels are kept. Parameters 262,494 (HMD).
   - (d) *Plain CNN:* (b) and (c) together, with circular padding kept. Parameters 261,342 (HMD), the same as arm A of the pitch CNN.
   - (e) *No square-root transform:* the input is 14400 · x (the folded, L1-normalised surface times the cell count, mean 1), not sqrt(14400 · x). It was obtained by squaring the stored float32 input on the GPU, so it differs from the exact 14400 · x by float32 rounding only. The scale factor 14400 was kept so that the input stays of order 1, as the coordinate channels are. Without it the surface values (about 7e-5) would be far smaller than the coordinate channels.

   - (f) *Zero-padded CNN without coordinate channels:* (a) and (b) together. The position-aware flattened head and the square-root input are kept. Added after the novelty check, as the configuration closest to a CNN on TDMS reported informally in an open-source benchmark.
   - (f48) *(f) on a 48 × 48 grid:* the folded surface is resampled to 48 × 48 bins of 25 cents by exact area weighting (total mass kept), then sqrt(48 · 48 · x48). Pools 2, 2, 2, 3 give 48 → 24 → 12 → 6 → 2, so the flatten is 32 × 2 × 2.

   All variants use the selected CNN training settings (lr 1e-3, weight decay 1e-4, dropout 0.3), the same early stopping and BatchNorm handling, and no re-tuning.

5. **(e) seed 42 only.** The estimated GPU time for the seed runs plus every ablation at three seeds was above 10 h: 60 CNN folds + 60 linear folds + 150 ablation folds, about 14 h at the pilot's mean of about 230 s per CNN fold and about 45 s per linear fold (`experiments/tdms-cnn-pilot/results/run_info.csv`). As planned for that case, (a)–(d) were run with seeds 42, 142 and 242, and (e) with seed 42 only. (f) and (f48), added later, were run with seeds 42, 142 and 242.

6. **GPU sharing.** Before each fold process the driver created `experiments/gpu.lock` atomically (O_CREAT | O_EXCL), holding JSON with the driver's pid, owner `robustness` and a timestamp. It deleted the lock when the fold process ended. While another job held the lock it waited (20 s between tries). A lock was treated as stale only if its pid was no longer running. Another job (TRF experiments) used the same lock, so fold processes never overlapped on the GPU. Waiting time is in `driver_events.jsonl` (`lock_wait_seconds`). Other load limits are unchanged from the pilot: memory fraction 0.45, 4 CPU threads, cuDNN autotuning off, a 10 ms pause after every training step (set to 0 from the restart on 8 Dec 2026, item 10), and a temperature pause above 85 °C. A failed fold is retried once.

7. **Recording level.**
   - *Mean-probability aggregation:* the mean of the softmax over the recording's clips with a TDMS, then argmax.
   - *Majority vote:* as in the pilot (ties go to the highest mean probability).
   - *TDMS clip vote:* the pilot's rule (ties go to the smallest mean nearest-neighbour distance).
   - *Whole-recording TDMS:* the published per-recording predictions are used unchanged. The fold of every recording in them was asserted equal to the fold used for the clips (D `fold_recording`, E `fold_album`, F `fold_artist`).
   - *Bootstrap:* one percentile CI per accuracy, 10,000 resamples, `default_rng(0)` restarted for each accuracy, so all methods of a dataset use the same resamples.
   - *Tests:* McNemar is exact (binomial), two-sided.

8. **Mean ± sd** is over the three seeds with sample sd (ddof 1). For TDMS 1-NN, which is deterministic, a single value is reported.

9. **Per-clip predictions** are stored gzip-compressed (`predictions_clips.csv.gz`) because of their size.

10. **Restart after a shutdown.** 8 Dec 2026, 02:15: the PC was shut down by accident during `hmd E lin_wd1e-1 seed 242 fold 2`. All 147 saved folds were checked (metrics JSON parses, prediction file present) and the driver was restarted; the interrupted fold reran from scratch. From this restart the 10 ms pause after each training step is set to 0 (`TDMS_THROTTLE_MS=0`). It changed speed only, not the computation. The `priority` phase (variant zpnc, zpnc48) runs before the remaining `seeds` jobs; job order does not affect results.

11. **Analysis.** `s02_clip_stats.py`, `s03_recording_level.py` and `s04_tables.py` were run after the last fold (8 Dec 2026, 15:10). Totals: 310 fold processes, 0 failed, 0 retries, 16.1 h of training time.
