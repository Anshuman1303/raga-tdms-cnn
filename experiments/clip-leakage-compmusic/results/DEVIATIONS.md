# Deviations from the evaluation protocol and the reference code

1. **Chunk files reused, not rebuilt.** The CNN chunk files built by the pitch-CNN run with `01_extract_features.py` (features-only mode) were reused from `..\pitch-cnn-reevaluation\work\features\<tradition>\pitch` (the evaluation protocol allows reuse). Per-recording counts match `reference_results/cnn/chunks_index.csv` exactly. The ND results were trained on these same files. The clip counts were also recomputed from every pitch file with 01's rule (`s02_tdms_clips.py` asserts it).

2. **Python environment.** The pitch-CNN run's `.venv` was reused. It has since moved with its folder from `<pitch-CNN folder>` to `<pitch-CNN folder>`, and it runs from the new location. The TDMS reference runs used Python 3.11.5, numpy 2.4.6 and scipy 1.17.1 on another machine (`reference_results/tdms_hmd/RESULTS.md`). This run uses Python 3.12.16, numpy 2.4.3 and scipy 1.18.1 (`environment.txt`).

3. **Clip-local time column for TDMS (the evaluation protocol anticipates this).** Each clip is passed to `phase_space_emb_pitch_signal` with time column k × hop, where hop = the recording's t[1] − t[0], and the pitch values are unchanged. With absolute timestamps, τ would have been 67 for 20 HMD clips and 50 CMD clips. The time column is used only to derive the hop, so wherever absolute timestamps give τ = 68 the surface is identical. `tdms_clip_info.csv` records `tau_frames_abs`.

4. **Nearest neighbour chosen with the ported functions, using a shortlist from the matrix.** The blocked matrix formulation (checked in `distance_check.csv`) shortlists the reference clips within 1e-7·|min| + 1e-13 of the masked matrix minimum. That margin is at least 100× the largest matrix error measured, and this is asserted. The unchanged `kld_symm` / `bhattacharya` is then evaluated on the shortlist, and the reference tie rule (exact equality, `rng.choice` with `default_rng(42)`) is applied to the ported values. The decisions are therefore those of a full pairwise ported scan. In practice every shortlist had exactly one candidate and there were no ties (`tdms_nn_stats.csv`).

5. **Additional distance-check samples.** Beyond the required 10,000 random pairs, the check also covers 2,000 matrix-nearest-neighbour pairs, where cancellation error is largest, and 1,000 infinite MB entries per dataset (the ported function must also give +inf there).

6. **Clips without a TDMS** (HMD 6, CMD 39) are not in any reference set. As test clips they get prediction `<none>`: incorrect in the primary accuracy, and a miss for their true rāga in macro-F1. They cast no vote; a vote group with no votes counts as incorrect. For contamination (TDMS), only clips with a TDMS count as same-recording reference clips.

7. **NC wrapper.** `results/code/run_armA_NC.py` is a copy of `reference_code/cnn/run_armA.py`. The only changes are that folds and features come from the pseudo-recording files (`work/features_nc/`, made by `s05_cnn_nc_prep.py`: one `.npy` + meta per (mbid, fold_clip), holding that recording's chunks in that fold), and that TRAIN_PY points at `reference_code/cnn/exp1/03_train.py`. `03_train.py` is unchanged (SHA-256 checked). Pseudo-recording ids are `<mbid>__f<k>`; chunks are mapped back to (`mbid`, `chunk_index`) in `s06_cnn_collect.py`.

8. **Macro-F1 for ND** in Table 2 is chunk-level, computed by this experiment's code from the copied per-chunk predictions. The pitch-CNN report's macro-F1 is recording-level. Chunk accuracy per fold was checked against `reference_results/cnn/summary.csv`.

9. **Timing of the extra-seed estimate.** HMD seed-42 NC trained while the TDMS steps were using the CPU (about 15 minutes of overlap), which may have lengthened its measured time slightly. The estimate rule was applied to the measured time as it stands.

10. **A pause and a crash: two folds re-run.** HMD seed 42 was paused during fold 1. The processes were stopped to free all resources, and folds 1–4 were run later with `--folds 1 2 3 4`. HMD seed 242 fold 4 was cut off when its background process ended, and it was re-run alone with `--folds 4`. Every fold seeds PyTorch with seed + fold (03), so a re-run fold starts as in an uninterrupted run; cuDNN is non-deterministic in any case. Timing records were merged (`merge_fold0_timing.py`, `merge_seed242_timing.py`) so that `fold_seconds` holds training time only: the HMD seed-42 extra-seed estimate (2 × 3139 s = 1.74 h) excludes the pause and the discarded part of fold 1.

11. **p-values below double precision.** The exact McNemar p-values for TDMS MB (TC vs TD) underflow to 0 in `scipy.stats.binomtest`. `leakage_effect.csv` stores 0.0, and RESULTS.md prints "< 1e-300".

12. **Recording-level vote groups with no voting clip.** Every TDMS vote group has at least one clip with a TDMS in this run, so the rule "a group with no votes counts as incorrect" (item 6) was never applied. The `n_vote_groups` column in `summary.csv` gives the group counts.
