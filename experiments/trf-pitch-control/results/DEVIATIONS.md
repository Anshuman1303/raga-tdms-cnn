# DEVIATIONS

Every difference from the evaluation protocol or from the reference code, and every choice the evaluation protocol leaves open. Numbers are read from the files named.

## A. Environment

1. **Separate environment.** Run in a new WSL env `~/envs/trfpitch` (uv, Python 3.12.16), not in the Majumder env `~/envs/trf`, so that env stays unchanged. pydub (0.25.1) and imageio-ffmpeg (0.8.2, so the same ffmpeg build n9.0.2-17-g2a571b6068) are pinned to the Majumder run's versions so the clips are cut identically. Versions: `environment.txt`.
2. **Essentia version.** Essentia 2.1-beta6-dev (current pip wheel). The CompMusic pitch and tonic features that the TDMS reference code was written for were made with an older Essentia build; the exact build is not known. Not tested for effect.

## B. Pitch and tonic

3. **Pitch is the raw Melodia output, not CompMusic `.pitchSilIntrpPP`.** `tdms_common.py` sets `PITCH_EXT = ".pitchSilIntrpPP"` (CompMusic pitch with silence interpolation and post-processing). The evaluation protocol specifies only `EqualLoudness` → `PredominantPitchMelodia(frameSize=2048, hopSize=196)` with default parameters, so no interpolation or post-processing was applied: unvoiced frames are 0 Hz and are removed by the 60 Hz cut in `phase_space_emb_pitch_signal`. Not tested for effect (doing so would be outside scope).
4. **Tonic without per-artist majority vote or manual correction** (required by the evaluation protocol to be recorded). The CompMusic tonics (`.tonicFine`, used by the reference code) had both. TRF has no artist labels (Majumder `trf_artist_check.md`), and manual correction is out of scope. One `TonicIndianArtMusic` estimate (default parameters) per song, computed on the full-song mono 44.1 kHz signal without `EqualLoudness` (protocol specifies only default parameters on the full song).
5. **Resampling and downmix.** 97 of the 305 ffmpeg WAVs are 48 kHz and the rest 44.1 kHz; WAVs are mono or stereo (`clip_check.csv`). As the evaluation protocol says, every song is loaded with Essentia `MonoLoader(sampleRate=44100)`, which downmixes to mono and resamples to 44.1 kHz.
6. **How the clips are used.** Clips are re-created exactly as in the Majumder `s02_images.py` (ffmpeg `-c:a pcm_s16le`, `AudioSegment.from_wav`, `audio[c*30000:(c+1)*30000]`, clips shorter than 30 s discarded, only `c < n_clips`). The pydub clips are used to check the clip set (count 1488, every clip 30,000 ms, MD5 of each clip's PCM in `cache/clips_audio.csv`). Following the evaluation protocol, pitch is extracted on the full song and cut at the clip boundaries [c·30, (c+1)·30) s. With hop 196 at 44.1 kHz this is exactly frames [6750c, 6750(c+1)), selected with integer arithmetic.
7. **Storage.** `pitch/<song_id>.npy` holds `[time_s, f0_hz]` (float64) per frame, with time = frame index × 196/44100. Files are in the experiment folder `pitch/`, not in `results/`. `tonics.csv` is written to the experiment folder and to `results/`.

## C. TDMS

8. **Clip-local time column, so that τ = 68 frames for every clip.** `phase_space_emb_pitch_signal` (unchanged) takes the hop from the first two time stamps and sets τ = `round(0.3 / hop)`. With hop 196/44100 s, 0.3/hop is exactly 67.5. With the song's absolute time stamps, floating-point error gives 0.3/hop = 67.49999999998944 → τ = 67 for clips 1–4, and 67.5 → 68 for clip 0. Each clip is therefore passed with its own time column (k × 196/44100, k = 0…6749). The time column is used for nothing else, and f0 values are unchanged. Result: τ = 68 for all 1488 clips (`params.json`, `tdms_clip_info.csv`), as the evaluation protocol expects.
9. **Clips without a TDMS.** A TDMS is marked as not computable when no delay pair survives the 60 Hz cut (`n_pairs_kept == 0`). The ported code would otherwise divide 0 by 0 in the L1 normalisation. All 3 such clips have 0 voiced frames (`no_tdms_clips.csv`), so this matches the protocol wording. They are never in a reference set. As test clips they get `pred = "NA"` (empty `nn_*` fields) and count as incorrect. Accuracies without them: `accuracy_excl_no_tdms.csv`.
10. **Infinite MB distances are kept.** The ported `bhattacharya` has no ε. For two surfaces with no common non-zero cell it returns −log(0) = +∞: 372 of 1,101,870 pairs, involving 143 clips. No NaN occurs, and MKL (which adds ε) is finite everywhere (`distance_stats.csv`). The reference `03_evaluate.py` asserts that all distances are finite and would have stopped here. `tdms_common.py` is unchanged; +∞ is kept as the maximal distance, and the evaluation asserts instead that every test clip's nearest neighbour is at a finite distance (it always is). This only affects MB, the secondary variant.

## D. Evaluation

11. **1-NN ties.** The protocol does not specify a tie rule. The reference `03_evaluate.py` rule is used: random choice among the tied reference clips with `np.random.default_rng(42)`, one generator per (protocol, task, variant) run, test clips in `clips_index.csv` order. Tied nearest neighbours: L MKL 2, L MB 4, S MKL 13, S MB 10, each out of 2976 predictions (`nn_ties.csv`).
12. **Majority-class baseline.** The most frequent class among the clips of the fold's reference songs, counting all their clips including clips without a TDMS; ties are broken alphabetically. Computed only for S, as the evaluation protocol asks (empty for L in `summary.csv`).
13. **Metrics.** Same sklearn functions as the Majumder run. Macro-F1: `f1_score(average="macro")` over the classes in y_true ∪ y_pred, excluding the "NA" placeholder, so a clip without a TDMS counts as a miss for its true class but does not add a class. Balanced accuracy: `balanced_accuracy_score` defaults; a class with no test clips in a fold (Darbari in folds 0 and 3, as in the Majumder run) is left out of that fold's balanced accuracy.
14. **Song level.** Majority vote over the song's test-clip predictions, with ties going to the class with the smallest mean nearest-neighbour distance (protocol). Clips without a TDMS have no vote. A song with no voted clip would get "NA", but none occurs. Under L, the vote is over the song's leave-one-clip-out predictions. 303 songs have at least one clip; the 2 songs with `n_clips = 0` have no test clips.
15. **Rāga mean row (Table 2).** As in the Majumder Table 2: the mean over the 10 thaats per fold, then mean ± sample sd over the 5 folds. Chance in the mean row is the plain mean of the per-thaat chances.
16. **Paired comparison.** Majumder S4 rows are joined on (`song_id`, `clip_id`, fold, model), with the model being `thaat` or `raga:<thaat>`. TDMS S fold k = Majumder S4 fold k = test songs with `song_index == k`. True labels agree on all joined rows (asserted). Reported for MKL and MB, per thaat and pooled over the rāga models (`paired_vs_majumder.csv`). Exact McNemar test: `binomtest(min(b, c), b + c, 0.5)`, two-sided, as in the reference `03_evaluate.py`.

## E. Output files

17. **Extra rows in `summary.csv`.** For S, `fold` takes the values 0–4, `pooled`, `mean` and `sd`; for L it is `x`. An extra task `raga:mean_over_thaats` holds the Table 2 mean row (its `n_test` is empty). The columns are exactly those in the evaluation protocol
18. **Confusion matrices.** `confusion_thaat_L.csv` and `confusion_thaat_S.csv` are for MKL (primary). MB versions are in `confusion_thaat_L_MB.csv` and `confusion_thaat_S_MB.csv`. A column `NA` holds clips without a TDMS.
19. **Files beyond the protocol's list**, written so that every number in `RESULTS.md` traces to a file: `tdms_clip_info.csv`, `params.json`, `distance_stats.csv`, `nn_ties.csv`, `leakage_L.csv`, `accuracy_excl_no_tdms.csv`, `binomial_test.csv`, `sanity_distribution.csv`, `sanity_flagged_songs.csv`, `no_tdms_clips.csv`, `duplicates.csv`, `clip_check.csv`. `label_inventory.csv` has an extra column `n_sampled`.
20. **`predictions_clips.csv`** uses the literal string `NA` for clips without a TDMS. pandas reads `NA` as missing by default.

## F. Label inventory

21. Taken from the full Kaggle file list saved by the Majumder run (`work/meta/kaggle_file_list.csv`, 1103 files). Name overlaps: lower-case, replace every non-word character with a space, split on whitespace, and list pairs within a thaat sharing at least one word. Exact duplicates come from the SHA-256 values in `song_list.csv`, so only the 305 sampled files are covered (the full dataset was not downloaded), as in the Majumder check.

## G. Run problems (no effect on outputs)

22. The first two pitch-extraction runs hung after exactly n_workers × 4 songs (20 with 5 workers, 16 with 4). `ProcessPoolExecutor(max_tasks_per_child=4)` did not replace retired workers. The code was changed to `multiprocessing.Pool(maxtasksperchild=4)`, the pool used by the Majumder `s02_images.py`, and resumed. Finished songs were kept; each song is processed independently and deterministically. Details: `run_log.md`.
