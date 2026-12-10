# DEVIATIONS — TDMS re-evaluation on CMD (Carnatic)

This file lists every difference from the paper (Gulati et al., ISMIR 2016), from the team's Hindustani run (`reference_code/`), or from the evaluation protocol, and why.

The method is the Hindustani run's code, unchanged. Section A lists the changes to that code, all of which the evaluation protocol allows. Section B carries over, unchanged, the Hindustani run's differences from the paper: they are properties of the shared code, and the evaluation protocol says to keep them. Sections C and D cover this run.

## A. Changes to `reference_code/`

A file-by-file diff against `reference_code/` shows only these changes. The TDMS section of `tdms_common.py` (from `# ---- TDMS (ported)` to the end: delay coordinates, binning, histogram, post-processing, MKL, MB) is byte-identical to `reference_code/`.

1. **Dataset root path:** `<COMPMUSIC_HOME>/RagaDataset/Carnatic`, passed on the command line (`run_all.py`, `01`, `02`, `04`).
   - This is the sibling `Carnatic` folder of the Hindustani run's path, from the same dataset release.
2. **Index-path layout (`tdms_common.load_index`).**
   - CMD index paths are `RagaDataset/Carnatic/audio/<raga_id>/<artist>/<album>/<recording>/<recording>`, with 8 components. HMD paths had 7 (`…/<album>/<recording>_<mbid>`).
   - The assertion now checks 8 components, and that the last two are the same recording name instead of an MBID suffix.
   - `artist_id` (component 4) and `album_id` (`<artist>/<album>`, components 4 and 5) are derived exactly as in the Hindustani run. The evaluation protocol accepts this layout (`audio/<raga>/<artist>/<album>/…`).
3. **Locating feature files (`tdms_common.locate_feature_files`).**
   - The evaluation protocol says to keep "locating feature files by MBID". That can't be done literally: CMD feature file names don't contain the MBID (HMD's did), so there is no MBID suffix to match.
   - Each file is instead located from its MBID's index path: `features/<raga_id>/<artist>/<album>/<recording>/<recording><ext>`.
   - The Hindustani version's guarantee, exactly one file per MBID and extension, is kept by two assertions. For each extension, the set of files under `features/` must equal the set of index-derived paths, so there is one file per index entry and none left over. Each requested file must exist.
   - Both assertions pass for `.pitchSilIntrpPP` and `.tonicFine` on all CMD recordings. The `\\?\` long-path handling is unchanged.
4. **Expected counts (`01_build_folds.py`):** 480 recordings, 40 rāgas, 12 per rāga. The script stops if they don't match. Albums and artists are reported in `dataset_check.json`, not asserted, as the evaluation protocol requires. The hard-coded `300` in the "every recording once" check now uses the expected count.
5. **Fold file name:** `folds_cmd.csv`, not `folds_hmd.csv`, in `01`–`04`. The columns are unchanged.
6. **Gate and paper value (`03_evaluate.py`):** threshold 84.0% (was 95.0%) and paper value 86.7% (was 97.7%), as the evaluation protocol sets. The pass rule is unchanged: MKL or MB at or above the threshold.
7. **Labels and hard-coded counts in outputs:** the `/300` progress counter (`02`), the step labels and docstring example (`run_all.py`), and an "adapted from" line in `environment.txt`.
8. **Report script (`05_make_report.py`):**
   - CMD title and data label; paper value 86.7.
   - The hard-coded 300s are replaced by counts read from the results files.
   - A Setup bullet lists these changes, as the evaluation protocol asks.
   - The dataset-check sentence says that albums and artists are reported, not checked.
   - The tie and unseen-rāga sentences and the five notes are worded so they hold for any outcome. The Hindustani wording assumed its own results, for example "reproduces", "lowers" and "the same accuracy in every protocol".
   - Every number still comes from a results file; the only typed-in number is the paper's 86.7, labelled as such.

## B. Carried over from the Hindustani run: original code's values instead of the paper / the evaluation protocol

Same code, same reasons as in the Hindustani run's DEVIATIONS.md (items 1, 2 and 6–17 there).

9. **Pitch file `.pitchSilIntrpPP` and tonic file `.tonicFine`.** This was decided for the Hindustani run, and the evaluation protocol says to keep it. Both files exist for every CMD recording (item 3).
10. **Silence:** frame pairs are dropped if either frame is below 60 Hz (`min_pitch = 60`), not only at f ≤ 0.
11. **Binning:** the original code's operator. Cents are truncated, taken mod 1200, and mapped with `int(np.round(r/10))`. This gives **121×121** surfaces, not 120×120 (`params.json` → `n_bins`; bin layout in `sanity_checks.json` → `original_binning`).
12. **Gaussian smoothing:** `scipy.ndimage.gaussian_filter(S, 2)` with its defaults (`mode='reflect'`, 17 taps), not circular convolution.
13. **ε in KL:** 1e-15 is added to both surfaces in every comparison (`KLD_symm`). On CMD, 5 of 480 surfaces contain zero cells after smoothing (`params.json` → `n_recordings_with_zero_cells`; per recording in `tdms_feature_info.csv`).
14. **MKL is the mean over cells, not the sum.** This is a constant factor, so nearest-neighbour rankings are unchanged.
15. **MB re-normalises both surfaces** before use (`Bhattacharya`). They are already L1-normalised, so this has no effect beyond rounding.
16. **τ in frames:** `int(np.round(0.3 / hop))`, with the hop taken from each pitch file. On CMD this gives **68 frames for every recording** (`params.json` → `tau_frames_values`). The pitch files' first two timestamps give a hop of 0.0044444 s for 476 recordings and 0.004444444… s for 4, which differ only in the timestamps' printed precision (`tdms_feature_info.csv` → `hop_s`); both round to 68.
17. **Tie-breaking:** The protocol's rule, a random choice among exactly tied nearest references with seed 42. The original code takes the first `np.argsort` index. On CMD, no exact ties occurred in any protocol (`n_tied_predictions` = 0 in `summary.csv` and `gate_A.json`), so the rule never fired.
18. **Python 3 port** of the authors' Python 2 code, with the histogram vectorised. It is checked against a literal row-by-row port on 3 recordings at every run (`sanity_checks.json`). The pitch reader is `pandas.read_csv(float_precision="round_trip")`, asserted bit-identical to `np.loadtxt` on 2 files at every run.
19. **Macro-F1:** `sklearn.metrics.f1_score(average="macro", zero_division=0)`.
20. **Library versions** differ from the 2016 originals (`environment.txt`).

## C. This run

21. **Software environment:** the Hindustani run's venv (`<TDMS venv>`) was reused unchanged, not rebuilt for this run. This keeps every library version identical to the Hindustani run. `environment.txt` records the venv path and its full `pip freeze`.

## D. Additions beyond the evaluation protocol (nothing removed)

22. Extra result files, as in the Hindustani run:
    - `fold_sizes.csv`
    - `tdms_feature_info.csv` (per recording: files, tonic, hop, τ, pair counts, zero cells)
    - `data_provenance.txt` (the features zip's size and SHA-256)
23. Extra columns, as in the Hindustani run:
    - `predictions.csv`: `raga_in_reference`, `n_reference`, `n_tied_at_min`. The `fold` column holds the held-out unit: the MBID for A, `album_id` for B, `artist_id` for C, and 0–4 for D–F.
    - `summary.csv`: per-fold rows for D–F, and `n_correct`, `n_unseen_raga`, `accuracy_seen_raga`, `n_test_seen_raga`, `n_tied_predictions`.
24. `contamination.csv` also has rows for B and C as a consistency check: B's same-album rate and C's same-artist rate must both be 0. RESULTS.md reports A, D, E and F, as the evaluation protocol asks.
25. `unseen_raga.csv` lists, for C, only the held-out artists with at least one unseen-rāga test recording, plus a total row. For F it lists every fold and a total.
