# DEVIATIONS — TDMS re-evaluation

This file lists every difference from the paper (Gulati et al., ISMIR 2016) or from the evaluation protocol, and why.
The evaluation protocol says: where the original code differs from the paper's values, use the original code's values and record the difference here. Most entries below follow that rule.

Original code consulted (read only; ported to Python 3, not executed):
- `https://github.com/sankalpg/Library_PythonNew` @ `076b521c020c7d0afe7239f457dc9d67074b256d`, `melodyProcessing/phaseSpaceEmbedding.py`. Feature extraction: `BatchProcessGetPhaseSpaceEmbPitchSignal`, `getPhaseSpaceEmbPitchSignal`, `get2DRagaRepresentation`, `getCentBinMapp`, `getDelayCoordinates`. Post-processing and distances: `ragaRecognitionPhaseSpaceKNN_V1`, `KLD_symm`, `Bhattacharya`.
- `https://github.com/sankalpg/experiments` @ `b1e4ac8c82a32640cf61b4b6821cdc779c8206b6`, `MotifDiscovery/RagaRecognition/ISMIR_2016/`. `ISMIR_2016_Table_Results/BestConfigs` records that Table 1's HMD numbers come from grid configs 940 (KLD_symm) and 943 (Bhattacharya): τ = 300 ms, σ = 2, α = 0.75, L1 norm, k = 1.

## A. Inputs (decided 2026-12-02)

1. **Pitch file: `.pitchSilIntrpPP`, not the raw `.pitch`.** The release has both. The authors' TDMS batch function takes the pitch extension as an argument, and the call that produced their `.phasespace_300` files is not in the public code. Two sources show the authors used `.pitchSilIntrpPP` with `.tonicFine` for this dataset: `ISMIR_2016/plotting.py` (lines 156–185, the paper's melody examples) and all four Hindustani raga-recognition configs (`motifExtractionParams/hindustani/config0–3/fileExtensions.txt`). The choice is therefore **inferred, not confirmed** from the TDMS call itself. We chose this option over `.pitch`.
2. **Tonic file: `.tonicFine`**, not `.tonic`. Same evidence and same user decision as item 1.
3. **`album_id` = `<artist folder>/<album folder>`** from the index path, not the album folder name alone. Generic album names (e.g. `Khayal`, `Classical_Vocal`) recur under different artists. Folder names alone give 146 albums; the pair gives 158, the count the evaluation protocol expects (`dataset_check.json`).
4. **`artist_id` = the artist folder** in the index path (`audio/<raga>/<artist>/<album>/…`). The release has no separate metadata file with a lead-artist field; `_info_/` holds only the path index and rāga names. This gives 56 artists, as expected.
5. **Locating feature files by MBID.** Folder names under `features/` are sanitised versions of the index paths (e.g. `&` → `_`), so each file is found by the MBID at the end of its basename. Exactly one match per MBID and extension is asserted. Some paths exceed Windows' 260-character limit, so they are opened with the `\\?\` long-path prefix.

## B. TDMS computation: original code values used instead of the evaluation protocol / the paper

6. **Silence: frame pairs are dropped if either frame is below 60 Hz** (`min_pitch = 60` in the batch call), not only at f ≤ 0. Pairs are still formed on the original frame timeline before dropping, as the evaluation protocol says.
7. **Binning: the original code's operator, not floor(120·(c mod 1200)/1200).**
   - Cents are truncated toward zero (`int()`), then taken mod 1200.
   - Each cent value r is then mapped to bin `int(np.round(r/10))`. NumPy rounds halves to even.
   - Result (`sanity_checks.json` → `original_binning`): **121 bins**, not 120. Bin 0 covers 0–5 cents and bin 120 covers 1195–1199 cents; the two are not merged. The other bins alternate between 9 and 11 cents wide (60 bins of 9, 59 of 11).
   - **Consequence for deliverables:** `tdms_features.npz` holds **121×121** surfaces, not the 120×120 named in the evaluation protocol
   - The batch call uses `range_cents=(0,1200)`; `oct_fold` must be 1, since `oct_fold=0` would raise a `KeyError` for any frame below the tonic.
8. **Gaussian smoothing: `scipy.ndimage.gaussian_filter(S, 2)` with its defaults, i.e. `mode='reflect'`, not circular (wrap) convolution.** The paper says circular. The kernel truncation (`truncate=4.0`, radius 8, 17 taps) matches the paper's and the evaluation protocol's 8σ + 1 = 17 bins.
9. **ε in KL: 1e-15 is added to both surfaces in every comparison** (`np.finfo(np.float).resolution` in `KLD_symm`), not 1e-12 added only when zero cells exist. After smoothing, 4 of 300 surfaces contain zero cells (`params.json` → `n_recordings_with_zero_cells`; per recording in `tdms_feature_info.csv`).
10. **MKL is the mean over cells, not the sum** (`np.mean(out)` in `KLD_symm`). This is a constant factor of 1/121², so nearest-neighbour rankings are unchanged; `nn_distance` values for MKL in `predictions.csv` are on the mean scale.
11. **MB re-normalises both surfaces before use** (`Bhattacharya`). They are already L1-normalised, so this has no effect beyond floating-point rounding.
12. **τ in frames:** `int(np.round(0.3 / hop))`, with the hop taken from the first two timestamps of each pitch file, as the original code does. This gives 68 frames for every recording (`params.json`), matching the protocol's rule.

## C. Evaluation and implementation

13. **Tie-breaking:** The protocol's rule is used (random choice among exactly tied nearest references, seed 42). The original code takes the first index from `np.argsort`. No exact ties occurred in any protocol (`n_tied_predictions` = 0 in `summary.csv`; also `gate_A.json`), so the rule never fired.
14. **Python 3 port.** The released code is Python 2. It was ported function by function into `code/tdms_common.py`, keeping the floating-point order of operations. The histogram is vectorised with integer counts. On 3 recordings, it was checked to be identical to a literal row-by-row port of the original loop (`sanity_checks.json`).
15. **Pitch file reader:** `pandas.read_csv(..., float_precision="round_trip")` replaces `np.loadtxt` for speed. It was asserted bit-identical to `np.loadtxt` on 2 files at every run (`02_compute_tdms.py`).
16. **Macro-F1:** `sklearn.metrics.f1_score(average="macro", zero_division=0)` over the rāgas present in the true or predicted labels. Pooled over 300 recordings, that is all 30 rāgas.
17. **Library versions differ from the 2016 originals** (numpy 2.4.6, scipy 1.17.1; see `environment.txt`).

## D. Additions beyond the evaluation protocol (nothing removed)

18. Extra result files:
    - `dataset_check.json`, `fold_sizes.csv`: counts, fold checks and the scikit-learn version.
    - `params.json`, `tdms_feature_info.csv`: per-recording files, tonic, hop, τ, pair counts and zero-cell counts.
    - `gate_A.json`: The protocol A gate.
    - `unseen_raga.csv`: unseen-rāga counts per fold.
    - `sanity_checks.json`: port check, bin layout and MKL/MB comparison.
    - `data_provenance.txt`: the dataset zip's size and SHA-256.
19. Extra columns:
    - `predictions.csv`: `raga_in_reference`, `n_reference`, `n_tied_at_min`.
    - `summary.csv`: per-fold rows for D–F (`fold` = 0–4, plus `pooled`), and columns `n_correct`, `n_unseen_raga`, `accuracy_seen_raga`, `n_test_seen_raga`, `n_tied_predictions`.
20. `contamination.csv` also has rows for B and C as a consistency check: B's same-album rate and C's same-artist rate are both 0.0%, as their definitions require. RESULTS.md reports A, D, E and F only, as the evaluation protocol asks.
21. In `predictions.csv`, the `fold` column holds the held-out unit: the MBID for A, `album_id` for B, `artist_id` for C, and fold numbers 0–4 for D–F.
