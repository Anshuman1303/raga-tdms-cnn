# Fold definitions

| File | Rows | Columns |
|---|---|---|
| `folds_hmd.csv` | 300 HMD recordings | `mbid`, `raga_id`, `raga_name`, `album_id`, `artist_id`, `fold_recording`, `fold_album`, `fold_artist` |
| `folds_cmd.csv` | 480 CMD recordings | same as above |
| `clip_folds_hmd.csv` | 13,779 HMD clips | `mbid`, `chunk_index`, `raga_id`, `album_id`, `artist_id`, `fold_recording`, `fold_clip` |
| `clip_folds_cmd.csv` | 14,631 CMD clips | same as above |
| `trf_song_list.csv` | 305 TRF songs | `thaat`, `raga`, `song_index`, `song_file`, `song_id`, `n_clips`, `duration_s`, `sha256` |

## HMD and CMD

- Folds are numbered 0–4. In each rotation, fold k is the test set.
- `fold_recording`: recording-disjoint split (`StratifiedKFold` on rāga, seed 42, recordings sorted by MBID).
  `fold_album` and `fold_artist`: `StratifiedGroupKFold` with album or artist groups, seed 42.
- `album_id` is `<artist folder>/<album folder>` from the dataset's path index; `artist_id` is the artist folder.
- The three protocols of the experiments are D = `fold_recording` (recording-disjoint), E = `fold_album`
  (album-grouped) and F = `fold_artist` (artist-disjoint).
- `chunk_index` numbers the consecutive, non-overlapping 30-second clips of a recording from 0 (a final
  partial clip is dropped). Every clip gets the fold of its recording from `folds_<ds>.csv` (`fold_recording`,
  `fold_album`, `fold_artist`). `fold_clip` assigns clips to folds at random (`StratifiedKFold`, seed 42), so
  clips of one recording can fall on both sides; it is kept for completeness and is not used by the TDMS-CNN
  experiments.
- The trained models use test fold k, validation fold (k + 1) % 5 and the other three folds for training.
  The code asserts for every fold that no recording, and under E and F no album or artist, is in more than
  one of training, validation and test. TDMS 1-NN uses all four non-test folds as its reference set.

The files were built by `experiments/tdms2016-reevaluation/results/code/01_build_folds.py` (HMD),
`experiments/tdms2016-carnatic-reevaluation/results/code/01_build_folds.py` (CMD) and
`experiments/clip-leakage-compmusic/results/code/s01_clip_folds.py` (clips). Copies sit in those folders.

## TRF

- Fold k tests the songs with `song_index` = k of every rāga (song-disjoint 5-fold rotation, called S4 in
  the experiment folders).
- `sha256` identifies each audio file, so the same songs can be found in the published dataset without
  redistributing them.
- For the trained models, one training song per rāga is held out for validation, drawn with
  `np.random.default_rng(2026 + k)` (songs ordered by rāga, then `song_id`); the remaining training songs are
  used for training. The role (train, val, test) of every clip in every fold is listed in
  `experiments/tdms-cnn-trf/results/splits.csv`.

The song list was built by `experiments/majumder2025-reevaluation/results/code/s01_sample_download.py`
(copied there as `song_list.csv`).
