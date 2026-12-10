# Position Matters: A Position-Aware Convolutional Network on Time-Delayed Melody Surfaces for Rāga Recognition

Code, fold definitions, per-clip predictions and result tables for the paper of the same title.

## The method

A time-delayed melody surface (TDMS; Gulati et al., ISMIR 2016) is a two-dimensional histogram of a pitch
track: each cell counts how often the melody is at one pitch and, a short delay later, at another pitch, with
pitch measured in cents relative to the tonic and folded into one octave. Gulati et al. compare surfaces of
whole recordings with a 1-nearest-neighbour (1-NN) classifier. Here one surface is computed for every
30-second clip, and a small convolutional network (TDMS-CNN) is trained on the surfaces.

The surface is treated as a torus: the last pitch bin is folded into the first, giving a 120 × 120 grid of
10-cent bins, and the input is the square root of the normalised surface. The network has four blocks of
3 × 3 convolutions with circular padding (32, 64, 128 and 128 channels). It is position-aware in two ways:
four sine and cosine coordinate channels are added to the input, and the head flattens the last feature map
instead of averaging over it, so the network knows where on the pitch grid a pattern occurs, not only that it
occurs. A linear softmax model on the same input is trained as a simple learned baseline.

The models are evaluated on 30-second clips of the CompMusic Hindustani (HMD) and Carnatic (CMD) rāga datasets
under recording-disjoint, album-grouped and artist-disjoint folds, and on the TRF dataset under song-disjoint
folds (thaat, and rāga given the thaat). They are compared with TDMS 1-NN on the same clips and folds, with the
published whole-recording TDMS 1-NN, with a pitch-sequence CNN and, on TRF, with a re-run of the image-based CNN
of Majumder and Bhattacharya (2025). Ablations, one-dimensional inputs and shifted tonics test which parts of
the design matter.

## Contents

```
folds/                      fold definitions (see folds/README.md)
experiments/<name>/results/
    code/                   scripts that produced the results
    RESULTS.md              setup, tables and notes for that experiment
    DEVIATIONS.md           choices not fixed in advance, and why
    *.csv, *.csv.gz, *.json summary tables, paired tests and per-clip predictions
tools/
    paper_numbers.py        regenerates every number in the paper from experiments/*/results/
    numbers.tex, numbers.md the generated macros and the ledger (each number, its file and how it is obtained)
    setup_reference_dirs.py prepares the folders the baseline experiments read (see below)
```

## Experiments

TDMS-CNN experiments:

| Folder | What it does | Results in the paper |
|---|---|---|
| `tdms-cnn-pilot` | TDMS 1-NN on clips under D, E, F; setting selection (protocol D validation folds); TDMS-CNN and linear softmax, seed 42; late fusion | Clip and recording accuracy (seed 42, TDMS 1-NN clip rows) |
| `tdms-cnn-robustness` | Seeds 142 and 242, ablations, recording-level comparison with whole-recording TDMS 1-NN | Clip and recording accuracy, ablations |
| `tdms-cnn-checks` | Check 1: one-dimensional inputs (surface marginal, pitch histogram). Check 2: tonic shifted by s bins | One-dimensional input, tonic shift (table and figure) |
| `tdms-cnn-trf` | TDMS-CNN and linear softmax on the TRF clips, song-disjoint folds, thaat and rāga within thaat | TRF results |

Protocols: D = recording-disjoint, E = album-grouped, F = artist-disjoint (columns `fold_recording`,
`fold_album`, `fold_artist` of `folds/folds_<ds>.csv`).

Baselines (copied from the evaluation runs they come from; each folder keeps only the files the TDMS-CNN code
and the paper's numbers read, with its RESULTS.md, DEVIATIONS.md, environment.txt and code):

| Folder | Contents |
|---|---|
| `tdms2016-reevaluation`, `tdms2016-carnatic-reevaluation` | Whole-recording TDMS 1-NN (MKL and MB distances) on the HMD and CMD folds: `predictions.csv`, `summary.csv`, `contamination.csv`, fold files, dataset counts; the TDMS code (`tdms_common.py`, a Python 3 port of the authors' code) |
| `clip-leakage-compmusic` | Per-clip TDMS surfaces (code) and clip-level TDMS 1-NN, MKL and MB: `predictions_tdms.csv` (protocol D; E and F are in `tdms-cnn-pilot/results/predictions_tdms.csv`), `clip_folds_<ds>.csv`, `tdms_clip_info.csv`, `distance_check.csv`, `tdms_params.json` |
| `pitch-cnn-reevaluation` | Pitch-sequence CNN on the same folds: `predictions_chunks.csv` (clips), `predictions_recordings.csv`, `summary.csv`, `seeds_summary.csv`, `chunks_index.csv` |
| `majumder2025-reevaluation` | Image-based CNN of Majumder and Bhattacharya re-run on TRF, original and song-disjoint (S4) splits: `predictions_clips.csv`, `predictions_songs.csv`, `summary.csv`, `song_list.csv` |
| `trf-pitch-control` | TDMS 1-NN on the same TRF clips and song-disjoint folds: `predictions_clips.csv`, `predictions_songs.csv`, `summary.csv`, `clips_index.csv`, `tdms_clip_info.csv`, `label_inventory.csv` |

All baseline predictions used in the paper are in this repository: TDMS 1-NN clip predictions on the HMD and
CMD folds (MKL and MB), the pitch CNN's predictions and summary, the whole-recording TDMS 1-NN predictions,
and the image-CNN and TDMS 1-NN predictions on TRF. The RESULTS.md files of the baseline folders describe
their full runs and may name files that are not copied here.

## Data

The datasets are not included. Download them from their publishers:

- **HMD and CMD:** Indian Art Music Rāga Recognition Dataset, features release (predominant pitch and tonic
  files), Zenodo record 7278506. `experiments/pitch-cnn-reevaluation/results/code/exp1/00_download.py`
  downloads it and checks its MD5.
- **TRF:** Thaat and Raga Forest dataset, S. Majumder and A. Bhattacharya, IEEE DataPort, 2024,
  doi:10.21227/0xtb-fn23. The runs used the authors' Kaggle copy,
  `suryamajumder/thaat-and-raga-forest-trf-dataset`, which needs a Kaggle API token in `~/.kaggle/`.
  `folds/trf_song_list.csv` lists the SHA-256 of every song used.

## Running the code

Every experiment uses the same layout: scripts in `experiments/<name>/results/code/`, outputs in
`experiments/<name>/results/`, and large intermediate files (surfaces, distance matrices, network inputs,
trained runs) in `experiments/<name>/work/` or `cache/` (not included). Run the scripts from their `code/`
folder or give their full path; they find the other folders relative to their own location. Data paths are
set with two environment variables:

- `COMPMUSIC_HOME`: folder that holds `RagaDataset/` from the features release (default `~/mir_datasets/compmusic_raga`).
- `TRF_WORK`: working folder of the TRF runs, where the sampled audio is stored (default
  `experiments/majumder2025-reevaluation/work`).

### 1. Inputs: per-clip TDMS surfaces

The TDMS-CNN experiments start from per-clip surfaces and distance matrices that are not stored (several GB).
They are regenerated by the baseline code:

```
python tools/setup_reference_dirs.py      # once: copies TDMS code, folds and results into reference_*/ folders
```

- **CompMusic:** in `experiments/clip-leakage-compmusic/results/code/`, run `s00_environment.py`,
  `s01_clip_folds.py`, `s02_tdms_clips.py` and `s03_distances.py` (and `s04_eval_tdms.py` for the clip-level
  TDMS 1-NN predictions). They write `work/tdms_<ds>.npy`, `work/ok_index_<ds>.npy` and
  `work/dist_<ds>_<MKL|MB>.npy`. `s01_clip_folds.py` checks the clips against the pitch CNN's chunk files, so
  run `exp1/01_extract_features.py` of `pitch-cnn-reevaluation` first (see that folder's RESULTS.md), or keep
  the stored `clip_folds_<ds>.csv` and start at `s02_tdms_clips.py`.
- **TRF** (Linux or WSL): `bash results/code/run.sh <script>` in `experiments/majumder2025-reevaluation/` for
  `s01_sample_download.py` (samples and downloads the audio), then in `experiments/trf-pitch-control/` for
  `s00_environment.py` to `s03_evaluate.py`. They write `results/tdms_clips.npz` and `cache/dist_<MKL|MB>.npy`.

### 2. TDMS-CNN experiments (in order; each in its `results/code/` folder)

1. **Pilot** (`tdms-cnn-pilot`):
   `s00_tdms_baseline.py`, `s01_prepare_inputs.py`, `run_all.py --phase select`, `s02_select.py`,
   `run_all.py --phase final --settings hmd:lin_wd1e-1,cnn_wd1e-4_do0.3 cmd:lin_wd1e-1,cnn_wd1e-4_do0.3 --protocols F E`
   (the settings selected in `selection.csv`), `s03_fusion.py`, `s04_stats.py`.
2. **Robustness** (`tdms-cnn-robustness`): `s01_copy_seed42.py`, `run_all.py`, `s02_clip_stats.py`,
   `s03_recording_level.py`, `s04_tables.py`.
3. **Checks** (`tdms-cnn-checks`): `c00_marginals.py`, `c01_pitch_hist.py` (reads the pitch files from
   `COMPMUSIC_HOME`), then `resume.cmd` (Windows; runs `run_gpu.py --phases c2 c2eval h3sel`, `c03_select.py`,
   `run_gpu.py --phases h3final`, and in parallel `cpu_all.cmd`: `run_cpu.py` and `c2_shift_tdms.py`), then
   `c04_nn1d.py`, `c05_compile.py`, `c06_tables.py`. On other systems run the same commands in that order.
4. **TRF** (`tdms-cnn-trf`): `s00_tdms_check.py`, `s01_prepare_inputs.py`, `run_all.py --device cpu`
   (the reported runs used the CPU), `s02_stats.py`, `s03_tables.py`.

The GPU drivers take a lock file, `experiments/gpu.lock`, so that only one training process uses the GPU at a
time; they also read the GPU temperature with `nvidia-smi`.

### Environment

The TDMS-CNN experiments, the pitch CNN and the clip-level TDMS ran with Python 3.12.16, torch 2.11.0+cu128
(CUDA 12.8), numpy 2.4.3, scipy 1.18.1, scikit-learn 1.9.1 and pandas 3.0.6 (matplotlib 3.10.8 for the figure
of the checks), on Windows 11 with an NVIDIA GeForce RTX 5070 Laptop GPU. The TRF audio steps ran in WSL with
essentia. `results/environment.txt` in each folder lists the exact interpreter, packages and hardware. cuDNN was
not made deterministic, so retrained CNN results can differ slightly from the tables.

## Regenerating the paper's numbers

```
python tools/paper_numbers.py
```

This reads the result files in `experiments/*/results/` and writes `tools/numbers.tex` (one LaTeX macro per
number in the paper) and `tools/numbers.md` (the ledger). `--compare <numbers.tex>` additionally checks the
macros against another copy of the file.

## Not included

The datasets and TRF audio; per-clip TDMS surfaces, distance matrices and network inputs (`*.npy`, `*.npz`,
including `trf-pitch-control/results/tdms_clips.npz`, 125 MB); trained model weights and per-fold
probability files. All of these are regenerated by the scripts.

Paths in the reports are written relative to the repository root. Comments and local paths in the scripts
were edited after the runs, so the SHA-256 values in some `environment.txt` files describe the files as they
were run.

## Licence

- **Code:** GNU Affero General Public License v3.0 or later (`LICENSE`). The TDMS functions are a Python 3
  port of the authors' code (github.com/sankalpg/Library_PythonNew and github.com/sankalpg/experiments,
  AGPL-3.0). The image-CNN pipeline follows the authors' notebook
  (github.com/SuryaMajumder/Thaat_and_Raga_Identification, GPL-3.0); GPL-3.0 and AGPL-3.0 code may be
  combined (section 13 of each licence).
- **Fold files, predictions and result tables** (`folds/`, `experiments/*/results/*.csv`, `*.csv.gz`, `*.json`,
  `*.md`, `*.txt`, `tools/numbers.*`): Creative Commons Attribution 4.0 International (CC BY 4.0, `LICENSE-data`).

## Citation

If you use the code, folds or predictions, please cite the paper:

```
[Citation will be added when the paper is published.]
```
