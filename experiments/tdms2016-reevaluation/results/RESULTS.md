# TDMS (Gulati et al., ISMIR 2016) re-evaluation under album- and artist-disjoint splits — results

## 1. Setup

- **Data:** HMD features release, `<COMPMUSIC_HOME>\RagaDataset\Hindustani`; index `_info_/path_mbid_ragaid.json`. Source archive `Indian Art Music Raga Recognition Dataset (features).zip` (3612501746 bytes, SHA-256 `a0beead5f43a745fcff272d2374d7cf0c86e7255e358dd27a9b5c744e50ba861`); the dataset's own verification report is dated `10/19/16` (`RagaDataset/report.txt`). No other version identifier ships with the release.
- **Pitch / tonic files:** `.pitchSilIntrpPP` (post-processed predominant pitch) and `.tonicFine` (fine-tuned tonic), for all recordings. Chosen to match the authors' own scripts and confirmed by the team (see DEVIATIONS.md).
- **τ:** 0.3 s = **68 frames** for every recording (hop read from each pitch file: 0.0044444, 0.004444444 s; `int(np.round(τ/hop))` as in the original code).
- **Other TDMS parameters:** α = 0.75, σ = 2 bins, 10 cents per bin, octave-folded, L1 normalisation, 1-NN; surfaces are 121×121 (original code's binning, see DEVIATIONS.md).
- **Original code:** yes. The authors' released code was ported line-by-line to Python 3 and not run as-is (it is Python 2): `sankalpg/Library_PythonNew@076b521` `melodyProcessing/phaseSpaceEmbedding.py`, with the Table-1 parameters taken from `sankalpg/experiments@b1e4ac8` `MotifDiscovery/RagaRecognition/ISMIR_2016/ISMIR_2016_Table_Results/BestConfigs` (configs 940/943). Checks: a literal per-row port of the histogram loop gives identical surfaces on 3 recordings (`sanity_checks.json`); the fast pitch reader is bit-identical to `np.loadtxt`.
- **Software:** scikit-learn 1.9.1, scipy 1.17.1, numpy 2.4.6, Python 3.11.5 (`environment.txt`).
- **Seeds:** 42 for all fold splits (`random_state`) and for the 1-NN tie-break RNG. Exact distance ties at the nearest neighbour: 0 across all protocols, so the tie rule never fired.

## 2. Dataset check

| Recordings | Rāgas | Recordings per rāga | Albums | Artists |
|---|---|---|---|---|
| 300 | 30 | 10 | 158 | 56 |

All counts match the evaluation protocol. `album_id` = `<artist folder>/<album folder>` from the index path (album folder names alone give 146 distinct values, because generic names recur across artists); `artist_id` = artist folder. All fold checks pass (`dataset_check.json`): every recording appears once, no album spans two `fold_album` values, and no artist spans two `fold_artist` values.

## 3. Table 1: Accuracy (%) by protocol

Reproduction gate (protocol A, threshold 95.0%): **PASS**.

| Protocol | MKL accuracy | MB accuracy | Macro-F1 (MKL) | n test | Fold mean ± sd (MKL) | Fold mean ± sd (MB) |
|---|---|---|---|---|---|---|
| Paper, reported LOO (Gulati et al. 2016, Table 1) | 97.7 | 97.7 | — | — | — | — |
| A: Leave-one-out | 97.7 | 97.7 | 97.6 | 300 | — | — |
| B: Leave-one-album-out | 95.7 | 95.7 | 95.6 | 300 | — | — |
| C: Leave-one-artist-out | 96.0 | 96.0 | 96.0 | 300 | — | — |
| D: Recording-disjoint 5-fold | 98.3 | 98.3 | 98.3 | 300 | 98.3 ± 1.2 | 98.3 ± 1.2 |
| E: Album-grouped 5-fold | 96.0 | 96.0 | 96.0 | 300 | 96.0 ± 2.5 | 96.0 ± 2.5 |
| F: Artist-disjoint 5-fold | 96.0 | 96.0 | 96.0 | 300 | 96.0 ± 2.5 | 96.0 ± 2.5 |

For D–F, MKL/MB accuracy is pooled over all 300 test recordings; fold mean and sample sd are over the 5 folds. Per-fold values are in `summary.csv`.

## 4. Table 2: Contamination

Percentage of test recordings with at least one recording from the same album, or by the same artist, in their reference set.

| Protocol | Same album (%) | Same artist (%) | n test |
|---|---|---|---|
| A: Leave-one-out (pooled) | 72.7 | 94.7 | 300 |
| D: Recording-disjoint 5-fold (pooled) | 63.0 | 91.0 | 300 |
| E: Album-grouped 5-fold (pooled) | 0.0 | 82.7 | 300 |
| F: Artist-disjoint 5-fold (pooled) | 0.0 | 0.0 | 300 |

Per fold:

| Protocol | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| D (album % / artist %) | 61.7 / 96.7 | 56.7 / 86.7 | 71.7 / 93.3 | 61.7 / 86.7 | 63.3 / 91.7 |
| E (album % / artist %) | 0.0 / 83.6 | 0.0 / 86.7 | 0.0 / 81.7 | 0.0 / 74.6 | 0.0 / 86.7 |
| F (album % / artist %) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

## 5. Table 3: McNemar tests

Exact binomial McNemar test, two-sided, on paired per-recording correctness (n = 300). b = correct under the first protocol only; c = correct under the second protocol only.

| Variant | Comparison | b | c | p-value |
|---|---|---|---|---|
| MKL | A vs B | 6 | 0 | 0.03125 |
| MKL | A vs C | 7 | 2 | 0.1797 |
| MKL | D vs E | 8 | 1 | 0.03906 |
| MKL | D vs F | 9 | 2 | 0.06543 |
| MB | A vs B | 6 | 0 | 0.03125 |
| MB | A vs C | 7 | 2 | 0.1797 |
| MB | D vs E | 8 | 1 | 0.03906 |
| MB | D vs F | 9 | 2 | 0.06543 |

## 6. Unseen-rāga cases in C and F

| Protocol | Test recordings whose rāga is absent from the reference set | Secondary accuracy, MKL (%) | Secondary accuracy, MB (%) |
|---|---|---|---|
| C: Leave-one-artist-out | 0 of 300 | 96.0 (n = 300) | 96.0 (n = 300) |
| F: Artist-disjoint 5-fold | 0 of 300 | 96.0 (n = 300) | 96.0 (n = 300) |

Per fold in F: fold 0: 0, fold 1: 0, fold 2: 0, fold 3: 0, fold 4: 0. In C (one fold per held-out artist), no held-out artist has any.

## 7. Notes

- Protocol A reproduces the paper's reported LOO accuracy: 293/300 correct for MKL and 293/300 for MB (97.7% each, paper 97.7%).
- MKL and MB give the same accuracy in every protocol. Their nearest neighbours differ for 1–2 test recordings per protocol, and the predicted rāga differs for 0 (`sanity_checks.json`).
- Removing same-album references from LOO (A → B) lowers MKL accuracy from 97.7% to 95.7% (b = 6, c = 0, p = 0.03125); removing same-artist references (A → C) gives 96.0%.
- At 5 folds, MKL accuracy is 98.3% recording-disjoint (D), 96.0% album-grouped (E; b = 8, c = 1, p = 0.03906) and 96.0% artist-disjoint (F; b = 9, c = 2, p = 0.06543).
- Under D, 63.0% of test recordings have a same-album and 91.0% a same-artist recording in the reference set; under E these are 0.0% and 82.7%.
