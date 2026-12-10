# TDMS (Gulati et al., ISMIR 2016) re-evaluation on the Carnatic dataset (CMD) under album- and artist-disjoint splits — results

## 1. Setup

- **Data:** CMD features release, `<COMPMUSIC_HOME>\RagaDataset\Carnatic`; index `_info_/path_mbid_ragaid.json`. Source archive `Indian Art Music Raga Recognition Dataset (features).zip` (3612501746 bytes, SHA-256 `a0beead5f43a745fcff272d2374d7cf0c86e7255e358dd27a9b5c744e50ba861`); the dataset's own verification report is dated `10/19/16` (`RagaDataset/report.txt`). No other version identifier ships with the release.
- **Pitch / tonic files:** `.pitchSilIntrpPP` (post-processed predominant pitch) and `.tonicFine` (fine-tuned tonic), for all recordings: the same choice as the Hindustani run.
- **τ:** 0.3 s = **68 frames** (hop read from each pitch file: 0.0044444, 0.004444444 s; `int(np.round(τ/hop))` as in the original code; per recording in `tdms_feature_info.csv`).
- **Other TDMS parameters:** α = 0.75, σ = 2 bins, 10 cents per bin, octave-folded, L1 normalisation, 1-NN; surfaces are 121×121 (original code's binning). Identical to the Hindustani run.
- **Changes to the reference code** (`reference_code/`, the team's Hindustani run; details and reasons in DEVIATIONS.md §A): the dataset root path; the index-path layout and feature-file lookup (CMD index paths have one more folder level, and CMD feature file names do not contain the MBID, so files are located from the index path instead of the MBID suffix); the expected dataset counts (albums and artists reported, not asserted); the fold file name `folds_cmd.csv`; the gate threshold and the paper's value; HMD labels and hard-coded recording counts in outputs and in this report. The TDMS computation, parameters, distances and classifier are unchanged.
- **Original code:** the authors' released code, ported line-by-line to Python 3 by the Hindustani run and not run as-is (it is Python 2): `sankalpg/Library_PythonNew@076b521` `melodyProcessing/phaseSpaceEmbedding.py`, with the Table-1 parameters from `sankalpg/experiments@b1e4ac8` `MotifDiscovery/RagaRecognition/ISMIR_2016/ISMIR_2016_Table_Results/BestConfigs` (configs 940/943). Checks: a literal per-row port of the histogram loop gives identical surfaces on 3 CMD recordings (`sanity_checks.json`); the fast pitch reader is bit-identical to `np.loadtxt`.
- **Software:** scikit-learn 1.9.1, scipy 1.17.1, numpy 2.4.6, Python 3.11.5 (`environment.txt`).
- **Seeds:** 42 for all fold splits (`random_state`) and for the 1-NN tie-break RNG. Exact distance ties at the nearest neighbour: 0 across all protocols, so the tie rule never fired.

## 2. Dataset check

| Recordings | Rāgas | Recordings per rāga | Albums | Artists |
|---|---|---|---|---|
| 480 | 40 | 12 | 183 | 64 |

Recordings, rāgas and recordings per rāga match the evaluation protocol. Albums and artists were not known in advance and are reported, not checked. `album_id` = `<artist folder>/<album folder>` from the index path (album folder names alone give 86 distinct values, because generic names recur across artists); `artist_id` = artist folder. All fold checks pass (`dataset_check.json`): every recording appears once, no album spans two `fold_album` values, and no artist spans two `fold_artist` values.

## 3. Table 1: Accuracy (%) by protocol

Reproduction gate (protocol A, threshold 84.0% for MKL or MB): **PASS**.

| Protocol | MKL accuracy | MB accuracy | Macro-F1 (MKL) | n test | Fold mean ± sd (MKL) | Fold mean ± sd (MB) |
|---|---|---|---|---|---|---|
| Paper, reported LOO (Gulati et al. 2016, Table 1) | 86.7 | 86.7 | — | — | — | — |
| A: Leave-one-out | 86.7 | 86.7 | 86.6 | 480 | — | — |
| B: Leave-one-album-out | 87.1 | 87.1 | 87.1 | 480 | — | — |
| C: Leave-one-artist-out | 86.2 | 86.2 | 86.2 | 480 | — | — |
| D: Recording-disjoint 5-fold | 86.9 | 86.7 | 86.6 | 480 | 86.9 ± 3.6 | 86.7 ± 3.4 |
| E: Album-grouped 5-fold | 86.0 | 86.0 | 86.0 | 480 | 86.0 ± 2.2 | 86.0 ± 2.2 |
| F: Artist-disjoint 5-fold | 85.4 | 85.4 | 85.2 | 480 | 85.4 ± 2.8 | 85.4 ± 2.8 |

For D–F, MKL/MB accuracy is pooled over all 480 test recordings; fold mean and sample sd are over the 5 folds. Per-fold values are in `summary.csv`. Accuracies are over all test recordings, including any whose rāga is absent from the reference set (section 6).

## 4. Table 2: Contamination

Percentage of test recordings with at least one recording from the same album, or by the same artist, in their reference set.

| Protocol | Same album (%) | Same artist (%) | n test |
|---|---|---|---|
| A: Leave-one-out (pooled) | 89.0 | 96.2 | 480 |
| D: Recording-disjoint 5-fold (pooled) | 85.6 | 95.2 | 480 |
| E: Album-grouped 5-fold (pooled) | 0.0 | 85.4 | 480 |
| F: Artist-disjoint 5-fold (pooled) | 0.0 | 0.0 | 480 |

Per fold:

| Protocol | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| D (album % / artist %) | 84.4 / 94.8 | 88.5 / 90.6 | 90.6 / 95.8 | 77.1 / 96.9 | 87.5 / 97.9 |
| E (album % / artist %) | 0.0 / 94.8 | 0.0 / 83.3 | 0.0 / 77.1 | 0.0 / 90.6 | 0.0 / 81.2 |
| F (album % / artist %) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

## 5. Table 3: McNemar tests

Exact binomial McNemar test, two-sided, on paired per-recording correctness (n = 480). b = correct under the first protocol only; c = correct under the second protocol only.

| Variant | Comparison | b | c | p-value |
|---|---|---|---|---|
| MKL | A vs B | 0 | 2 | 0.5 |
| MKL | A vs C | 5 | 3 | 0.7266 |
| MKL | D vs E | 10 | 6 | 0.4545 |
| MKL | D vs F | 13 | 6 | 0.1671 |
| MB | A vs B | 0 | 2 | 0.5 |
| MB | A vs C | 5 | 3 | 0.7266 |
| MB | D vs E | 9 | 6 | 0.6072 |
| MB | D vs F | 12 | 6 | 0.2379 |

## 6. Unseen-rāga cases in C and F

| Protocol | Test recordings whose rāga is absent from the reference set | Secondary accuracy, MKL (%) | Secondary accuracy, MB (%) |
|---|---|---|---|
| C: Leave-one-artist-out | 0 of 480 | 86.2 (n = 480) | 86.2 (n = 480) |
| F: Artist-disjoint 5-fold | 0 of 480 | 85.4 (n = 480) | 85.4 (n = 480) |

Secondary accuracy is over test recordings whose rāga is present in the reference set; the primary accuracy (Table 1) is over all of them. Per fold in F: fold 0: 0, fold 1: 0, fold 2: 0, fold 3: 0, fold 4: 0. In C (one fold per held-out artist), no held-out artist has any.

## 7. Notes

- Protocol A: 416/480 correct for MKL (86.7%) and 416/480 for MB (86.7%); the paper reports 86.7% for both.
- MKL and MB give the same accuracy in every protocol except D, where they differ by 1 correct prediction (0.2 points). Their nearest neighbours differ for 3–6 test recordings per protocol, and the predicted rāga differs in 1 test case summed over the six protocols (`sanity_checks.json`).
- MKL accuracy is 86.7% under leave-one-out (A), 87.1% when same-album references are removed (B; b = 0, c = 2, p = 0.5) and 86.2% when same-artist references are removed (C; b = 5, c = 3, p = 0.7266).
- At 5 folds, MKL accuracy is 86.9% recording-disjoint (D), 86.0% album-grouped (E; D vs E b = 10, c = 6, p = 0.4545) and 85.4% artist-disjoint (F; D vs F b = 13, c = 6, p = 0.1671).
- Under D, 85.6% of test recordings have a same-album and 95.2% a same-artist recording in the reference set; under E these are 0.0% and 85.4%.
