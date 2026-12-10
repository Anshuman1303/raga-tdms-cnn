# Composition overlap between test and reference recordings (HMD and CMD)

Analysis of existing predictions only; no model was trained. Folds, predictions and accuracies are those of `experiments/tdms-cnn-pilot/results/` and `experiments/tdms-cnn-robustness/results/` (protocols D = recording-disjoint, E = album-grouped, F = artist-disjoint; 5 folds). Deviations and definitions are in `DEVIATIONS.md`; code in `code/`.

## Question

When test fold k is held out, does a test recording perform a composition (Carnatic kriti, varnam or other fixed song; Hindustani bandish) that is also performed in a recording of the reference set (the other four folds: training plus validation for the TDMS-CNN, the whole reference set for TDMS 1-NN)? And are such "seen composition" recordings classified more accurately?

## Method

1. **Composition identity.** Every recording MBID was looked up on the MusicBrainz web service (`/ws/2/recording/<mbid>?inc=work-rels&fmt=json`, 780 requests, one at a time, at most one per second, 10 Dec 2026), and each linked work was fetched once (588 works). Raw responses are cached in `experiments/tdms-cnn-composition/work/mb_cache/`; a compact extract (recording title, length, linked works with relation type and attributes; work title, type, attributes and artist relations) is in `musicbrainz/musicbrainz_extract.json`, from which the whole analysis reruns offline (`OFFLINE=1 DATA=<dataset folder> sh code/run_all.sh`; verified to give byte-identical CSVs). All 780 recording lookups returned status 200.
2. **Composition keys** (`code/c02_build_works.py`). A recording's keys are (a) the MusicBrainz work IDs linked to it, scoped to the rāga, except works with a generic title (three CMD works: "Thillana", "Ragam Tanam Pallavi", "Kedaragaula Ragam"), and (b) title keys, scoped to the rāga, from the folder title and from each linked work title. Titles are split into segments (" and ", "__", " - ", ",", ":", brackets), normalised (lower case, diacritics stripped, every non-letter removed), and segments consisting only of rāga names, form, tempo and tāla words, track numbers or section names ("Alap", "Tarana", "Varnam", "Tillana", "Ragam Tanam Pallavi", "Viruttam" and so on) are treated as generic and dropped. In HMD the rāga-name words are also removed from the key, because folder titles routinely carry the rāga name. A *phonetic* key additionally removes the letter h, collapses doubled letters, maps ee→i, oo→u, w→v, z→j, q→k and drops a word-final a.
3. **Definitions of a shared composition** (all reported):
   - `mb_only`: a shared MusicBrainz work ID within the rāga;
   - `mb_title_strict` (**primary**): a shared work ID or a shared strict title key within the rāga;
   - `mb_title_phon`: a shared work ID or a shared phonetic title key within the rāga;
   - `mb_title_reviewed`: as `mb_title_phon`, with 61 reviewed pairs of phonetic keys (46 CMD, 15 HMD; `code/manual_equivalences.csv`) treated as the same composition. The pairs were chosen by reading the 102 candidate pairs in `near_title_candidates.csv` (similarity ≥ 0.6 or one key contained in the other) and keeping only clear spelling variants, word splits and shortened titles of one composition (for example "Raien Ka Sapna" / "Rain Ka Sapna", two MusicBrainz work entries for one bandish; "Minalocana" / "Minalochana Brova"). Uncertain pairs were not kept.
4. **Overlap** (`code/c03_overlap_accuracy.py`). For each dataset, protocol and test fold, a test recording is "seen" if any recording outside the test fold shares a key with it. A recording with no key at all is "unidentified"; it counts as not seen.
5. **Accuracy.** TDMS-CNN clip accuracy (per clip, the mean of `correct` over seeds 42, 142, 242), TDMS-CNN recording accuracy (clip majority vote, mean over seeds), TDMS 1-NN clip accuracy (MB and MKL; clips without a TDMS count as incorrect). Seen is compared with (i) all other test recordings ("not seen") and (ii) identified test recordings whose keys are not in the reference set ("identified unseen"). 95% intervals: recordings resampled with replacement within each group, 10,000 draws, a new `numpy.random.default_rng(0)` for each comparison, percentile interval; clip metrics are recomputed as total correct over total clips of the resampled recordings. The full-set accuracies reproduce the published values (`check_full_set_accuracy.csv`: e.g. TDMS-CNN clip HMD D 81.64, CMD D 66.72; TDMS 1-NN MKL HMD D 59.576167, MB 65.244212).

## Main findings

1. **Coverage.** MusicBrainz links a work to 199 of 300 HMD recordings (66.3%) and 397 of 480 CMD recordings (82.7%; 394, 82.1%, after removing the three generic works). Title fallback identifies 3 more HMD and 81 more CMD recordings. No composition could be identified for 98 HMD recordings (32.7%), whose titles name only the rāga and the form (e.g. "Raga Yaman", "Raga Todi - Khyal in Vilambit Teental"), and for 5 CMD recordings (1.0%). HMD recordings often perform two or more bandishes (96 recordings have 2 to 4 linked works).
2. **Overlap exists in both datasets and survives artist-disjoint splitting in CMD.** With the primary definition, 30.0% (D), 28.8% (E) and 30.0% (F) of CMD test recordings share a composition with the reference set; in HMD 16.0%, 15.7% and 11.7%. With the reviewed equivalences, CMD 37.5%, 36.9%, 38.1% and HMD 22.0%, 21.7%, 17.0%. In CMD the same kritis are sung by many artists, so grouping by album or artist barely changes the overlap; in HMD part of the overlap is the same artist singing the same bandish again (20 of the 48 seen recordings under D have a same-artist partner), which protocol F removes. These are lower bounds: missing MusicBrainz links, duplicate MusicBrainz works and the 98 unidentified HMD recordings are not counted.
3. **HMD: seen compositions are classified somewhat more accurately; CMD: they are not.** Primary definition, seen minus not seen, TDMS-CNN clip accuracy: HMD +4.4 [0.5, 8.2] (D), +6.7 [3.1, 10.3] (E), +6.4 [2.7, 10.2] (F); CMD −5.5 [−10.2, −0.8], −5.7 [−10.4, −1.0], −2.0 [−6.3, 2.3]. TDMS 1-NN shows larger HMD differences (MB +12.9, +11.2, +8.1). In HMD part of the difference comes from the unidentified recordings in the "not seen" group: against identified unseen recordings the TDMS-CNN clip difference is +2.5 [−1.8, 6.5], +4.5 [0.6, 8.5], +5.1 [1.0, 9.2] (primary) and +0.9 [−3.3, 5.1], +2.1 [−2.0, 6.3], +4.1 [0.0, 8.6] (reviewed). In CMD, with the reviewed equivalences, the TDMS-CNN difference is −2.3 [−6.8, 2.2], −2.1 [−6.3, 2.2], +0.4 [−3.8, 4.6].
4. **Removing seen-composition recordings changes overall accuracy by about one to three points or less.** TDMS-CNN clip accuracy, full set → seen removed (primary): HMD 81.6 → 80.8 (D), 80.5 → 79.1 (E), 79.0 → 78.0 (F); CMD 66.7 → 68.4, 66.8 → 68.5, 66.1 → 66.7. Recording vote: HMD 98.3 → 98.0, 97.1 → 96.6, 96.6 → 96.1; CMD 92.2 → 92.4, 92.6 → 92.9, 91.2 → 91.2. TDMS 1-NN MB clip: HMD 65.2 → 62.7, 64.1 → 61.8, 61.2 → 59.8; CMD 49.4 → 51.0, 49.4 → 50.4, 48.9 → 49.1. The reviewed definition gives similar values (tables below).
5. **Interpretation limits.** Seen and not-seen recordings differ in more than composition: seen recordings come from 17–21 HMD rāgas and 37–38 CMD rāgas (reviewed definition), and rāga difficulty, recording length and artist are not controlled, so the differences are associations, not effects of composition overlap. The HMD seen group is small (35 to 66 recordings). Intervals cover recording sampling only; seed variation of the TDMS-CNN is averaged out, not included.
6. **Possible re-releases.** Among the 18 same-artist pairs sharing a composition (`same_artist_composition_pairs.csv`), two have MusicBrainz lengths within 4% of each other on different albums (Bhimsen Joshi, Puriyā dhanaśrī, 833 s and 836 s; Kaustuv Kanti Ganguli, Śrī, 3970 s and 3819 s) and may be the same performance released twice. This was not checked on the audio.

## Coverage

| Dataset | Recordings | MusicBrainz work link | Title only (non-generic) | No composition identified |
|---|---|---|---|---|
| HMD | 300 | 199 (66.3%) | 3 (1.0%) | 98 (32.7%) |
| CMD | 480 | 394 (82.1%) | 81 (16.9%) | 5 (1.0%) |

## Repeated compositions

Distinct keys in a dataset, keys carried by two or more recordings, and recordings that share at least one key with another recording of the same dataset and rāga (`repeated_compositions.csv`). Work IDs and title keys are counted separately, so one composition usually carries several keys (its work ID and the title keys of its work title and folder title); the key counts are therefore not counts of compositions. The number of distinct MusicBrainz works linked to two or more recordings of the same rāga is 27 in HMD and 58 in CMD (`mb_only` rows). The CMD count includes "Ekkalathillum", which is linked to two Pūrvīkaḷyāṇi recordings and one Nāṭakurinji recording; only the two Pūrvīkaḷyāṇi recordings count as sharing it.

| Dataset | Definition | Distinct keys | Keys in 2+ recordings (work IDs / title keys) | Recordings sharing a key |
|---|---|---|---|---|
| HMD | mb_only | 270 | 27 (27 / 0) | 50 of 300 |
| HMD | mb_title_strict | 564 | 54 (27 / 27) | 50 of 300 |
| HMD | mb_title_phon | 560 | 54 (27 / 27) | 50 of 300 |
| HMD | mb_title_reviewed | 545 | 61 (27 / 34) | 68 of 300 |
| CMD | mb_only | 316 | 58 (58 / 0) | 138 of 480 |
| CMD | mb_title_strict | 810 | 136 (58 / 78) | 160 of 480 |
| CMD | mb_title_phon | 785 | 136 (58 / 78) | 170 of 480 |
| CMD | mb_title_reviewed | 739 | 149 (58 / 91) | 201 of 480 |

## Overlap (pooled over the five test folds)

Identified = test recordings with at least one key. Seen = test recordings sharing a key with the reference set. Last column: seen recordings with at least one reference partner by the same artist. File: `overlap_by_protocol.csv`; per recording: `seen_by_recording.csv`.

| Dataset | Definition | Protocol | Test recordings | Identified | Seen | Seen % (all) | Seen % (of identified) | Seen with a same-artist partner |
|---|---|---|---|---|---|---|---|---|
| CMD | mb_only | D | 480 | 394 | 125 | 26.0 | 31.7 | 8 |
| CMD | mb_only | E | 480 | 394 | 120 | 25.0 | 30.5 | 6 |
| CMD | mb_only | F | 480 | 394 | 122 | 25.4 | 31.0 | 0 |
| HMD | mb_only | D | 300 | 199 | 48 | 16.0 | 24.1 | 20 |
| HMD | mb_only | E | 300 | 199 | 47 | 15.7 | 23.6 | 16 |
| HMD | mb_only | F | 300 | 199 | 35 | 11.7 | 17.6 | 0 |
| CMD | mb_title_phon | D | 480 | 475 | 151 | 31.5 | 31.8 | 8 |
| CMD | mb_title_phon | E | 480 | 475 | 150 | 31.2 | 31.6 | 6 |
| CMD | mb_title_phon | F | 480 | 475 | 154 | 32.1 | 32.4 | 0 |
| HMD | mb_title_phon | D | 300 | 202 | 48 | 16.0 | 23.8 | 20 |
| HMD | mb_title_phon | E | 300 | 202 | 47 | 15.7 | 23.3 | 16 |
| HMD | mb_title_phon | F | 300 | 202 | 35 | 11.7 | 17.3 | 0 |
| CMD | mb_title_reviewed | D | 480 | 475 | 180 | 37.5 | 37.9 | 10 |
| CMD | mb_title_reviewed | E | 480 | 475 | 177 | 36.9 | 37.3 | 8 |
| CMD | mb_title_reviewed | F | 480 | 475 | 183 | 38.1 | 38.5 | 0 |
| HMD | mb_title_reviewed | D | 300 | 202 | 66 | 22.0 | 32.7 | 22 |
| HMD | mb_title_reviewed | E | 300 | 202 | 65 | 21.7 | 32.2 | 18 |
| HMD | mb_title_reviewed | F | 300 | 202 | 51 | 17.0 | 25.2 | 0 |
| CMD | mb_title_strict | D | 480 | 475 | 144 | 30.0 | 30.3 | 8 |
| CMD | mb_title_strict | E | 480 | 475 | 138 | 28.8 | 29.1 | 6 |
| CMD | mb_title_strict | F | 480 | 475 | 144 | 30.0 | 30.3 | 0 |
| HMD | mb_title_strict | D | 300 | 202 | 48 | 16.0 | 23.8 | 20 |
| HMD | mb_title_strict | E | 300 | 202 | 47 | 15.7 | 23.3 | 16 |
| HMD | mb_title_strict | F | 300 | 202 | 35 | 11.7 | 17.3 | 0 |

## Accuracy (%), primary definition, seen vs not seen

n = test recordings. "All" = full test set; "Seen removed" = accuracy over the not-seen recordings. Differences in points with 95% recording-bootstrap intervals. File: `accuracy_seen_unseen.csv` (all definitions and both comparisons; group intervals in columns `seen_ci_*`, `unseen_ci_*`).

| Dataset | Protocol | Metric | n seen / unseen | Seen | Unseen | Seen − unseen [95% CI] | All | Seen removed |
|---|---|---|---|---|---|---|---|---|
| CMD | D | TDMS-CNN clip (seed mean) | 144 / 336 | 63.0 | 68.4 | -5.5 [-10.2, -0.8] | 66.7 | 68.4 |
| CMD | E | TDMS-CNN clip (seed mean) | 138 / 342 | 62.7 | 68.5 | -5.7 [-10.4, -1.0] | 66.8 | 68.5 |
| CMD | F | TDMS-CNN clip (seed mean) | 144 / 336 | 64.7 | 66.7 | -2.0 [-6.3, 2.3] | 66.1 | 66.7 |
| CMD | D | TDMS-CNN recording vote (seed mean) | 144 / 336 | 91.7 | 92.4 | -0.7 [-5.9, 3.9] | 92.2 | 92.4 |
| CMD | E | TDMS-CNN recording vote (seed mean) | 138 / 342 | 92.0 | 92.9 | -0.9 [-5.7, 3.5] | 92.6 | 92.9 |
| CMD | F | TDMS-CNN recording vote (seed mean) | 144 / 336 | 91.4 | 91.2 | 0.3 [-4.8, 5.1] | 91.2 | 91.2 |
| CMD | D | TDMS 1-NN MB clip | 144 / 336 | 45.9 | 51.0 | -5.2 [-10.1, -0.2] | 49.4 | 51.0 |
| CMD | E | TDMS 1-NN MB clip | 138 / 342 | 46.7 | 50.4 | -3.7 [-8.9, 1.6] | 49.4 | 50.4 |
| CMD | F | TDMS 1-NN MB clip | 144 / 336 | 48.3 | 49.1 | -0.8 [-5.7, 4.2] | 48.9 | 49.1 |
| CMD | D | TDMS 1-NN MKL clip | 144 / 336 | 41.9 | 46.1 | -4.3 [-9.1, 0.5] | 44.8 | 46.1 |
| CMD | E | TDMS 1-NN MKL clip | 138 / 342 | 41.8 | 45.7 | -3.9 [-8.8, 1.1] | 44.6 | 45.7 |
| CMD | F | TDMS 1-NN MKL clip | 144 / 336 | 43.8 | 44.4 | -0.6 [-5.5, 4.2] | 44.2 | 44.4 |
| HMD | D | TDMS-CNN clip (seed mean) | 48 / 252 | 85.2 | 80.8 | 4.4 [0.5, 8.2] | 81.6 | 80.8 |
| HMD | E | TDMS-CNN clip (seed mean) | 47 / 253 | 85.9 | 79.1 | 6.7 [3.1, 10.3] | 80.5 | 79.1 |
| HMD | F | TDMS-CNN clip (seed mean) | 35 / 265 | 84.4 | 78.0 | 6.4 [2.7, 10.2] | 79.0 | 78.0 |
| HMD | D | TDMS-CNN recording vote (seed mean) | 48 / 252 | 100.0 | 98.0 | 2.0 [0.5, 3.8] | 98.3 | 98.0 |
| HMD | E | TDMS-CNN recording vote (seed mean) | 47 / 253 | 100.0 | 96.6 | 3.4 [1.6, 5.7] | 97.1 | 96.6 |
| HMD | F | TDMS-CNN recording vote (seed mean) | 35 / 265 | 100.0 | 96.1 | 3.9 [2.1, 5.9] | 96.6 | 96.1 |
| HMD | D | TDMS 1-NN MB clip | 48 / 252 | 75.6 | 62.7 | 12.9 [7.6, 18.3] | 65.2 | 62.7 |
| HMD | E | TDMS 1-NN MB clip | 47 / 253 | 73.1 | 61.8 | 11.2 [5.8, 16.6] | 64.1 | 61.8 |
| HMD | F | TDMS 1-NN MB clip | 35 / 265 | 67.9 | 59.8 | 8.1 [2.6, 13.6] | 61.2 | 59.8 |
| HMD | D | TDMS 1-NN MKL clip | 48 / 252 | 70.2 | 56.9 | 13.3 [7.4, 18.9] | 59.6 | 56.9 |
| HMD | E | TDMS 1-NN MKL clip | 47 / 253 | 68.2 | 56.3 | 11.9 [6.1, 17.4] | 58.7 | 56.3 |
| HMD | F | TDMS 1-NN MKL clip | 35 / 265 | 62.8 | 53.9 | 8.9 [3.2, 14.4] | 55.4 | 53.9 |

## Accuracy (%), primary definition, seen vs identified unseen

| Dataset | Protocol | Metric | n seen / unseen | Seen | Unseen | Seen − unseen [95% CI] | All | Seen removed |
|---|---|---|---|---|---|---|---|---|
| CMD | D | TDMS-CNN clip (seed mean) | 144 / 331 | 63.0 | 68.5 | -5.5 [-10.2, -0.7] | 66.7 | 68.4 |
| CMD | E | TDMS-CNN clip (seed mean) | 138 / 337 | 62.7 | 68.5 | -5.8 [-10.3, -1.1] | 66.8 | 68.5 |
| CMD | F | TDMS-CNN clip (seed mean) | 144 / 331 | 64.7 | 66.7 | -2.0 [-6.4, 2.5] | 66.1 | 66.7 |
| CMD | D | TDMS-CNN recording vote (seed mean) | 144 / 331 | 91.7 | 92.2 | -0.6 [-5.7, 4.1] | 92.2 | 92.4 |
| CMD | E | TDMS-CNN recording vote (seed mean) | 138 / 337 | 92.0 | 92.8 | -0.8 [-5.6, 3.6] | 92.6 | 92.9 |
| CMD | F | TDMS-CNN recording vote (seed mean) | 144 / 331 | 91.4 | 91.1 | 0.3 [-4.7, 5.2] | 91.2 | 91.2 |
| CMD | D | TDMS 1-NN MB clip | 144 / 331 | 45.9 | 51.4 | -5.6 [-10.5, -0.5] | 49.4 | 51.0 |
| CMD | E | TDMS 1-NN MB clip | 138 / 337 | 46.7 | 50.8 | -4.1 [-9.1, 1.2] | 49.4 | 50.4 |
| CMD | F | TDMS 1-NN MB clip | 144 / 331 | 48.3 | 49.6 | -1.2 [-6.2, 3.9] | 48.9 | 49.1 |
| CMD | D | TDMS 1-NN MKL clip | 144 / 331 | 41.9 | 46.5 | -4.6 [-9.4, 0.3] | 44.8 | 46.1 |
| CMD | E | TDMS 1-NN MKL clip | 138 / 337 | 41.8 | 46.1 | -4.3 [-9.1, 0.7] | 44.6 | 45.7 |
| CMD | F | TDMS 1-NN MKL clip | 144 / 331 | 43.8 | 44.8 | -1.0 [-5.9, 3.9] | 44.2 | 44.4 |
| HMD | D | TDMS-CNN clip (seed mean) | 48 / 154 | 85.2 | 82.7 | 2.5 [-1.8, 6.5] | 81.6 | 80.8 |
| HMD | E | TDMS-CNN clip (seed mean) | 47 / 155 | 85.9 | 81.4 | 4.5 [0.6, 8.5] | 80.5 | 79.1 |
| HMD | F | TDMS-CNN clip (seed mean) | 35 / 167 | 84.4 | 79.3 | 5.1 [1.0, 9.2] | 79.0 | 78.0 |
| HMD | D | TDMS-CNN recording vote (seed mean) | 48 / 154 | 100.0 | 98.1 | 1.9 [0.0, 4.5] | 98.3 | 98.0 |
| HMD | E | TDMS-CNN recording vote (seed mean) | 47 / 155 | 100.0 | 97.4 | 2.6 [0.6, 5.2] | 97.1 | 96.6 |
| HMD | F | TDMS-CNN recording vote (seed mean) | 35 / 167 | 100.0 | 96.6 | 3.4 [1.2, 6.0] | 96.6 | 96.1 |
| HMD | D | TDMS 1-NN MB clip | 48 / 154 | 75.6 | 65.1 | 10.5 [4.7, 16.1] | 65.2 | 62.7 |
| HMD | E | TDMS 1-NN MB clip | 47 / 155 | 73.1 | 64.0 | 9.1 [3.4, 14.8] | 64.1 | 61.8 |
| HMD | F | TDMS 1-NN MB clip | 35 / 167 | 67.9 | 61.1 | 6.8 [1.1, 12.5] | 61.2 | 59.8 |
| HMD | D | TDMS 1-NN MKL clip | 48 / 154 | 70.2 | 59.4 | 10.8 [4.7, 16.8] | 59.6 | 56.9 |
| HMD | E | TDMS 1-NN MKL clip | 47 / 155 | 68.2 | 58.3 | 9.9 [3.9, 15.9] | 58.7 | 56.3 |
| HMD | F | TDMS 1-NN MKL clip | 35 / 167 | 62.8 | 54.9 | 7.9 [1.9, 13.8] | 55.4 | 53.9 |

## Accuracy (%), reviewed definition, seen vs not seen

| Dataset | Protocol | Metric | n seen / unseen | Seen | Unseen | Seen − unseen [95% CI] | All | Seen removed |
|---|---|---|---|---|---|---|---|---|
| CMD | D | TDMS-CNN clip (seed mean) | 180 / 300 | 65.3 | 67.6 | -2.3 [-6.8, 2.2] | 66.7 | 67.6 |
| CMD | E | TDMS-CNN clip (seed mean) | 177 / 303 | 65.5 | 67.6 | -2.1 [-6.3, 2.2] | 66.8 | 67.6 |
| CMD | F | TDMS-CNN clip (seed mean) | 183 / 297 | 66.3 | 66.0 | 0.4 [-3.8, 4.6] | 66.1 | 66.0 |
| CMD | D | TDMS-CNN recording vote (seed mean) | 180 / 300 | 91.5 | 92.6 | -1.1 [-5.8, 3.4] | 92.2 | 92.6 |
| CMD | E | TDMS-CNN recording vote (seed mean) | 177 / 303 | 91.9 | 93.1 | -1.2 [-5.5, 3.1] | 92.6 | 93.1 |
| CMD | F | TDMS-CNN recording vote (seed mean) | 183 / 297 | 90.9 | 91.5 | -0.6 [-5.2, 3.8] | 91.2 | 91.5 |
| CMD | D | TDMS 1-NN MB clip | 180 / 300 | 49.4 | 49.4 | -0.1 [-4.9, 4.8] | 49.4 | 49.4 |
| CMD | E | TDMS 1-NN MB clip | 177 / 303 | 50.6 | 48.6 | 2.0 [-2.7, 7.1] | 49.4 | 48.6 |
| CMD | F | TDMS 1-NN MB clip | 183 / 297 | 51.3 | 47.3 | 3.9 [-0.9, 8.9] | 48.9 | 47.3 |
| CMD | D | TDMS 1-NN MKL clip | 180 / 300 | 44.9 | 44.7 | 0.1 [-4.5, 4.9] | 44.8 | 44.7 |
| CMD | E | TDMS 1-NN MKL clip | 177 / 303 | 45.4 | 44.1 | 1.3 [-3.3, 6.2] | 44.6 | 44.1 |
| CMD | F | TDMS 1-NN MKL clip | 183 / 297 | 46.1 | 42.9 | 3.2 [-1.4, 8.1] | 44.2 | 42.9 |
| HMD | D | TDMS-CNN clip (seed mean) | 66 / 234 | 84.0 | 80.8 | 3.2 [-0.5, 6.9] | 81.6 | 80.8 |
| HMD | E | TDMS-CNN clip (seed mean) | 65 / 235 | 84.0 | 79.2 | 4.8 [1.1, 8.4] | 80.5 | 79.2 |
| HMD | F | TDMS-CNN clip (seed mean) | 51 / 249 | 83.3 | 77.8 | 5.5 [1.8, 9.3] | 79.0 | 77.8 |
| HMD | D | TDMS-CNN recording vote (seed mean) | 66 / 234 | 100.0 | 97.9 | 2.1 [0.6, 4.1] | 98.3 | 97.9 |
| HMD | E | TDMS-CNN recording vote (seed mean) | 65 / 235 | 100.0 | 96.3 | 3.7 [1.7, 6.0] | 97.1 | 96.3 |
| HMD | F | TDMS-CNN recording vote (seed mean) | 51 / 249 | 100.0 | 95.9 | 4.1 [2.3, 6.3] | 96.6 | 95.9 |
| HMD | D | TDMS 1-NN MB clip | 66 / 234 | 71.9 | 62.9 | 9.0 [3.7, 14.2] | 65.2 | 62.9 |
| HMD | E | TDMS 1-NN MB clip | 65 / 235 | 69.7 | 62.1 | 7.6 [2.4, 12.7] | 64.1 | 62.1 |
| HMD | F | TDMS 1-NN MB clip | 51 / 249 | 65.4 | 60.0 | 5.4 [0.2, 10.8] | 61.2 | 60.0 |
| HMD | D | TDMS 1-NN MKL clip | 66 / 234 | 65.9 | 57.3 | 8.6 [3.0, 14.1] | 59.6 | 57.3 |
| HMD | E | TDMS 1-NN MKL clip | 65 / 235 | 64.3 | 56.7 | 7.6 [2.3, 12.9] | 58.7 | 56.7 |
| HMD | F | TDMS 1-NN MKL clip | 51 / 249 | 59.0 | 54.3 | 4.7 [-0.9, 10.2] | 55.4 | 54.3 |

## Accuracy (%), reviewed definition, seen vs identified unseen

| Dataset | Protocol | Metric | n seen / unseen | Seen | Unseen | Seen − unseen [95% CI] | All | Seen removed |
|---|---|---|---|---|---|---|---|---|
| CMD | D | TDMS-CNN clip (seed mean) | 180 / 295 | 65.3 | 67.7 | -2.3 [-6.9, 2.2] | 66.7 | 67.6 |
| CMD | E | TDMS-CNN clip (seed mean) | 177 / 298 | 65.5 | 67.7 | -2.1 [-6.5, 2.3] | 66.8 | 67.6 |
| CMD | F | TDMS-CNN clip (seed mean) | 183 / 292 | 66.3 | 65.9 | 0.4 [-3.9, 4.8] | 66.1 | 66.0 |
| CMD | D | TDMS-CNN recording vote (seed mean) | 180 / 295 | 91.5 | 92.4 | -0.9 [-5.6, 3.5] | 92.2 | 92.6 |
| CMD | E | TDMS-CNN recording vote (seed mean) | 177 / 298 | 91.9 | 93.0 | -1.1 [-5.4, 3.2] | 92.6 | 93.1 |
| CMD | F | TDMS-CNN recording vote (seed mean) | 183 / 292 | 90.9 | 91.4 | -0.5 [-5.2, 4.0] | 91.2 | 91.5 |
| CMD | D | TDMS 1-NN MB clip | 180 / 295 | 49.4 | 49.8 | -0.5 [-5.4, 4.4] | 49.4 | 49.4 |
| CMD | E | TDMS 1-NN MB clip | 177 / 298 | 50.6 | 49.0 | 1.7 [-3.3, 6.7] | 49.4 | 48.6 |
| CMD | F | TDMS 1-NN MB clip | 183 / 292 | 51.3 | 47.8 | 3.4 [-1.4, 8.5] | 48.9 | 47.3 |
| CMD | D | TDMS 1-NN MKL clip | 180 / 295 | 44.9 | 45.1 | -0.2 [-5.1, 4.6] | 44.8 | 44.7 |
| CMD | E | TDMS 1-NN MKL clip | 177 / 298 | 45.4 | 44.5 | 0.9 [-3.8, 5.6] | 44.6 | 44.1 |
| CMD | F | TDMS 1-NN MKL clip | 183 / 292 | 46.1 | 43.4 | 2.8 [-2.0, 7.6] | 44.2 | 42.9 |
| HMD | D | TDMS-CNN clip (seed mean) | 66 / 136 | 84.0 | 83.1 | 0.9 [-3.3, 5.1] | 81.6 | 80.8 |
| HMD | E | TDMS-CNN clip (seed mean) | 65 / 137 | 84.0 | 81.9 | 2.1 [-2.0, 6.3] | 80.5 | 79.2 |
| HMD | F | TDMS-CNN clip (seed mean) | 51 / 151 | 83.3 | 79.2 | 4.1 [0.0, 8.6] | 79.0 | 77.8 |
| HMD | D | TDMS-CNN recording vote (seed mean) | 66 / 136 | 100.0 | 97.8 | 2.2 [0.0, 5.1] | 98.3 | 97.9 |
| HMD | E | TDMS-CNN recording vote (seed mean) | 65 / 137 | 100.0 | 97.1 | 2.9 [0.5, 5.8] | 97.1 | 96.3 |
| HMD | F | TDMS-CNN recording vote (seed mean) | 51 / 151 | 100.0 | 96.2 | 3.8 [1.3, 6.6] | 96.6 | 95.9 |
| HMD | D | TDMS 1-NN MB clip | 66 / 136 | 71.9 | 66.0 | 5.9 [0.3, 11.4] | 65.2 | 62.9 |
| HMD | E | TDMS 1-NN MB clip | 65 / 137 | 69.7 | 64.8 | 4.9 [-0.9, 10.4] | 64.1 | 62.1 |
| HMD | F | TDMS 1-NN MB clip | 51 / 151 | 65.4 | 61.5 | 3.9 [-1.7, 9.8] | 61.2 | 60.0 |
| HMD | D | TDMS 1-NN MKL clip | 66 / 136 | 65.9 | 60.5 | 5.4 [-0.5, 11.4] | 59.6 | 57.3 |
| HMD | E | TDMS 1-NN MKL clip | 65 / 137 | 64.3 | 59.4 | 4.9 [-1.1, 10.6] | 58.7 | 56.7 |
| HMD | F | TDMS 1-NN MKL clip | 51 / 151 | 59.0 | 55.8 | 3.2 [-2.7, 9.3] | 55.4 | 54.3 |

The `mb_only` and `mb_title_phon` definitions are in `accuracy_seen_unseen.csv`. In HMD both give the same seen sets as the primary definition.

## Files

| File | Content |
|---|---|
| `recording_works.csv` | One row per recording: mbid, dataset, rāga, artist, album, folder title, MusicBrainz status and recording title, linked work IDs and titles (`work_ids`, `work_titles`), work IDs used as keys (`work_ids_used`), generic work titles, `source` (musicbrainz = at least one non-generic linked work; title = identified by title only; none), title segments, strict and phonetic title keys |
| `overlap_by_protocol.csv` | Seen counts and percentages per dataset, definition and protocol |
| `seen_by_recording.csv` | Per dataset, definition, protocol, fold and test recording: identified, seen, shared keys, reference partners |
| `accuracy_seen_unseen.csv` | Accuracy of seen and other test recordings, differences and intervals, full set and seen-removed accuracy |
| `repeated_compositions.csv` | Keys occurring in two or more recordings per dataset |
| `title_matches_for_review.csv` | The 27 recording pairs (all CMD) matched by a title key without a shared work ID, for manual checking (18 strict, 9 phonetic only) |
| `near_title_candidates.csv` | The 102 candidate key pairs read for the reviewed definition |
| `same_artist_composition_pairs.csv` | Same-artist pairs sharing a composition, with MusicBrainz lengths |
| `check_full_set_accuracy.csv` | Full-set accuracies recomputed from the prediction files |
| `musicbrainz/musicbrainz_extract.json` | Compact extract of the 780 recording and 588 work responses |
| `code/` | `c01_fetch_musicbrainz.py`, `c02_build_works.py`, `c03_overlap_accuracy.py`, `c04_tables.py`, `c05_same_artist_pairs.py`, `manual_equivalences.csv`, `run_all.sh` |
