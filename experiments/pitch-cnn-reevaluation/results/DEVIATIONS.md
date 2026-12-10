# Deviations

Every difference from the evaluation protocol, from the Experiment 1 code, and from the Experiment 1 report, with the reason.

## A. From the evaluation protocol

1. **Seeds.** The evaluation protocol names seeds 0, 1 and 2. We decided on 2026-12-03 to use **42** as the primary seed (the Experiment 1 code's default, `03_train.py --seed 42`), so that nothing changes from Experiment 1 without need. For the extra HMD seeds we used **142 and 242** rather than consecutive values such as 43 and 44, because `03_train.py` seeds each fold with `seed + fold`, so seed 42 already uses 42–46 and seeds 43/44 would reuse the starting weights of seed-42 folds.
2. **Data path.** The evaluation protocol names `<COMPMUSIC_HOME>\RagaDataset\...`. That drive does not exist on this machine, so the features release was downloaded again from Zenodo record 7278506 with the team's own `00_download.py`, into `<COMPMUSIC_HOME>`. The archive passed the md5 check in `00_download.py`, and its size (3,612,501,746 bytes) equals the size recorded in the TDMS run's RESULTS.md. Its SHA-256 could not be compared with the TDMS run's, because mirdata deletes the zip after unpacking.
3. **Download process.** The first `00_download.py` run used a system Python without mirdata. It downloaded the archive and verified the md5, then stopped at `import mirdata` (log: `download.log`). It was re-run with the project venv, which re-verified the md5 and unpacked. Process only; no effect on the data.
4. **Extra files in `results/`** beyond the evaluation protocol: `drops.csv`, `contamination_copied.csv`, `seeds_summary.csv`, `driver_events.jsonl`, `logs/` (one training log per run, plus `cmd_D_seed42_aborted_slow.log`), `logs_driver.log`, `extract_hindustani.log`, `extract_carnatic.log`, `download.log`, `run_notes.md` (input to run_log.md). Model checkpoints and per-fold raw outputs from `03_train.py` are kept in `work/runs/`, outside `results/`, because of their size.
5. **Contamination.** Copied unchanged from TDMS as the evaluation protocol asks. Those percentages refer to TDMS's reference set (the four non-test folds). The CNN trains on three of those folds (the fourth is its validation fold), so for the CNN they are the contamination of training plus validation folds, not of the training folds alone. Not recomputed, as instructed.

## B. From the Experiment 1 code (`results/code/exp1/`, unchanged copies)

6. **Folds.** Read from `reference_folds/folds_<dataset>.csv` (columns `fold_recording`, `fold_album`, `fold_artist`) instead of being built by `02_build_bags.py`. The rotation is 03's own (`run_fold`: test = k, validation = (k + 1) mod 5, train = the other three). The label map is built as 02 builds it: sorted rāga IDs → 0…C−1.
7. **Evaluation set: all recordings.** `03_train.py` evaluates only recordings with at least one 16-chunk bag, which is the 8-minute filter that the evaluation protocol puts out of scope. `run_armA.py` passes one pseudo-bag per recording containing all its chunks. For arm A, `run_fold` uses bags only to decide which recordings are evaluable, and `evaluate` ignores them and votes over all chunks, so training and prediction are 03's own. Short recordings, which 02 excluded in Experiment 1, are now also used for training.
8. **Epoch cap 150** for every protocol (`--epochs 150`). 03's default is 50, and Experiment 1's recording-disjoint run used 50, while its grouped runs used 150. The evaluation protocol removes this inconsistency.
9. **Python and NumPy RNGs** are seeded in `run_armA.py`. 03 seeds only PyTorch. Arm A draws no Python or NumPy random numbers, so this changes nothing.
10. **cuDNN determinism off**, as in 03 (`torch.backends.cudnn.benchmark = True`, deterministic not set). Runs with the same seed are therefore not bit-identical. Observed: CMD D seed 42 fold 0 scored 67.7% in the aborted run and 70.8% in the completed rerun (`logs/cmd_D_seed42_aborted_slow.log`, `logs/cmd_D_seed42.log`). Only the completed run is reported.
11. **Software and hardware.** torch 2.11.0+cu128 instead of the pinned 2.5.1+cu121, because the cu121 build does not support the RTX 5070 (sm_120). Python 3.12.16 instead of 3.12.8. scipy added for the exact McNemar test. The other packages are at the versions pinned in `requirements.txt` (`environment.txt`). The GPU is an RTX 5070 Laptop GPU, where Experiment 1 used an RTX 3070 Ti.
12. **Feature extraction workers.** `01_extract_features.py` ran with its default of one worker per physical core (24). Worker count does not affect the output: the 300 HMD chunk files are bit-identical to Experiment 1's (run_log.md).
13. **Chunk pipeline details, as found in the code** (the evaluation protocol asks to record any difference from its description). In 01's features-only mode, a recording's duration is taken from the pitch track (last timestamp + one hop), and the number of 30 s chunks is `floor(duration / 30)`, which drops the final partial chunk. A frame counts as voiced when its pitch is > 0. Unvoiced frames are all-zero columns before time pooling, so a column of the 120 × 256 matrix holds the fraction of frames in that segment spent in each bin. Time pooling uses near-equal contiguous segments (`np.linspace` edges). These are 01's behaviour, unchanged, and consistent with the evaluation protocol
14. **Macro-F1 definition.** 03 averages macro-F1 over the rāgas present in the test set. Per-fold and pooled macro-F1 in `summary.csv` use that definition. Pooled macro-F1 is computed over all five test folds' predictions together.

## C. From the Experiment 1 report

15. **Recordings.** All 300 HMD and 480 CMD recordings, against 258 HMD recordings in the report, because the 8-minute filter is not applied.
16. **CMD.** The report covers HMD only. CMD is new here and uses the same arm-A code and settings.
17. **Training folds.** Three folds (rotation as in the report). TDMS used four non-test folds as its reference set.

## D. Run interruptions (no effect on reported numbers)

18. **Accidental system shutdown** at about 02:08–02:11 on 2026-12-04, just after HMD F seed 42 fold 4 had finished and saved its outputs, and before the driver logged "done". The driver was restarted; it skipped the complete HMD runs and continued with CMD.
19. **CMD D seed 42 restarted from fold 0.** After the restart, epochs slowed from about 10 s to about 114 s at fold 1, epoch 2, because part of the process's GPU memory was paged to shared system memory (6.65 GB dedicated + 462 MB shared; other applications held VRAM after the reboot). The driver was stopped and restarted with no change to any setting; CMD D was run again from fold 0. The slow, incomplete run's log is kept as `logs/cmd_D_seed42_aborted_slow.log` and is not used in any result.
