# DEVIATIONS

Every setting not taken from the authors' notebook or the evaluation protocol, every difference from the paper,
and every bug fix. "Notebook" = `Thaat_and_Raga_Identification.ipynb` in
https://github.com/SuryaMajumder/Thaat_and_Raga_Identification (commit ad2dcbf, 2024-08-23), which
takes priority over the protocol's fallback settings.

## A. Data source and sampling
1. **Kaggle slug.** The evaluation protocol names `suryamajumder/thaat-and-raga`, which returns 403. We used
   `suryamajumder/thaat-and-raga-forest-trf-dataset` ("Thaat and Raga Forest (TRF) Dataset", same owner,
   linked as "Link to Dataset" on the authors' IEEE DataPort page). We confirmed this on 2026-12-03.
2. **Songs per raga.** The notebook uses every song. Following the evaluation protocol, we use 5 songs per raga
   (305 of 1,103 songs), drawn with `random.Random(42).sample` from the sorted file names. A new
   `Random(42)` is created for each raga.
3. **Clips per song.** The notebook cuts every song into all its 30 s clips and keeps the short final clip.
   The evaluation protocol fixes five 30-second clips per song, so we **decided
   (2026-12-03): first five full 30 s clips per song**, short final clip discarded.
4. **Song numbering (own choice).** `song_index` 0-4 is the draw order of `Random(42).sample`, which is also
   the row order in `song_list.csv`. `song_id` = `t<thaat#>r<raga#>s<song_index>`, with thaat and raga
   numbered in sorted-name order.
5a. **Songs with fewer than 5 full clips (the evaluation protocol: kept as they are).** 14 of 305 songs (per `song_list.csv`, column
   `n_clips`): t00r01s0 (2), t00r01s2 (4), **t00r02s0 (0)**, **t00r02s3 (0)**, t00r02s4 (4), t03r00s3 (3),
   t04r01s1 (3), t04r02s0 (2), t04r04s4 (4), t04r06s3 (2), t05r00s3 (1), t05r04s0 (2), t08r01s2 (3), t08r04s2 (3).
   The two Darbari (Asavari thaat) songs `darbari23.wav` and `darbari27.wav` are shorter than 30 s, so they give no
   clips. Darbari therefore has **no test clips** in S4 folds 0 and 3 and S3 folds 0 and 3, and no validation clips in
   S3 folds 2 and 4. No songs were re-drawn, since that would change the sampling.
5b. **Exact duplicate audio.** `Kafi (thaat)/Malhar/1.mp3` (t04r06s1) and `Kafi (thaat)/Megh Malhar/1.mp3` (t04r08s1)
   have the same SHA-256. Both are song_index 1, so they are always in the same split (never train vs test). The
   identical audio carries two different raga labels in the Kafi raga model. Nothing was changed. See `checks.md`.
5. **Only downloaded files were hashed and tag-inspected.** The SHA-256 duplicate check (check 3) and the
   embedded-tag part of the artist check cover the 305 sampled files only. The other 798 were not downloaded.

## B. Audio and images
6. **WAV conversion.** We use ffmpeg `-c:a pcm_s16le` for every file, mp3 or wav. The notebook converts only
   mp3 files, with pydub (which also calls ffmpeg), and leaves wav files as they are. ffmpeg is the static build bundled with
   the `imageio-ffmpeg` wheel (version n9.0.2), because system ffmpeg could not be installed (no sudo).
7. **No colour bars.** The evaluation protocol says "with axes and colour bars included". The notebook draws axes, titles and
   `label_outer()`, but **no colour bars**. The notebook has priority, so there are none.
8. **Figure size and DPI.** From the notebook: `set_figwidth(20)`, `set_figheight(10)`, matplotlib's default DPI
   (100), so 2000 x 1000 px. We fix DPI = 100 explicitly and use the `Agg` backend.
9. **Cleansing (own choice).** Each PNG is opened with Pillow (`verify()` + `load()`), and unreadable files are
   deleted and listed. The notebook uses `cv2.imread` + `imghdr`. We avoid OpenCV and the deprecated `imghdr`.
10. **Per-split rendering.** For S4, S3 and the positive control, every split directory is rendered
    from the source audio by the same function (`s02_images.process_song`). Transient WAVs live in
    `~/trf_tmp` (WSL ext4) and are deleted after each song.

## C. Models and training (all from the notebook unless stated)
11. **CRNN2D (notebook values, which differ from the protocol's fallbacks).** Input BatchNorm on axis 1, then 4 blocks of
    Conv2D(3x3, same) → ELU → BatchNorm → MaxPool → Dropout 0.1, with pools (2,2), (4,2), (4,2), (4,2).
    Then Permute → Reshape → GRU 32 → GRU 32 → Dropout 0.3 → Dense → softmax. The notebook's
    `BatchNormalization(axis=1, input_shape=...)` is written as an explicit `Input` layer followed by
    `BatchNormalization(axis=1)`, which is equivalent in Keras 3.
12. **DenseNet201 head (notebook).** GAP → Dropout **0.2** → Dense 256 ReLU → Dense softmax. The protocol's
    fallback was 0.3. Inputs are **0-1 scaled pixels with no `densenet.preprocess_input`**, as in the notebook.
13. **Early stopping (notebook).** `val_accuracy`, `min_delta=0.001`, **patience 5**, `start_from_epoch=5`,
    `restore_best_weights=True`. The protocol's fallback was patience 10.
14. **Epochs.** Maximum 60 (notebook). The paper's Table 1 lists 20 epochs.
15. **Batch size 32, image size 256 x 256, bilinear resize, x/255** are Keras/notebook defaults.
16. **All 10 raga models trained.** The notebook's raga loops end in `break`, so only the first thaat's model is
    trained. The evaluation protocol asks for all ten.
17. **Seeds.** We call `tf.keras.utils.set_random_seed(42)` (Python, NumPy, TF) before every model. The notebook sets no
    seed. Op determinism is **not** enabled, so GPU kernels may make reruns differ slightly. We train in fp32.
18. **Software.** TF 2.22.0 / Keras 3.15.1 / Python 3.12 (the notebook ran on Colab, with versions not stated).
    The RTX 5070 (compute capability 12.0) runs TF kernels JIT-compiled from PTX.

## D. Protocol O
19. **Seed.** Following the notebook, `image_dataset_from_directory(shuffle=True)` gets no seed argument, so Keras draws one from
    NumPy, which our global seed 42 makes deterministic. The shuffle reshuffles on every pass, so
    train, val and test are re-drawn from the same pool on every iteration, as in the notebook.
20. **Loader rebuilt for logging.** To log the identity of every yielded image, the loader is rebuilt
    from Keras' own internals (`index_directory`, `_load_image_tf`), with the same pre-shuffle, shuffle buffer
    (batch x 8), decode/resize, batching and prefetch, and one extra element carrying the file index.
    That index is dropped before images reach the model.
21. **One test pass.** The notebook calls `model.evaluate(test)` and then iterates `test` again for its metrics.
    Because of the reshuffle, those two passes see different images. We use one pass for all test metrics and log
    the images it yields.
22. **Raga models under O** use per-thaat datasets with the same `take()` construction, as in the notebook.

22a. **In-memory image cache (speed only).** Keras' loader shuffles file paths and then decodes PNGs on every pass.
    Our loaders (O and S) decode and resize each PNG once, cache the result in RAM, and then apply the same
    `shuffle(batch x 8, seed)`. Because a shuffle's permutation depends only on the seed and the element count, the yielded
    sequence is unchanged. `code/tests/test_cache_equivalence.py` confirmed identical file indices, pixel sums,
    labels, file paths and class mappings for (i) Protocol O over 3 interleaved train/val `take()` passes plus the test
    pass, and (ii) song-disjoint loaders with and without shuffling, over 3 epochs. Setting the environment variable `TRF_CACHE=0` restores
    the original Keras order.

## E. Song-disjoint protocols and metrics (own choices where the evaluation protocol is silent)
23. **S4 validation clips.** A random 10% of the training clips, drawn with `np.random.RandomState(42 + k)` over the sorted
    (song_id, clip) list (`round(0.1 * n)` clips). The same validation clips serve the thaat model and every raga model in a rotation.
24. **Train accuracy** is the restored model's accuracy on its own training set in inference mode
    (`model.evaluate`). **Val accuracy** is `val_accuracy` at the restored epoch. **stop_epoch** is the
    restored (best) epoch, counted from 1.
25. **Macro-F1** uses sklearn's default `average="macro"`, over the classes present in the true or predicted labels.
26. **sd** in the tables is the sample standard deviation (ddof = 1) over the 5 folds. In Table 2's mean row, each fold's
    mean is first taken over the 10 thaats, then the mean ± sd of those 5 values is reported.

27. **Positive-control song set.** Check 2 renders all clips of the rotation-0 training songs (song_index 1-4),
    including the clips that S4 drew as validation clips, through the test path into a separate directory.
28. **RESULTS.md Notes** are generated by `s07_summarize.py` from the results files (no hand-typed numbers).

## F. Bug fixes
1. **Missing class folder crashed the loader (S4 rotation 0, first run).** The random 10% S4 validation draw
   included no clip of raga Adana, so `val/Asavari (thaat)/Adana/` was never created, and Keras'
   `index_directory` rejects an explicit `class_names` list that names a missing folder. Smallest fix: `load_dir`
   creates any missing class folder (empty) before indexing, so the fixed class→index mapping is kept. The whole
   rotation 0 was rerun from scratch, then all three checks. Nothing from the crashed run was kept (its thaat model
   had finished, but it was retrained).
2. **Summary script crashed on `environment.txt` (first run of `s07_summarize.py`).** The uv-created env has no pip,
   and the fallback called `uv` by bare name, which is not on PATH inside `run.sh`. Fix: look up `uv` with
   `shutil.which` or `~/.local/bin/uv`. Only the summary step was rerun. No training, image or check output was
   affected.
