"""Step 1: clip check against chunks_index.csv and clip fold files.

Clips = the CNN's 30 s chunks (01_extract_features.py, features-only mode). The chunk files are
reused from the pitch-CNN run; the number of clips per recording is read from each chunk file's
meta (shape[0]) and checked against reference_results/cnn/chunks_index.csv, and also against the
01 formula floor((last pitch timestamp + one hop) / 30) recomputed from the pitch files in step 2.

Writes results/clip_folds_<ds>.csv and results/fold_checks.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CHUNK_DIR, DATASETS, REF_FOLDS, REF_RES, RES, chunk_meta

ref_idx = pd.read_csv(os.path.join(REF_RES, "cnn", "chunks_index.csv"))
checks = {}
for ds in DATASETS:
    folds = pd.read_csv(os.path.join(REF_FOLDS, f"folds_{ds}.csv"))
    expected = ref_idx[ref_idx.dataset == ds].set_index("mbid").n_chunks
    assert set(expected.index) == set(folds.mbid), ds
    rows, mism = [], []
    for r in folds.itertuples():
        meta = chunk_meta(ds, r.mbid)
        n = meta["shape"][0]
        assert meta["raga_id"] == r.raga_id, r.mbid
        assert meta["chunk_start_times"] == [30 * c for c in range(n)], r.mbid
        if n != expected[r.mbid]:
            mism.append((r.mbid, n, int(expected[r.mbid])))
        for c in range(n):
            rows.append({"mbid": r.mbid, "chunk_index": c, "raga_id": r.raga_id, "album_id": r.album_id,
                         "artist_id": r.artist_id, "fold_recording": int(r.fold_recording)})
    if mism:
        sys.exit(f"{ds}: clip counts differ from chunks_index.csv (stop and check): {mism[:10]}")
    df = pd.DataFrame(rows).sort_values(["mbid", "chunk_index"]).reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_clip = np.full(len(df), -1)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(df)), df.raga_id.values)):
        fold_clip[te] = k
    assert (fold_clip >= 0).all()
    df["fold_clip"] = fold_clip
    df.to_csv(os.path.join(RES, f"clip_folds_{ds}.csv"), index=False)

    # checks
    once = not df.duplicated(["mbid", "chunk_index"]).any()
    rec_one_fold = bool((df.groupby("mbid").fold_recording.nunique() == 1).all())
    n_fc = df.groupby("mbid").fold_clip.nunique()
    checks[ds] = {
        "n_recordings": int(df.mbid.nunique()), "n_clips": len(df),
        "n_clips_expected_chunks_index": int(expected.sum()), "per_recording_count_mismatches": 0,
        "every_clip_once": bool(once),
        "fold_recording_one_fold_per_recording": rec_one_fold,
        "n_recordings_split_across_fold_clip": int((n_fc > 1).sum()),
        "pct_recordings_split_across_fold_clip": 100.0 * float((n_fc > 1).mean()),
        "fold_clip_sizes": df.fold_clip.value_counts().sort_index().tolist(),
        "fold_recording_clip_sizes": df.fold_recording.value_counts().sort_index().tolist(),
        "min_clips_per_recording": int(df.groupby("mbid").size().min()),
        "max_clips_per_recording": int(df.groupby("mbid").size().max()),
    }
    assert once and rec_one_fold
    print(ds, json.dumps(checks[ds]))
json.dump(checks, open(os.path.join(RES, "fold_checks.json"), "w"), indent=2)
