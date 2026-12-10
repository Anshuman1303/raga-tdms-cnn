"""Step 5: inputs for protocol NC without changing 03_train.py.

One pseudo-recording per (mbid, fold_clip), id '<mbid>__f<k>', holding that recording's clips in
fold k (ascending chunk_index), with the recording's raga label, assigned to fold k.
For each pseudo-recording this writes, in work/features_nc/<tradition>/pitch/:
  <pid>.npy        the recording's chunk array (reused pitch-CNN chunk file) restricted to those clips
  <pid>_meta.json  the recording's meta with shape / chunk_start_times restricted, plus
                   'source_mbid' and 'chunk_index' (original chunk indices) for mapping back
and work/features_nc/pseudo_folds_<ds>.csv (pid, mbid, raga_id, fold, n_chunks, chunk_indices).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CHUNK_DIR, DATASETS, RES, TRADITION, WORK, chunk_meta

for ds in DATASETS:
    cf = pd.read_csv(os.path.join(RES, f"clip_folds_{ds}.csv"))
    out = os.path.join(WORK, "features_nc", TRADITION[ds], "pitch")
    os.makedirs(out, exist_ok=True)
    rows = []
    for mbid, g in cf.groupby("mbid", sort=True):
        X = np.load(os.path.join(CHUNK_DIR[ds], f"{mbid}.npy"))
        meta = chunk_meta(ds, mbid)
        assert X.shape[0] == len(g) == meta["shape"][0]
        for k, gk in g.groupby("fold_clip", sort=True):
            idx = sorted(gk.chunk_index.tolist())
            pid = f"{mbid}__f{k}"
            Xk = X[idx]
            np.save(os.path.join(out, f"{pid}.npy"), Xk)
            m = dict(meta)
            m.update({"mbid": pid, "source_mbid": mbid, "chunk_index": idx, "shape": list(Xk.shape),
                      "chunk_start_times": [meta["chunk_start_times"][c] for c in idx], "fold_clip": int(k)})
            with open(os.path.join(out, f"{pid}_meta.json"), "w") as f:
                json.dump(m, f, indent=1)
            rows.append({"pid": pid, "mbid": mbid, "raga_id": gk.raga_id.iloc[0], "fold": int(k),
                         "n_chunks": len(idx), "chunk_indices": " ".join(map(str, idx))})
    pf = pd.DataFrame(rows)
    pf.to_csv(os.path.join(WORK, "features_nc", f"pseudo_folds_{ds}.csv"), index=False)
    assert pf.n_chunks.sum() == len(cf)
    print(ds, f"{len(pf)} pseudo-recordings from {cf.mbid.nunique()} recordings, {pf.n_chunks.sum()} chunks; "
          f"per fold {pf.groupby('fold').size().tolist()} pseudo-recs, {pf.groupby('fold').n_chunks.sum().tolist()} chunks")
