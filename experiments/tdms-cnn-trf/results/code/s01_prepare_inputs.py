"""Step 1: network inputs from the stored TRF clip TDMS surfaces, and the train / validation / test splits.

Input transform (unchanged from the CompMusic recipe): the stored 121 x 121 surface (already compressed,
smoothed and L1-normalised) is folded to a 120 x 120 torus (row 120 added to row 0, then column 120 to
column 0; bin 0 and bin 120 are the two halves of the 10-cent bin centred on Sa), then x -> sqrt(14400 x).
Clips without a TDMS get an all-zero input; they are never trained on and count as incorrect at test.

Writes work/x_trf.npy (1488 x 120 x 120 float32, clips_index order), work/splits.csv (one row per clip and
fold: role train / val / test) and work/inputs_info.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_FOLDS, TRF_RES, WORK, clip_index, splits


def fold_torus(s):
    s = s.copy()
    s[0, :] += s[120, :]
    s = s[:120, :]
    s[:, 0] += s[:, 120]
    return s[:, :120]


def main():
    idx = clip_index()
    z = np.load(os.path.join(TRF_RES, "tdms_clips.npz"))
    N = len(idx)
    X = np.zeros((N, 120, 120), np.float32)
    sums = []
    for i, (k, ok) in enumerate(zip(idx.key, idx.tdms_ok)):
        if not ok:
            assert k not in z
            continue
        s = z[k]
        assert s.shape == (121, 121) and np.all(np.isfinite(s)) and s.min() >= 0
        f = fold_torus(s)
        sums.append(f.sum())
        X[i] = np.sqrt(120 * 120 * f).astype(np.float32)
    np.save(os.path.join(WORK, "x_trf.npy"), X)
    okm = idx.tdms_ok.values == 1
    roles = splits(idx)
    rows = []
    for k in range(N_FOLDS):
        r = roles[k]
        # disjointness: no song in more than one of train / val / test
        g = [set(idx.song_id[r == x]) for x in ("train", "val", "test")]
        assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2])
        assert set(idx.song_id[r == "test"]) == set(idx.song_id[idx.song_index == k])
        rows.append(pd.DataFrame({"fold": k, "song_id": idx.song_id, "clip_id": idx.clip_id, "role": r}))
    sp = pd.concat(rows)
    sp.to_csv(os.path.join(WORK, "splits.csv"), index=False)
    cnt = sp.merge(idx[["song_id", "clip_id", "tdms_ok"]], on=["song_id", "clip_id"])
    counts = {}
    for k in range(N_FOLDS):
        c = cnt[cnt.fold == k]
        counts[k] = {x: {"songs": int(c[c.role == x].song_id.nunique()), "clips": int((c.role == x).sum()),
                         "clips_with_tdms": int(((c.role == x) & (c.tdms_ok == 1)).sum())}
                     for x in ("train", "val", "test")}
    xs = X[okm]
    info = {"n_clips": N, "n_tdms_ok": int(okm.sum()), "n_no_tdms": int((~okm).sum()),
            "folded_sum_min": float(min(sums)), "folded_sum_max": float(max(sums)),
            "input_mean_ok": float(xs.mean()), "input_sd_ok": float(xs.std()), "input_max_ok": float(xs.max()),
            "split_counts": counts}
    json.dump(info, open(os.path.join(WORK, "inputs_info.json"), "w"), indent=2)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
