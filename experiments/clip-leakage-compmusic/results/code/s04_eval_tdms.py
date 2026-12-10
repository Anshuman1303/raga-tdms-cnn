"""Step 4: 1-NN over clip TDMSs, protocols TL, TC, TD, distances MKL and MB.

Reference set of a test clip (clips with a TDMS only):
  TL: all other clips;  TC: clips in the other four fold_clip folds;  TD: other four fold_recording folds.
Nearest neighbour: the matrix (s03) shortlists every reference clip within a tolerance of the masked
matrix minimum (tol = 1e-7 * |min| + 1e-13, far above the matrix-vs-ported error measured in
distance_check.csv, asserted below). The unchanged ported function (T.kld_symm / T.bhattacharya) is
evaluated on the shortlist, and the reference code's rule is applied to those values: minimum, exact
ties broken by rng.choice with one np.random.default_rng(42) per (dataset, protocol, variant), test
clips in clip order. nn_distance is the ported value. Asserted: no nearest neighbour at an infinite
distance. Clips without a TDMS get no prediction and count as incorrect.

Writes results/predictions_tdms.csv and results/tdms_nn_stats.csv.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, RES, WORK, tdms_module

BLOCK = 512
PROTOCOLS = ("TL", "TC", "TD")


def tol(best):
    return 1e-7 * np.abs(best) + 1e-13


def main():
    chk = pd.read_csv(os.path.join(RES, "distance_check.csv"))
    assert chk["pass_rel_le_1e-9"].all()
    out, stats = [], []
    for ds in DATASETS:
        T = tdms_module(ds)
        cf = pd.read_csv(os.path.join(RES, f"clip_folds_{ds}.csv"))
        ok = np.load(os.path.join(WORK, f"ok_index_{ds}.npy"))
        S = np.load(os.path.join(WORK, f"tdms_{ds}.npy"), mmap_mode="r")
        N, M = len(cf), len(ok)
        pos = np.full(N, -1)
        pos[ok] = np.arange(M)
        mb, ci, raga = cf.mbid.values, cf.chunk_index.values, cf.raga_id.values
        fc, fr = cf.fold_clip.values, cf.fold_recording.values
        fc_ok, fr_ok = fc[ok], fr[ok]
        for v in ("MKL", "MB"):
            # the shortlist tolerance must exceed the measured matrix error by a wide margin
            max_abs = chk[(chk.dataset == ds) & (chk.distance == v)].max_abs_diff.max()
            D = np.load(os.path.join(WORK, f"dist_{ds}_{v}.npy"), mmap_mode="r")
            f = T.DISTANCES[v]
            rngs = {p: np.random.default_rng(T.SEED) for p in PROTOCOLS}
            res = {p: [] for p in PROTOCOLS}
            t0 = time.time()
            n_short_gt1 = {p: 0 for p in PROTOCOLS}
            for s in range(0, M, BLOCK):
                e = min(s + BLOCK, M)
                Db = np.array(D[s:e])
                rows_idx = ok[s:e]
                masks = {"TL": np.ones_like(Db, dtype=bool),
                         "TC": fc_ok[None, :] != fc[rows_idx][:, None],
                         "TD": fr_ok[None, :] != fr[rows_idx][:, None]}
                masks["TL"][np.arange(e - s), np.arange(s, e)] = False
                for p in PROTOCOLS:
                    Dm = np.where(masks[p], Db, np.inf)
                    best = Dm.min(axis=1)
                    assert np.all(np.isfinite(best)), f"{ds} {v} {p}: nearest neighbour at infinite distance"
                    for r in range(e - s):
                        assert tol(best[r]) > 100 * max_abs
                        cand = np.flatnonzero(Dm[r] <= best[r] + tol(best[r]))
                        i = rows_idx[r]
                        pd_ = np.array([f(S[i], S[ok[c]]) for c in cand])
                        assert np.all(np.isfinite(pd_)), (ds, v, p, i)
                        pmin = pd_.min()
                        tied = cand[pd_ == pmin]
                        n_short_gt1[p] += int(len(cand) > 1)
                        c = int(tied[0]) if len(tied) == 1 else int(rngs[p].choice(tied))
                        res[p].append((i, ok[c], float(pd_[cand == c][0]), len(tied), len(cand)))
            for p in PROTOCOLS:
                pr = {i: (j, d, nt, nc) for i, j, d, nt, nc in res[p]}
                for i in range(N):
                    fold = "-" if p == "TL" else int(fc[i] if p == "TC" else fr[i])
                    if i in pr:
                        j, d, nt, nc = pr[i]
                        out.append((ds, p, v, fold, mb[i], ci[i], raga[i], raga[j], mb[j], ci[j], d,
                                    int(raga[j] == raga[i]), 1, nt, nc))
                    else:
                        out.append((ds, p, v, fold, mb[i], ci[i], raga[i], "", "", -1, np.nan, 0, 0, 0, 0))
                n_t = sum(1 for x in res[p] if x[3] > 1)
                stats.append({"dataset": ds, "protocol": p, "variant": v, "n_test": N, "n_with_tdms": M,
                              "n_tied_predictions": n_t, "n_shortlist_gt1": n_short_gt1[p],
                              "max_abs_matrix_error_checked": max_abs})
                print(stats[-1], flush=True)
            print(f"{ds} {v} done in {time.time() - t0:.0f}s", flush=True)
    cols = ["dataset", "protocol", "variant", "fold", "mbid", "chunk_index", "true", "pred", "nn_mbid",
            "nn_chunk_index", "nn_distance", "correct", "tdms_ok", "n_tied_at_min", "n_shortlist"]
    pd.DataFrame(out, columns=cols).to_csv(os.path.join(RES, "predictions_tdms.csv"), index=False)
    pd.DataFrame(stats).to_csv(os.path.join(RES, "tdms_nn_stats.csv"), index=False)


if __name__ == "__main__":
    main()
