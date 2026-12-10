"""Step 0: TDMS 1-NN at clip level under recording-disjoint (D), album-grouped (E) and artist-disjoint (F)
5-fold protocols, from the saved clip x clip distance matrices.

Rule (same as protocol TD of the clip-leakage run, s04_eval_tdms.py there):
  reference set of a test clip in fold k = clips with a TDMS in the four other folds of the protocol's
  fold column; the matrix shortlists every reference clip within tol = 1e-7 |min| + 1e-13 of the masked
  minimum; the unchanged ported distance function is evaluated on the shortlist; minimum, exact ties
  broken by rng.choice with one np.random.default_rng(42) per (dataset, protocol, variant), test clips
  in clip order. Clips without a TDMS get no prediction ('<none>') and count as incorrect. Infinite MB
  distances stay in the matrix as the largest distance; asserted: no nearest neighbour at +inf.

Protocol D must reproduce the published TD predictions exactly (pred, nn_mbid, nn_chunk_index for every
clip); otherwise the script stops.

Also stores, for late fusion, the per-raga minimum distance of every clip with a TDMS (matrix values):
  ref = 'test': reference = the four other folds (as above)
  ref = 'val' : reference = the three folds that are neither the clip's fold v nor fold (v - 1) % 5,
                i.e. the training folds when fold v is the validation fold of test fold (v - 1) % 5.

Writes work/step0_predictions.csv, work/classdist_<ds>_<v>_<P>_<ref>.npy (N x C float32, NaN rows for
clips without a TDMS), work/step0_stats.csv.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CL_RES, CL_WORK, DATASETS, PROTOCOL_COL, WORK, clip_table, label_map, tdms_module

BLOCK = 512
PROTOCOLS = ("D", "E", "F")


def tol(best):
    return 1e-7 * np.abs(best) + 1e-13


def main():
    chk = pd.read_csv(os.path.join(CL_RES, "distance_check.csv"))
    assert chk["pass_rel_le_1e-9"].all()
    out, stats = [], []
    for ds in DATASETS:
        T = tdms_module(ds)
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        C = len(ragas)
        N, M = len(ct), len(ok)
        S = np.load(os.path.join(CL_WORK, f"tdms_{ds}.npy"), mmap_mode="r")
        assert S.shape == (N, 121, 121) and S.dtype == np.float64
        y = ct.raga_id.map(lab).values
        y_ok = y[ok]
        cls_cols = [np.flatnonzero(y_ok == c) for c in range(C)]
        mb, ci, raga = ct.mbid.values, ct.chunk_index.values, ct.raga_id.values
        folds = {p: ct[PROTOCOL_COL[p]].values for p in PROTOCOLS}
        for v in ("MKL", "MB"):
            max_abs = chk[(chk.dataset == ds) & (chk.distance == v)].max_abs_diff.max()
            D = np.load(os.path.join(CL_WORK, f"dist_{ds}_{v}.npy"), mmap_mode="r")
            assert D.shape == (M, M)
            f = T.DISTANCES[v]
            rngs = {p: np.random.default_rng(T.SEED) for p in PROTOCOLS}
            res = {p: [] for p in PROTOCOLS}
            n_short_gt1 = {p: 0 for p in PROTOCOLS}
            cd = {(p, r): np.full((N, C), np.nan, dtype=np.float32) for p in PROTOCOLS for r in ("test", "val")}
            t0 = time.time()
            for s in range(0, M, BLOCK):
                e = min(s + BLOCK, M)
                Db = np.array(D[s:e])
                rows_idx = ok[s:e]
                for p in PROTOCOLS:
                    fo = folds[p][ok]
                    fr = folds[p][rows_idx]
                    m_test = fo[None, :] != fr[:, None]
                    m_val = m_test & (fo[None, :] != ((fr - 1) % 5)[:, None])
                    Dm = np.where(m_test, Db, np.inf)
                    Dv = np.where(m_val, Db, np.inf)
                    for c in range(C):
                        cd[(p, "test")][rows_idx, c] = Dm[:, cls_cols[c]].min(axis=1)
                        cd[(p, "val")][rows_idx, c] = Dv[:, cls_cols[c]].min(axis=1)
                    best = Dm.min(axis=1)
                    assert np.all(np.isfinite(best)), f"{ds} {v} {p}: nearest neighbour at infinite distance"
                    for r in range(e - s):
                        assert tol(best[r]) > 100 * max_abs
                        cand = np.flatnonzero(Dm[r] <= best[r] + tol(best[r]))
                        i = rows_idx[r]
                        pdist = np.array([f(S[i], S[ok[c]]) for c in cand])
                        assert np.all(np.isfinite(pdist)), (ds, v, p, i)
                        tied = cand[pdist == pdist.min()]
                        n_short_gt1[p] += int(len(cand) > 1)
                        c = int(tied[0]) if len(tied) == 1 else int(rngs[p].choice(tied))
                        res[p].append((i, ok[c], float(pdist[cand == c][0]), len(tied), len(cand)))
            for p in PROTOCOLS:
                pr = {i: (j, d, nt, nc) for i, j, d, nt, nc in res[p]}
                for i in range(N):
                    fold = int(folds[p][i])
                    if i in pr:
                        j, d, nt, nc = pr[i]
                        out.append((ds, p, v, fold, mb[i], ci[i], raga[i], raga[j], mb[j], ci[j], d,
                                    int(raga[j] == raga[i]), 1, nt, nc))
                    else:
                        out.append((ds, p, v, fold, mb[i], ci[i], raga[i], "<none>", "", -1, np.nan, 0, 0, 0, 0))
                for r in ("test", "val"):
                    np.save(os.path.join(WORK, f"classdist_{ds}_{v}_{p}_{r}.npy"), cd[(p, r)])
                stats.append({"dataset": ds, "protocol": p, "variant": v, "n_test": N, "n_with_tdms": M,
                              "n_tied_predictions": sum(1 for x in res[p] if x[3] > 1),
                              "n_shortlist_gt1": n_short_gt1[p], "max_abs_matrix_error_checked": max_abs})
                print(stats[-1], flush=True)
            print(f"{ds} {v} done in {time.time() - t0:.0f}s", flush=True)
    cols = ["dataset", "protocol", "variant", "fold", "mbid", "chunk_index", "true", "pred", "nn_mbid",
            "nn_chunk_index", "nn_distance", "correct", "tdms_ok", "n_tied_at_min", "n_shortlist"]
    pred = pd.DataFrame(out, columns=cols)
    pred.to_csv(os.path.join(WORK, "step0_predictions.csv"), index=False)
    pd.DataFrame(stats).to_csv(os.path.join(WORK, "step0_stats.csv"), index=False)

    # ---- reproduction check against the published TD predictions
    pub = pd.read_csv(os.path.join(CL_RES, "predictions_tdms.csv"), keep_default_na=False,
                      na_values={"nn_distance": [""]})
    pub = pub[pub.protocol == "TD"]
    lines = []
    for (ds, v), a in pred[pred.protocol == "D"].groupby(["dataset", "variant"]):
        b = pub[(pub.dataset == ds) & (pub.variant == v)]
        m = a.merge(b, on=["mbid", "chunk_index"], how="outer", suffixes=("", "_pub"), indicator=True)
        assert (m._merge == "both").all() and len(m) == len(a) == len(b)
        okm = m.tdms_ok == 1
        same_pred = (m.pred.where(okm, "") == m.pred_pub.where(okm, "")).all()
        same_nn = ((m.nn_mbid == m.nn_mbid_pub) & (m.nn_chunk_index == m.nn_chunk_index_pub)).all()
        same_fold = (m.fold.astype(str) == m.fold_pub.astype(str)).all()
        same_corr = (m.correct == m.correct_pub).all()
        acc, acc_pub = 100 * a.correct.mean(), 100 * b.correct.mean()
        line = (f"{ds} {v}: clips {len(a)}; same fold {same_fold}; same pred {same_pred}; same nn {same_nn}; "
                f"same correct {same_corr}; clip acc {acc:.6f} vs published {acc_pub:.6f}")
        print(line, flush=True)
        lines.append(line)
        if not (same_pred and same_nn and same_fold and same_corr and acc == acc_pub):
            sys.exit("TD REPRODUCTION FAILED")
    with open(os.path.join(WORK, "td_reproduction.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\nTD REPRODUCTION PASSED\n")
    print("TD REPRODUCTION PASSED")


if __name__ == "__main__":
    main()
