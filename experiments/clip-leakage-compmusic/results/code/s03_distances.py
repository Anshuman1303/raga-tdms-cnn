"""Step 3: full clip distance matrices in a matrix formulation, in blocks,
checked against the unchanged ported functions T.kld_symm and T.bhattacharya.

Over the M clips with a TDMS (rows of clip_folds_<ds>.csv with tdms_ok = 1, in that order):
  MKL: X' = X + EPS, L = log X'; kld_symm = mean over cells of (X'-Y')(log X' - log Y')
       = (a_x + a_y - X'.L_y - Y'.L_x) / n_cells,  a_x = X'.L_x
  MB : Xn = X / sum(X) (as bhattacharya re-normalises), R = sqrt(Xn); MB = -log(R_x . R_y)
       (a zero dot product gives +inf, kept as the largest possible distance).
Diagonal set to +inf (never a reference for itself). float64 throughout (numpy/BLAS on the CPU).

Check: 10,000 random pairs (i != j, np.random.default_rng(42)) per dataset and distance, plus an extra
'near' sample (2,000 random clips and their matrix nearest neighbour), where cancellation is largest, and (MB) up to 1,000 of the
infinite matrix entries, which the ported function must also give as +inf.
Writes work/dist_<ds>_<MKL|MB>.npy (M x M float64), work/ok_index_<ds>.npy, results/distance_check.csv.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, RES, WORK, tdms_module

BLOCK = 1024
REL_LIMIT = 1e-9


def mkl_matrix(X, eps, out):
    Xp = X + eps
    L = np.log(Xp)
    a = np.einsum("ij,ij->i", Xp, L)
    n_cells = X.shape[1]
    for s in range(0, len(X), BLOCK):
        e = min(s + BLOCK, len(X))
        P = Xp[s:e] @ L.T
        Q = L[s:e] @ Xp.T
        out[s:e] = (a[s:e, None] + a[None, :] - P - Q) / n_cells


def mb_matrix(X, out):
    R = np.sqrt(X / X.sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore"):
        for s in range(0, len(X), BLOCK):
            e = min(s + BLOCK, len(X))
            out[s:e] = -np.log(R[s:e] @ R.T)


def compare(D, S, f, pairs):
    m = D[pairs[:, 0], pairs[:, 1]]
    p = np.array([f(S[i], S[j]) for i, j in pairs])
    both_inf = np.isinf(m) & np.isinf(p) & (np.sign(m) == np.sign(p))
    fin = np.isfinite(m) & np.isfinite(p)
    absd = np.abs(m[fin] - p[fin])
    with np.errstate(divide="ignore", invalid="ignore"):
        reld = np.where(absd == 0, 0.0, absd / np.abs(p[fin]))
    return {"n_pairs": len(pairs), "max_abs_diff": float(absd.max()) if len(absd) else 0.0,
            "max_rel_diff": float(reld.max()) if len(reld) else 0.0,
            "n_inf_ported": int(np.isinf(p).sum()), "n_inf_matrix": int(np.isinf(m).sum()),
            "n_inf_mismatch": int((~fin & ~both_inf).sum()),
            "min_ported": float(p[np.isfinite(p)].min()) if np.isfinite(p).any() else np.nan,
            "max_ported_finite": float(p[np.isfinite(p)].max()) if np.isfinite(p).any() else np.nan}


def main():
    rows = []
    for ds in DATASETS:
        T = tdms_module(ds)
        info = pd.read_csv(os.path.join(RES, "tdms_clip_info.csv"))
        info = info[info.dataset == ds].reset_index(drop=True)
        cf = pd.read_csv(os.path.join(RES, f"clip_folds_{ds}.csv"))
        assert list(zip(cf.mbid, cf.chunk_index)) == list(zip(info.mbid, info.chunk_index))
        ok = np.flatnonzero(info.tdms_ok.values == 1)
        np.save(os.path.join(WORK, f"ok_index_{ds}.npy"), ok)
        S = np.load(os.path.join(WORK, f"tdms_{ds}.npy"), mmap_mode="r")[ok]
        S = np.ascontiguousarray(S)
        assert np.all(np.isfinite(S))
        M = len(S)
        X = S.reshape(M, -1)
        rng = np.random.default_rng(42)
        i = rng.integers(0, M, 12000)
        j = rng.integers(0, M, 12000)
        pairs = np.stack([i, j], 1)[i != j][:10000]
        assert len(pairs) == 10000
        near_i = rng.choice(M, 2000, replace=False)
        for name, fn in (("MKL", lambda o: mkl_matrix(X, T.EPS, o)), ("MB", lambda o: mb_matrix(X, o))):
            t0 = time.time()
            path = os.path.join(WORK, f"dist_{ds}_{name}.npy")
            D = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(M, M))
            fn(D)
            np.fill_diagonal(D, np.inf)
            D.flush()
            t_mat = time.time() - t0
            f = T.DISTANCES[name]
            near = np.stack([near_i, np.array([int(np.argmin(D[k])) for k in near_i])], 1)
            samples = [("random", pairs), ("near (matrix NN)", near)]
            ii, jj = np.nonzero(np.isinf(D) & ~np.eye(M, dtype=bool)) if name == "MB" else ([], [])
            if len(ii):  # infinite matrix entries: the ported function must also give +inf
                sel = np.random.default_rng(42).choice(len(ii), min(1000, len(ii)), replace=False)
                samples.append(("infinite matrix entries", np.stack([ii[sel], jj[sel]], 1)))
            for sample, pr in samples:
                r = compare(D, S, f, pr)
                off_inf = int(np.isinf(D).sum() - M)
                rows.append({"dataset": ds, "distance": name, "sample": sample, **r,
                             "n_clips_with_tdms": M, "n_offdiag_inf_full_matrix": off_inf,
                             "n_nan_full_matrix": int(np.isnan(D).sum()),
                             "pass_rel_le_1e-9": bool(r["max_rel_diff"] <= REL_LIMIT and r["n_inf_mismatch"] == 0),
                             "matrix_seconds": round(t_mat, 1)})
                print(rows[-1], flush=True)
            del D
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "distance_check.csv"), index=False)
    if not df["pass_rel_le_1e-9"].all():
        sys.exit("DISTANCE CHECK FAILED (stop and check)")
    print("DISTANCE CHECK PASSED")


if __name__ == "__main__":
    main()
