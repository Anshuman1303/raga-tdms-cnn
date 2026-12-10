"""Step 2: for every dataset and surface setting (alpha, sigma), all distances the baselines need.

Surfaces: T.post_process(counts, alpha, sigma, normalize=2) (ported, unchanged; tau 0.3 s, 10-cent bins,
octave-folded 121 x 121) for the clips with a TDMS and for every whole recording.

Distances (matrix formulation of the ported functions, as experiments/clip-leakage-compmusic/results/code/s03_distances.py):
  MKL(x, y) = (a_x + a_y - X'.L_y - Y'.L_x) / n_cells,  X' = x + EPS, L = log X', a_x = X'.L_x
  MB(x, y)  = -log( sqrt(x / sum x) . sqrt(y / sum y) );  +inf (zero overlap) is kept as the largest
              finite double, so it ranks last but is still a reference.

For each clip with a TDMS (query), protocol P in (D, E, F) and reference set:
  test: reference clips/recordings in the four folds other than the query's fold f;
  val : reference clips/recordings in the three folds other than f and (f - 1) % 5 (the training folds when
        fold f is the validation fold of test fold (f - 1) % 5; the TDMS-CNN uses the same folds).
stores
  nn_idx_<d>, nn_dist_<d>  (M, 3, 2, 100): the 100 nearest reference clips, sorted by (distance, clip row);
  rec_<d>                  (M, R): distance to every whole recording (masked at evaluation time);
  cm_<d>, rm_<d>           (M, 3, 2, C): distance to each raga's mean clip surface / mean whole-recording
                           surface over the reference set.
Index space: rows of ok_index_<ds> (clips with a TDMS). P axis order D, E, F; refset axis order test, val.

Writes work/nb_<ds>_<setting>.npz (one file per dataset and setting; existing files are skipped, so the
run can be resumed) and appends timings to work/s02_timing.csv.
Order: the default setting (0.75, 2) for both datasets first, then the rest of the 3 x 3 grid.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ALPHAS, BIG, DATASETS, DEFAULT, K_MAX, PROTOCOL_COL, PROTOCOLS, SIGMAS, WORK,  # noqa: E402
                    clip_table, label_map, rec_table, setting_tag, tdms_module)

import numpy as np  # noqa: E402

BLOCK = 1024


def surfaces(T, counts, alpha, sigma):
    out = np.empty((len(counts), counts.shape[1] * counts.shape[2]), dtype=np.float64)
    for i in range(len(counts)):
        out[i] = T.post_process(counts[i].astype(np.float64), alpha, sigma, 2).ravel()
    assert np.all(np.isfinite(out))
    return out


def ref_side(Y, eps):
    """MKL and MB reference-side arrays of surfaces Y (rows)."""
    Yp = Y + eps
    Ly = np.log(Yp)
    ay = np.einsum("ij,ij->i", Yp, Ly)
    Ry = np.sqrt(Y / Y.sum(axis=1, keepdims=True))
    return Yp, Ly, ay, Ry


def dists(Xp, L, a, R, ref, n_cells):
    """MKL and MB from query rows (Xp, L, a, R) to reference surfaces ref (rows)."""
    Yp, Ly, ay, Ry = ref
    mkl = (a[:, None] + ay[None, :] - Xp @ Ly.T - L @ Yp.T) / n_cells
    with np.errstate(divide="ignore"):
        mb = -np.log(R @ Ry.T)
    return mkl, np.where(np.isinf(mb), BIG, mb)


def ref_masks(fq, fr):
    """test / val reference masks between query folds fq (n,) and reference folds fr (m,)."""
    test = fr[None, :] != fq[:, None]
    val = test & (fr[None, :] != ((fq - 1) % 5)[:, None])
    return test, val


def topk(D, mask):
    Dm = np.where(mask, D, np.inf)
    part = np.argpartition(Dm, K_MAX - 1, axis=1)[:, :K_MAX]
    d = np.take_along_axis(Dm, part, axis=1)
    o = np.lexsort((part, d), axis=1)
    part = np.take_along_axis(part, o, axis=1)
    d = np.take_along_axis(d, o, axis=1)
    assert np.all(np.isfinite(d)), "fewer than K_MAX references"
    return part.astype(np.int32), d


def run(ds, alpha, sigma, timing):
    tag = setting_tag(alpha, sigma)
    path = os.path.join(WORK, f"nb_{ds}_{tag}.npz")
    if os.path.exists(path):
        print(f"{ds} {tag}: exists, skipped", flush=True)
        return
    t0 = time.time()
    T = tdms_module(ds)
    ct, ok = clip_table(ds)
    rt = rec_table(ds)
    lab, ragas = label_map(ct)
    C = len(ragas)
    y = ct.raga_id.map(lab).values[ok]
    yr = rt.raga_id.map(lab).values
    Fq = {p: ct[PROTOCOL_COL[p]].values[ok].astype(int) for p in PROTOCOLS}
    Fr = {p: rt[PROTOCOL_COL[p]].values.astype(int) for p in PROTOCOLS}
    counts = np.load(os.path.join(WORK, f"counts_clip_{ds}.npy"), mmap_mode="r")
    X = surfaces(T, counts[ok], alpha, sigma)
    Rs = surfaces(T, np.load(os.path.join(WORK, f"counts_rec_{ds}.npy")), alpha, sigma)
    M, n_cells = X.shape
    t_surf = time.time() - t0

    # class means over every (protocol, query fold, reference set)
    means_c, means_r = {}, {}
    for p in PROTOCOLS:
        for f in range(5):
            for r, excl in (("test", {f}), ("val", {f, (f - 1) % 5})):
                selc = ~np.isin(Fq[p], list(excl))
                selr = ~np.isin(Fr[p], list(excl))
                means_c[(p, f, r)] = np.stack([X[selc & (y == c)].mean(axis=0) for c in range(C)])
                means_r[(p, f, r)] = np.stack([Rs[selr & (yr == c)].mean(axis=0) for c in range(C)])

    # query side (in place to save memory): R = sqrt(X / sum X), then X -> X + EPS, L = log(X + EPS)
    R = np.sqrt(X / X.sum(axis=1, keepdims=True))
    X += T.EPS
    Xp = X
    L = np.log(Xp)
    a = np.einsum("ij,ij->i", Xp, L)

    out = {}
    rec_mkl, rec_mb = dists(Xp, L, a, R, ref_side(Rs, T.EPS), n_cells)
    out["rec_MKL"], out["rec_MB"] = rec_mkl, rec_mb
    for nm, means in (("cm", means_c), ("rm", means_r)):
        for d in ("MKL", "MB"):
            out[f"{nm}_{d}"] = np.full((M, 3, 2, C), np.nan)
        for pi, p in enumerate(PROTOCOLS):
            for f in range(5):
                q = np.flatnonzero(Fq[p] == f)
                for ri, r in enumerate(("test", "val")):
                    mk, mb = dists(Xp[q], L[q], a[q], R[q], ref_side(means[(p, f, r)], T.EPS), n_cells)
                    out[f"{nm}_MKL"][q, pi, ri] = mk
                    out[f"{nm}_MB"][q, pi, ri] = mb
    for d in ("MKL", "MB"):
        out[f"nn_idx_{d}"] = np.empty((M, 3, 2, K_MAX), dtype=np.int32)
        out[f"nn_dist_{d}"] = np.empty((M, 3, 2, K_MAX))
    n_big = {"MKL": 0, "MB": 0}
    t1 = time.time()
    for s in range(0, M, BLOCK):
        e = min(s + BLOCK, M)
        P = Xp[s:e] @ L.T
        Q = L[s:e] @ Xp.T
        Dk = (a[s:e, None] + a[None, :] - P - Q) / n_cells
        del P, Q
        with np.errstate(divide="ignore"):
            Db = -np.log(R[s:e] @ R.T)
        Db[np.isinf(Db)] = BIG
        rows = np.arange(s, e)
        Dk[rows - s, rows] = np.inf
        Db[rows - s, rows] = np.inf
        for pi, p in enumerate(PROTOCOLS):
            mt, mv = ref_masks(Fq[p][s:e], Fq[p])
            for ri, m in enumerate((mt, mv)):
                for d, D in (("MKL", Dk), ("MB", Db)):
                    idx, dd = topk(D, m)
                    out[f"nn_idx_{d}"][s:e, pi, ri] = idx
                    out[f"nn_dist_{d}"][s:e, pi, ri] = dd
                    n_big[d] += int((dd == BIG).sum())
        print(f"  {ds} {tag} rows {e}/{M} {time.time() - t0:.0f}s", flush=True)
    t_nn = time.time() - t1
    out["y"] = y
    out["ok"] = ok
    tmp = path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    with open(timing, "a") as fh:
        fh.write(f"{ds},{alpha},{sigma},{M},{t_surf:.1f},{t_nn:.1f},{time.time() - t0:.1f},"
                 f"{n_big['MKL']},{n_big['MB']}\n")
    print(f"{ds} {tag}: done in {time.time() - t0:.0f}s (surfaces {t_surf:.0f}s, clip matrix {t_nn:.0f}s); "
          f"neighbour entries at infinite MB distance: {n_big['MB']}", flush=True)


def main():
    timing = os.path.join(WORK, "s02_timing.csv")
    if not os.path.exists(timing):
        with open(timing, "w") as fh:
            fh.write("dataset,alpha,sigma,n_clips_with_tdms,surface_s,clip_matrix_s,total_s,"
                     "n_nn_entries_inf_MKL,n_nn_entries_inf_MB\n")
    grid = [DEFAULT] + [(a, s) for a in ALPHAS for s in SIGMAS if (a, s) != DEFAULT]
    only_default = len(sys.argv) > 1 and sys.argv[1] == "default"
    for alpha, sigma in (grid[:1] if only_default else grid):
        for ds in DATASETS:
            run(ds, alpha, sigma, timing)


if __name__ == "__main__":
    main()
