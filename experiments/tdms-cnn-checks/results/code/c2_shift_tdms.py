"""Check 2 step 3: TDMS 1-NN (MKL and MB) at clip level, protocol D, with the test surfaces shifted by s bins
along both pitch axes (a tonic error of 10 s cents) and the reference surfaces unshifted.

Shift. The stored surfaces are 121 x 121; bins 0 and 120 are the two halves of the 10-cent bin centred on Sa.
A shifted test surface is built as
  1. fold to the 120 x 120 torus (bin 120 added to bin 0 on both axes; as the network input),
  2. np.roll by (s, s) along both axes: new[i, j] = old[i - s, j - s] (mod 120), so the melody moves up by
     s bins, i.e. every pitch reads 10 s cents higher, as when the tonic is estimated 10 s cents too low;
     s = +50 (= -70) is the surface obtained with Pa as the tonic, s = +70 (= -50) with Ma as the tonic,
  3. unfold to 121 x 121: torus row 0 split equally between rows 0 and 120, then column 0 equally between
     columns 0 and 120 (the split of the Sa bin between its two halves is not recoverable after a shift).
  s = 0 is the stored surface itself (no fold/unfold). '0u' is steps 1 and 3 without a roll, run as a
  diagnostic of the unfold convention alone.

Rule: as the pilot's TDMS baseline (experiments/tdms-cnn-pilot/results/code/s00_tdms_baseline.py), protocol D:
  reference set of a test clip in fold k = clips with a TDMS in the four other folds (fold_recording); the
  float64 matrix formulation of the clip-leakage run (s03_distances.py: MKL = (a_x + a_y - X'.L_y - Y'.L_x) /
  n_cells, X' = X + EPS, L = log X'; MB = -log(R_x . R_y), R = sqrt(X / sum X)) shortlists every reference
  within tol = 1e-7 |min| + 1e-13 of the masked minimum; the unchanged ported distance function
  (tdms_common.kld_symm / bhattacharya) is evaluated on the shortlist; minimum; exact ties broken by
  rng.choice with one np.random.default_rng(42) per (dataset, variant, shift), test clips in clip order.
  Asserted: no nearest neighbour at +inf; tol(best) > 100 x the largest matrix-vs-ported difference seen in
  the clip-leakage distance check and in this run's own checks (all shortlist candidates plus random pairs).

Order: s = 0 is computed first for all test clips and asserted to reproduce the stored protocol-D clip
predictions (pred, nn_mbid, nn_chunk_index, correct; experiments/tdms-cnn-pilot/results/predictions_tdms.csv) exactly,
before any other shift is computed.

Writes work/shift/tdms_<ds>_<variant>.csv.gz (one row per clip and shift) and work/shift/tdms_<ds>_check.json.
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CL_RES, CL_WORK, PILOT_RES, WORK, clip_table, tdms_module

SHIFTS = ["0", "0u", "1", "-1", "2", "-2", "3", "-3", "5", "-5", "10", "-10", "20", "-20", "50", "70"]
BLOCK = 512
N_RANDOM_PER_BLOCK = 20


def tol(best):
    return 1e-7 * np.abs(best) + 1e-13


def fold_torus(s):
    s = s.copy()
    s[:, 0, :] += s[:, 120, :]
    s = s[:, :120, :]
    s[:, :, 0] += s[:, :, 120]
    return s[:, :, :120]


def unfold(t):
    u = np.zeros((len(t), 121, 121))
    u[:, :120, :120] = t
    u[:, 120, :] = u[:, 0, :] / 2
    u[:, 0, :] /= 2
    u[:, :, 120] = u[:, :, 0] / 2
    u[:, :, 0] /= 2
    return u


def make_shift(sb, s):
    if s == "0":
        return sb
    t = fold_torus(sb)
    if s != "0u":
        t = np.roll(t, (int(s), int(s)), axis=(1, 2))
    return unfold(t)


class Variant:
    def __init__(self, name, X, T):
        self.name, self.f, self.eps = name, T.DISTANCES[name], T.EPS
        self.n_cells = X.shape[1]
        if name == "MKL":
            self.Xp = X + T.EPS
            self.L = np.log(self.Xp)
            self.a = np.einsum("ij,ij->i", self.Xp, self.L)
        else:
            self.R = np.sqrt(X / X.sum(axis=1, keepdims=True))

    def block(self, Xb):
        if self.name == "MKL":
            Xp = Xb + self.eps
            L = np.log(Xp)
            a = np.einsum("ij,ij->i", Xp, L)
            return (a[:, None] + self.a[None, :] - Xp @ self.L.T - L @ self.Xp.T) / self.n_cells
        Rb = np.sqrt(Xb / Xb.sum(axis=1, keepdims=True))
        with np.errstate(divide="ignore"):
            return -np.log(Rb @ self.R.T)


def run_shift(s, V, S_mm, ok, fo, max_abs_ref, rng_pairs, log_every=10):
    """1-NN for every clip with a TDMS at shift s; returns per-ok-row results and check statistics."""
    M = len(ok)
    rng = np.random.default_rng(42)
    nn = np.zeros(M, dtype=np.int64)
    dist = np.zeros(M)
    n_tied = np.zeros(M, dtype=np.int64)
    n_short = np.zeros(M, dtype=np.int64)
    max_short_diff, max_rand_diff, min_tol = 0.0, 0.0, np.inf
    rows0 = []
    for bi, st in enumerate(range(0, M, BLOCK)):
        e = min(st + BLOCK, M)
        sb = make_shift(np.array(S_mm[ok[st:e]]), s)
        assert np.all(np.isfinite(sb)) and np.allclose(sb.sum(axis=(1, 2)), 1.0)
        D = V.block(sb.reshape(e - st, -1))
        fr = fo[st:e]
        mask = fo[None, :] != fr[:, None]
        Dm = np.where(mask, D, np.inf)
        best = Dm.min(axis=1)
        assert np.all(np.isfinite(best)), f"{V.name} shift {s}: nearest neighbour at infinite distance"
        min_tol = min(min_tol, float(tol(best).min()))
        for r in range(e - st):
            assert tol(best[r]) > 100 * max_abs_ref
            cand = np.flatnonzero(Dm[r] <= best[r] + tol(best[r]))
            pdist = np.array([V.f(sb[r], S_mm[ok[c]]) for c in cand])
            assert np.all(np.isfinite(pdist))
            max_short_diff = max(max_short_diff, float(np.abs(pdist - Dm[r, cand]).max()))
            tied = cand[pdist == pdist.min()]
            c = int(tied[0]) if len(tied) == 1 else int(rng.choice(tied))
            i = st + r
            nn[i], dist[i], n_tied[i], n_short[i] = c, float(pdist[cand == c][0]), len(tied), len(cand)
        # random-pair check of the matrix values against the ported function
        for r in rng_pairs.choice(e - st, min(N_RANDOM_PER_BLOCK, e - st), replace=False):
            c = int(rng_pairs.choice(np.flatnonzero(mask[r])))
            pv = V.f(sb[r], S_mm[ok[c]])
            if np.isfinite(pv) or np.isfinite(D[r, c]):
                max_rand_diff = max(max_rand_diff, float(abs(pv - D[r, c])))
        if s == "0":
            rows0.append((st, e))
        if bi % log_every == 0:
            print(f"  {V.name} shift {s}: block {bi} ({e}/{M})", flush=True)
    return nn, dist, n_tied, n_short, {"max_abs_matrix_vs_ported_shortlist": max_short_diff,
                                       "max_abs_matrix_vs_ported_random": max_rand_diff, "min_tol": min_tol}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variants", nargs="*", default=["MKL", "MB"])
    a = ap.parse_args()
    ds = a.dataset
    os.makedirs(os.path.join(WORK, "shift"), exist_ok=True)
    T = tdms_module(ds)
    ct, ok = clip_table(ds)
    N, M = len(ct), len(ok)
    S_mm = np.load(os.path.join(CL_WORK, f"tdms_{ds}.npy"), mmap_mode="r")
    assert S_mm.shape == (N, 121, 121)
    fo = ct.fold_recording.values[ok]
    chk = pd.read_csv(os.path.join(CL_RES, "distance_check.csv"))
    pub = pd.read_csv(os.path.join(PILOT_RES, "predictions_tdms.csv"), keep_default_na=False,
                      na_values={"nn_distance": [""]})
    check_path = os.path.join(WORK, "shift", f"tdms_{ds}_check.json")
    checks = json.load(open(check_path)) if os.path.exists(check_path) else {}
    mb, ci, raga = ct.mbid.values, ct.chunk_index.values, ct.raga_id.values
    for vname in a.variants:
        out_path = os.path.join(WORK, "shift", f"tdms_{ds}_{vname}.csv.gz")
        if os.path.exists(out_path):
            print(f"{ds} {vname}: done, skipping", flush=True)
            continue
        t0 = time.time()
        X = np.array(S_mm[ok]).reshape(M, -1)
        V = Variant(vname, X, T)
        del X
        max_abs_ref = float(chk[(chk.dataset == ds) & (chk.distance == vname)].max_abs_diff.max())
        rng_pairs = np.random.default_rng(12345)
        P = pub[(pub.dataset == ds) & (pub.protocol == "D") & (pub.variant == vname)].reset_index(drop=True)
        assert list(P.mbid) == list(mb) and list(P.chunk_index) == list(ci)
        D_stored = np.load(os.path.join(CL_WORK, f"dist_{ds}_{vname}.npy"), mmap_mode="r")
        recs, vchecks = [], {}
        for s in SHIFTS:
            ts = time.time()
            nn, dist, n_tied, n_short, st = run_shift(s, V, S_mm, ok, fo, max_abs_ref, rng_pairs)
            pred = np.full(N, "<none>", dtype=object)
            pred[ok] = raga[ok[nn]]
            nn_mb = np.full(N, "", dtype=object)
            nn_mb[ok] = mb[ok[nn]]
            nn_ci = np.full(N, -1)
            nn_ci[ok] = ci[ok[nn]]
            nd = np.full(N, np.nan)
            nd[ok] = dist
            correct = (pred == raga).astype(int)
            if s == "0":  # must reproduce the stored protocol-D clip predictions exactly
                okm = ct.tdms_ok.values == 1
                same = {"pred": bool((pred[okm] == P.pred.values[okm]).all()),
                        "nn_mbid": bool((nn_mb[okm] == P.nn_mbid.values[okm]).all()),
                        "nn_chunk_index": bool((nn_ci[okm] == P.nn_chunk_index.values[okm]).all()),
                        "correct": bool((correct == P.correct.values).all()),
                        "nn_distance_max_abs_diff": float(np.nanmax(np.abs(nd[okm] - P.nn_distance.values[okm])))}
                # matrix rows of s = 0 against the stored matrix (first block)
                Db = V.block(np.array(S_mm[ok[:BLOCK]]).reshape(BLOCK, -1))
                Ds = np.array(D_stored[:BLOCK])
                offd = ~np.isinf(Ds)
                same["first_block_max_abs_diff_vs_stored_matrix"] = float(np.abs(Db[offd] - Ds[offd]).max())
                print(f"{ds} {vname} s=0 reproduction: {same}", flush=True)
                if not (same["pred"] and same["nn_mbid"] and same["nn_chunk_index"] and same["correct"]):
                    json.dump({**checks, f"{vname}_s0": same, "status": "S0 REPRODUCTION FAILED"},
                              open(check_path, "w"), indent=1)
                    sys.exit(f"{ds} {vname}: s = 0 does not reproduce the stored predictions")
                vchecks["s0_reproduction"] = same
            acc = 100 * correct.mean()
            vchecks[f"shift_{s}"] = {**st, "n_tied_predictions": int((n_tied > 1).sum()),
                                     "n_shortlist_gt1": int((n_short > 1).sum()), "clip_acc": acc,
                                     "seconds": round(time.time() - ts, 1)}
            assert 100 * max(st["max_abs_matrix_vs_ported_shortlist"], st["max_abs_matrix_vs_ported_random"]) \
                < st["min_tol"], (s, st)
            print(f"{ds} {vname} shift {s}: clip acc {acc:.3f} ({time.time() - ts:.0f}s) {st}", flush=True)
            recs.append(pd.DataFrame({"dataset": ds, "variant": vname, "shift": s, "fold": ct.fold_recording.values,
                                      "mbid": mb, "chunk_index": ci, "true": raga, "pred": pred, "nn_mbid": nn_mb,
                                      "nn_chunk_index": nn_ci, "nn_distance": nd, "correct": correct,
                                      "tdms_ok": ct.tdms_ok.values}))
        pd.concat(recs).to_csv(out_path + ".tmp", index=False, compression="gzip")
        os.replace(out_path + ".tmp", out_path)
        vchecks["max_abs_ref_distance_check"] = max_abs_ref
        vchecks["seconds"] = round(time.time() - t0, 1)
        checks[vname] = vchecks
        json.dump(checks, open(check_path, "w"), indent=1)
        del V
    print(f"{ds} done", flush=True)


if __name__ == "__main__":
    main()
