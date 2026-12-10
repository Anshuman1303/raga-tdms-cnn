"""Check 1: 1-NN on the 120-bin 1-D distributions with the Bhattacharyya-type distance of TDMS MB.

d(p, q) = -log(sum_i sqrt(p_i q_i)) with p, q divided by their sums (as tdms_common.bhattacharya), computed
in float64 as -log(R_p . R_q), R = sqrt(p / sum p) (zero dot product -> +inf, the largest distance).
Reference set of a test clip in fold k = clips with a TDMS in the four other folds of the protocol's fold
column (D, E, F). Nearest neighbour = minimum; exact ties (equal float64 values) broken by rng.choice with
one np.random.default_rng(42) per (input, dataset, protocol), test clips in clip order. Clips without a TDMS
get no prediction and count as incorrect. Inputs: marg (marginal of the folded TDMS surface) and hist (pitch
histogram from the pitch track), work/in1d_<input>_<ds>.npy.

Writes work/nn1d_predictions.csv.gz and work/nn1d_stats.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, PROTOCOL_COL, PROTOCOLS, WORK, clip_table

BLOCK = 1024


def main():
    out, stats = [], []
    for inp in ("marg", "hist"):
        for ds in DATASETS:
            ct, ok = clip_table(ds)
            N, M = len(ct), len(ok)
            P = np.load(os.path.join(WORK, f"in1d_{inp}_{ds}.npy"))[ok]
            R = np.sqrt(P / P.sum(axis=1, keepdims=True))
            mb, ci, raga = ct.mbid.values, ct.chunk_index.values, ct.raga_id.values
            for p in PROTOCOLS:
                fo = ct[PROTOCOL_COL[p]].values[ok]
                rng = np.random.default_rng(42)
                nn, dist, ntied = np.zeros(M, dtype=np.int64), np.zeros(M), np.zeros(M, dtype=np.int64)
                with np.errstate(divide="ignore"):
                    for s in range(0, M, BLOCK):
                        e = min(s + BLOCK, M)
                        D = -np.log(R[s:e] @ R.T)
                        D[fo[None, :] == fo[s:e, None]] = np.inf
                        best = D.min(axis=1)
                        assert np.all(np.isfinite(best))
                        for r in range(e - s):
                            tied = np.flatnonzero(D[r] == best[r])
                            c = int(tied[0]) if len(tied) == 1 else int(rng.choice(tied))
                            nn[s + r], dist[s + r], ntied[s + r] = c, best[r], len(tied)
                pred = np.full(N, "<none>", dtype=object)
                pred[ok] = raga[ok[nn]]
                nd = np.full(N, np.nan)
                nd[ok] = dist
                df = pd.DataFrame({"input": inp, "dataset": ds, "protocol": p, "fold": ct[PROTOCOL_COL[p]].values,
                                   "mbid": mb, "chunk_index": ci, "true": raga, "pred": pred,
                                   "nn_distance": nd, "tdms_ok": ct.tdms_ok.values})
                df["correct"] = (df.pred == df.true).astype(int)
                out.append(df)
                stats.append({"input": inp, "dataset": ds, "protocol": p, "n_clips": N, "n_with_tdms": M,
                              "n_tied_predictions": int((ntied > 1).sum()), "clip_acc": 100 * df.correct.mean()})
                print(stats[-1], flush=True)
    pd.concat(out).to_csv(os.path.join(WORK, "nn1d_predictions.csv.gz"), index=False, compression="gzip")
    pd.DataFrame(stats).to_csv(os.path.join(WORK, "nn1d_stats.csv"), index=False)


if __name__ == "__main__":
    main()
