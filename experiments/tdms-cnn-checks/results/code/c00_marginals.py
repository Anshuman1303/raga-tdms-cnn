"""Check 1 input (primary): the 120-bin marginal of the same per-clip folded TDMS surface.

For each clip with a TDMS: the stored 121 x 121 surface (float64) is folded to the 120 x 120 torus exactly as
the pilot's s01_prepare_inputs.fold_torus (bin 120 added to bin 0 on both axes; sum 1), and the rows are summed
over the columns: m[i] = sum_j x[i, j], a 120-bin octave-folded, tonic-relative distribution of the pitch at
time t (row axis), sum 1. It keeps everything in the surface except the time-delay (2-D) structure.
Asserted: equal (max abs difference <= 1e-6 of the bin values) to the same marginal computed from the stored
network input, x = input^2 / 14400 (float32 rounding only).
Clips without a TDMS get an all-zero row (never trained on; no prediction at test).

Writes work/in1d_marg_<ds>.npy (N x 120 float64) and work/in1d_marg_info.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CL_WORK, DATASETS, PILOT_WORK, WORK, clip_table


def fold_torus(s):
    s = s.copy()
    s[:, 0, :] += s[:, 120, :]
    s = s[:, :120, :]
    s[:, :, 0] += s[:, :, 120]
    return s[:, :, :120]


def main():
    info = {}
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        N = len(ct)
        S = np.load(os.path.join(CL_WORK, f"tdms_{ds}.npy"), mmap_mode="r")
        X = np.load(os.path.join(PILOT_WORK, f"x_{ds}.npy"), mmap_mode="r")
        okm = ct.tdms_ok.values == 1
        M = np.zeros((N, 120))
        maxdiff = 0.0
        for s in range(0, N, 1000):
            e = min(s + 1000, N)
            b = np.array(S[s:e])
            bad = ~okm[s:e]
            assert np.all(np.isnan(b[bad])) and np.all(np.isfinite(b[~bad]))
            b[bad] = 0.0
            f = fold_torus(b)
            M[s:e] = f.sum(axis=2)
            xs = np.asarray(X[s:e], dtype=np.float64) ** 2 / 14400.0
            maxdiff = max(maxdiff, float(np.abs(xs.sum(axis=2) - M[s:e]).max()))
        sums = M[okm].sum(1)
        assert np.allclose(sums, 1.0, atol=1e-12), (sums.min(), sums.max())
        assert maxdiff <= 1e-6, maxdiff
        np.save(os.path.join(WORK, f"in1d_marg_{ds}.npy"), M)
        info[ds] = {"n_clips": N, "n_ok": int(okm.sum()), "sum_min": float(sums.min()), "sum_max": float(sums.max()),
                    "max_abs_diff_vs_stored_input": maxdiff, "min_bin_value_ok": float(M[okm].min()),
                    "mean_sqrt120m_ok": float(np.sqrt(120 * M[okm]).mean())}
        print(ds, info[ds], flush=True)
    json.dump(info, open(os.path.join(WORK, "in1d_marg_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
