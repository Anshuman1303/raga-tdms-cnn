"""Step 1a: network inputs from the stored clip TDMS surfaces (no TDMS recomputation).

The stored surface (clip-leakage run, tdms_common.post_process) is already power-compressed (alpha 0.75),
Gaussian-smoothed (sigma 2 bins, mode 'reflect') and L1-normalised (sum 1), 121 x 121 bins of 10 cents.
With octave folding, bin 0 holds cents 0-4 and bin 120 holds cents 1195-1199 (get_cent_bin_mapp), so the
two are halves of the same 10-cent bin centred on Sa. Transform (both axes):
  1. fold:  row 120 added to row 0, then column 120 added to column 0 -> 120 x 120, a regular torus grid
            (bin j centred on 10 j cents above Sa); the sum stays 1;
  2. sqrt(120 * 120 * x): square-root (Hellinger) map, the embedding in which the Bhattacharyya
            coefficient is a dot product; scaling by the cell count gives values of order 1.
No further compression or normalisation. Clips without a TDMS get an all-zero input and ok = 0
(never used for training; counted incorrect at test).

Writes work/x_<ds>.npy (N x 120 x 120 float32) and work/inputs_info.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CL_WORK, DATASETS, WORK, clip_table

BLOCK = 1000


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
        S = np.load(os.path.join(CL_WORK, f"tdms_{ds}.npy"), mmap_mode="r")
        N = len(ct)
        X = np.lib.format.open_memmap(os.path.join(WORK, f"x_{ds}.npy"), mode="w+", dtype=np.float32,
                                      shape=(N, 120, 120))
        okm = ct.tdms_ok.values == 1
        sums, mins, nan_rows = [], [], 0
        for s in range(0, N, BLOCK):
            e = min(s + BLOCK, N)
            b = np.array(S[s:e])
            bad = ~okm[s:e]
            assert np.all(np.isnan(b[bad])) and np.all(np.isfinite(b[~bad]))
            nan_rows += int(bad.sum())
            b[bad] = 0.0
            f = fold_torus(b)
            sums.append(f[~bad].sum(axis=(1, 2)))
            mins.append(f[~bad].min(axis=(1, 2)) if (~bad).any() else np.array([]))
            X[s:e] = np.sqrt(120 * 120 * f).astype(np.float32)
        X.flush()
        sums, mins = np.concatenate(sums), np.concatenate(mins)
        xs = np.asarray(X[ok[:2000]])
        info[ds] = {"n_clips": N, "n_tdms_ok": int(okm.sum()), "n_no_tdms": nan_rows,
                    "folded_sum_min": float(sums.min()), "folded_sum_max": float(sums.max()),
                    "folded_min_value": float(mins.min()),
                    "input_mean_first2000_ok": float(xs.mean()), "input_sd_first2000_ok": float(xs.std()),
                    "input_max_first2000_ok": float(xs.max())}
        print(ds, info[ds], flush=True)
    json.dump(info, open(os.path.join(WORK, "inputs_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
