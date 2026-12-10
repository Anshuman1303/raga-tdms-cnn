"""Step 4: sanity checks on the port and on the MKL/MB agreement. Writes sanity_checks.json.

1. The vectorised histogram equals a literal (row-by-row, dict lookup) port of the authors'
   get2DRagaRepresentation loop, on 3 recordings.
2. MKL and MB distance matrices are different matrices; count how often their nearest
   neighbours differ in each protocol, and their Spearman rank correlation.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import tdms_common as T

data_root = sys.argv[1]
folds = pd.read_csv(os.path.join(T.RESULTS_DIR, "folds_cmd.csv"))
mbids = folds.mbid.tolist()
out = {}

# 1. literal port of the original loop
files = T.locate_feature_files(data_root, mbids[:3], [T.PITCH_EXT, T.TONIC_EXT])
raw = np.load(os.path.join(T.CACHE_DIR, "tdms_raw_counts.npz"))
lit_ok = []
for m in mbids[:3]:
    tp = np.loadtxt(T.long_path(files[m][T.PITCH_EXT]))
    tonic = float(np.loadtxt(T.long_path(files[m][T.TONIC_EXT])))
    hop = tp[1, 0] - tp[0, 0]
    dt = int(np.round(T.DELAY_TAP_S / hop))
    dc = T.get_delay_coordinates(tp[:, 1], 2, dt)
    sil = np.unique(np.append(np.where(dc[:, 0] < 60)[0], np.where(dc[:, 1] < 60)[0]))
    dc = np.delete(dc, sil, axis=0)
    mapp, bins = T.get_cent_bin_mapp((0, 1200), 10, 1)
    mtx = np.zeros((len(bins), len(bins)))
    for d in dc:  # verbatim loop body of the original (oct_fold == 1 branch)
        x_coord = int(1200 * np.log2(d[0] / tonic)) % 1200
        y_coord = int(1200 * np.log2(d[1] / tonic)) % 1200
        mtx[mapp[x_coord], mapp[y_coord]] += 1
    lit_ok.append(bool(np.array_equal(mtx, raw[m])))
out["literal_loop_equals_vectorised"] = {m: ok for m, ok in zip(mbids[:3], lit_ok)}

# Bin layout implied by the original getCentBinMapp(range=(0,1200), resolution=10, oct_fold=1)
mapp, bins = T.get_cent_bin_mapp((0, 1200), 10, 1)
cents_per_bin = pd.Series(mapp).groupby(pd.Series(mapp)).apply(lambda s: [int(s.index.min()), int(s.index.max())])
out["original_binning"] = {
    "n_bins": int(len(bins)),
    "bin_cent_ranges_first5": {int(b): r for b, r in cents_per_bin.iloc[:5].items()},
    "bin_cent_ranges_last2": {int(b): r for b, r in cents_per_bin.iloc[-2:].items()},
    "bin_width_counts": {int(k): int(v) for k, v in
                         pd.Series([r[1] - r[0] + 1 for r in cents_per_bin]).value_counts().sort_index().items()},
}

# 2. MKL vs MB
D1 = np.load(os.path.join(T.CACHE_DIR, "dist_MKL.npy"))
D2 = np.load(os.path.join(T.CACHE_DIR, "dist_MB.npy"))
iu = np.triu_indices(len(mbids), 1)
out["mkl_mb_matrices_identical"] = bool(np.array_equal(D1, D2))
out["mkl_mb_spearman_upper_triangle"] = float(spearmanr(D1[iu], D2[iu]).statistic)
preds = pd.read_csv(os.path.join(T.RESULTS_DIR, "predictions.csv"))
diff = {}
for p in "ABCDEF":
    a = preds[(preds.protocol == p) & (preds.variant == "MKL")].set_index("mbid")
    b = preds[(preds.protocol == p) & (preds.variant == "MB")].set_index("mbid").reindex(a.index)
    diff[p] = {"n_nn_differs": int((a.nn_mbid != b.nn_mbid).sum()),
               "n_pred_raga_differs": int((a.predicted_raga != b.predicted_raga).sum()),
               "n_correct_differs": int((a.correct != b.correct).sum())}
out["mkl_vs_mb_by_protocol"] = diff
json.dump(out, open(os.path.join(T.RESULTS_DIR, "sanity_checks.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
assert all(lit_ok)
