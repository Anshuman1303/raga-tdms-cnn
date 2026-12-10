"""Step 2: compute one TDMS per recording, cache it, and save tdms_features.npz.

Usage: python 02_compute_tdms.py <CMD features root>
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy

import tdms_common as T

data_root = sys.argv[1]
folds = pd.read_csv(os.path.join(T.RESULTS_DIR, "folds_cmd.csv"))
mbids = folds.mbid.tolist()

files = T.locate_feature_files(data_root, mbids, [T.PITCH_EXT, T.TONIC_EXT])
feat_root = os.path.abspath(os.path.join(data_root, "features"))

# The reader must be bit-identical to np.loadtxt (used by the original code).
for m in mbids[:2]:
    a = T.read_pitch(files[m][T.PITCH_EXT])
    b = np.loadtxt(T.long_path(files[m][T.PITCH_EXT]))
    assert a.shape == b.shape and np.array_equal(a, b), m
print("read_pitch == np.loadtxt on 2 files: OK")

raw, final, rows = {}, {}, []
t0 = time.time()
for i, m in enumerate(mbids):
    tp = T.read_pitch(files[m][T.PITCH_EXT])
    tonic = float(np.loadtxt(T.long_path(files[m][T.TONIC_EXT])))
    mtx, info = T.phase_space_emb_pitch_signal(tp, tonic)
    s = T.post_process(mtx)
    raw[m] = mtx
    final[m] = s
    rows.append({
        "mbid": m,
        "pitch_file": os.path.relpath(T.strip_long_path(files[m][T.PITCH_EXT]), feat_root).replace("\\", "/"),
        "tonic_file": os.path.relpath(T.strip_long_path(files[m][T.TONIC_EXT]), feat_root).replace("\\", "/"),
        "tonic_hz": tonic, **info,
        "raw_count_sum": int(mtx.sum()),
        "surface_shape": "x".join(map(str, s.shape)),
        "final_sum": float(s.sum()),
        "n_zero_cells_final": int((s == 0).sum()),
        "min_cell_final": float(s.min()),
    })
    if (i + 1) % 25 == 0:
        print(f"{i + 1}/{len(mbids)}  {time.time() - t0:.0f}s", flush=True)

info = pd.DataFrame(rows)
info.to_csv(os.path.join(T.RESULTS_DIR, "tdms_feature_info.csv"), index=False)
np.savez_compressed(os.path.join(T.RESULTS_DIR, "tdms_features.npz"), **final)
os.makedirs(T.CACHE_DIR, exist_ok=True)
np.savez_compressed(os.path.join(T.CACHE_DIR, "tdms_raw_counts.npz"), **raw)

params = {
    "pitch_ext": T.PITCH_EXT, "tonic_ext": T.TONIC_EXT,
    "delay_tap_s": T.DELAY_TAP_S, "tau_frames_values": sorted(set(int(x) for x in info.tau_frames)),
    "hop_s_values": sorted(set(round(float(x), 9) for x in info.hop_s)),
    "min_pitch_hz": T.MIN_PITCH_HZ, "resolution_cents": T.RESOLUTION, "range_cents": T.RANGE_CENTS,
    "oct_fold": T.OCT_FOLD, "n_bins": int(final[mbids[0]].shape[0]),
    "compression_alpha": T.COMPRESSION, "gaussian_sigma_bins": T.SMOOTH_SIGMA,
    "gaussian_filter": "scipy.ndimage.gaussian_filter defaults: mode='reflect', truncate=4.0 (17 taps at sigma=2)",
    "normalize": "L1 (divide by sum)", "kld_eps": T.EPS, "seed": T.SEED,
    "scipy_version": scipy.__version__, "numpy_version": np.__version__,
    "n_recordings_with_zero_cells": int((info.n_zero_cells_final > 0).sum()),
    "runtime_s": round(time.time() - t0, 1),
}
json.dump(params, open(os.path.join(T.RESULTS_DIR, "params.json"), "w"), indent=2)
print(json.dumps(params, indent=2))
