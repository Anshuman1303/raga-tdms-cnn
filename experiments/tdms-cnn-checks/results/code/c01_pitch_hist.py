"""Check 1 input (secondary): a 120-bin tonic-normalised, octave-folded pitch histogram per 30 s clip, computed
from the pitch track of the clip.

Same pitch files, tonic files, reader and clip segmentation as the per-clip TDMS of the clip-leakage run
(experiments/clip-leakage-compmusic/results/code/s02_tdms_clips.py), with the reference TDMS module imported unchanged:
  pitch = T.read_pitch(<mbid>.pitchSilIntrpPP), tonic = float(np.loadtxt(<mbid>.tonicFine));
  clip c = frames with 30c <= t < 30(c+1); n_clips = floor((t_last + hop) / 30), asserted equal to the clip table.
Histogram of a clip: frames with f0 >= T.MIN_PITCH_HZ (60 Hz, the TDMS voicing cut), cents
  trunc(1200 log2(f0 / tonic)) mod 1200 -> 10-cent bins with T.get_cent_bin_mapp((0, 1200), 10, oct_fold=1)
  (the TDMS binning, bins 0..120), bin 120 added to bin 0 (the torus folding of the network input) -> 120 bins,
  divided by the count (sum 1). No power compression and no smoothing.
Asserted per clip: the tonic equals tdms_clip_info.tonic_hz, the frame count equals tdms_clip_info.n_frames,
and the voiced-frame count equals tdms_clip_info.n_voiced_frames. Clips without a TDMS get an all-zero row and
are treated exactly as in the primary input (never trained on; no prediction at test), so both inputs use the
same clips.

Writes work/in1d_hist_<ds>.npy (N x 120 float64) and work/in1d_hist_info.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CL_RES, DATA_ROOT, DATASETS, WORK, clip_table, tdms_module

CHUNK_SEC = 30


def process(args):
    ds, mbid, pitch_path, tonic_path, n_expected = args
    T = tdms_module(ds)
    mapp, bins = T.get_cent_bin_mapp(T.RANGE_CENTS, T.RESOLUTION, T.OCT_FOLD)
    assert len(bins) == 121
    lut = np.array([mapp[r] for r in range(0, 1200)], dtype=np.int64)
    lut[lut == 120] = 0
    tp = T.read_pitch(pitch_path)
    tonic = float(np.loadtxt(T.long_path(tonic_path)))
    t, f0 = tp[:, 0], tp[:, 1]
    hop = t[1] - t[0]
    n_clips = int(float(t[-1] + hop) // CHUNK_SEC)
    assert n_clips == n_expected, (mbid, n_clips, n_expected)
    H, meta = np.zeros((n_clips, 120)), []
    for c in range(n_clips):
        idx = np.flatnonzero((t >= c * CHUNK_SEC) & (t < (c + 1) * CHUNK_SEC))
        f = f0[idx]
        f = f[f >= T.MIN_PITCH_HZ]
        if len(f):
            cents = np.trunc(1200 * np.log2(f / tonic)).astype(np.int64) % 1200
            h = np.bincount(lut[cents], minlength=120).astype(np.float64)
            H[c] = h / h.sum()
        meta.append((c, tonic, len(idx), len(f)))
    return mbid, H, meta


def main():
    info = {}
    cinfo = pd.read_csv(os.path.join(CL_RES, "tdms_clip_info.csv"), float_precision="round_trip")
    for ds in DATASETS:
        t0 = time.time()
        T = tdms_module(ds)
        ct, ok = clip_table(ds)
        counts = ct.groupby("mbid").size()
        mbids = sorted(counts.index)
        files = T.locate_feature_files(DATA_ROOT[ds], mbids, [T.PITCH_EXT, T.TONIC_EXT])
        tasks = [(ds, m, files[m][T.PITCH_EXT], files[m][T.TONIC_EXT], int(counts[m])) for m in mbids]
        res = {}
        with ProcessPoolExecutor(max_workers=4) as ex:
            for m, H, meta in ex.map(process, tasks, chunksize=2):
                res[m] = (H, meta)
        H = np.concatenate([res[m][0] for m in mbids])
        meta = pd.DataFrame([(m, *r) for m in mbids for r in res[m][1]],
                            columns=["mbid", "chunk_index", "tonic", "n_frames", "n_voiced"])
        assert list(zip(meta.mbid, meta.chunk_index)) == list(zip(ct.mbid, ct.chunk_index))
        ci = cinfo[cinfo.dataset == ds].reset_index(drop=True)
        assert list(zip(ci.mbid, ci.chunk_index)) == list(zip(ct.mbid, ct.chunk_index))
        assert np.array_equal(meta.tonic.values, ci.tonic_hz.values)
        assert np.array_equal(meta.n_frames.values, ci.n_frames.values)
        assert np.array_equal(meta.n_voiced.values, ci.n_voiced_frames.values)
        okm = ct.tdms_ok.values == 1
        assert np.allclose(H[okm].sum(1), 1.0)
        H[~okm] = 0.0
        np.save(os.path.join(WORK, f"in1d_hist_{ds}.npy"), H)
        info[ds] = {"n_clips": len(H), "n_ok": int(okm.sum()), "min_voiced_frames_ok": int(meta.n_voiced[okm].min()),
                    "median_voiced_frames_ok": float(meta.n_voiced[okm].median()),
                    "n_no_tdms_with_voiced_frames": int(((~okm) & (meta.n_voiced.values > 0)).sum()),
                    "mean_sqrt120h_ok": float(np.sqrt(120 * H[okm]).mean()), "seconds": round(time.time() - t0, 1)}
        print(ds, info[ds], flush=True)
    json.dump(info, open(os.path.join(WORK, "in1d_hist_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
