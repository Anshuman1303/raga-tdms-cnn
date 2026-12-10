"""Step 2: one TDMS per 30 s clip with tdms_common.py (unchanged).

Per recording: pitch read with T.read_pitch (bit-identical to np.loadtxt; also spot-checked equal to
the mirdata load_pitch times/frequencies that 01_extract_features.py uses), tonic as in the reference
02 (float(np.loadtxt(.tonicFine))).
  duration = last pitch timestamp + one hop (t[1] - t[0]); n_clips = floor(duration / 30)  [01's rule]
  clip c = frames with 30c <= t < 30(c+1)                                              [01's mask]
Each clip is passed to T.phase_space_emb_pitch_signal with a clip-local time column k * hop
(hop = the recording's t[1] - t[0], i.e. the hop the recording-level reference run used), pitch
values unchanged. The time column is used only to derive hop -> tau, so the surface is bit-identical
to passing absolute timestamps whenever those also give tau = 68; tau_frames_abs records what
absolute timestamps would have given.
A clip with no frame pair left after the 60 Hz cut has no TDMS (tdms_ok = 0).

Writes results/tdms_clip_info.csv, work/tdms_<ds>.npy (N x 121 x 121 float64, NaN for no-TDMS clips,
rows in clip_folds_<ds>.csv order), results/tdms_params.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CHUNK_SEC, DATA_HOME, DATA_ROOT, DATASETS, RES, WORK, tdms_module


def process(args):
    ds, mbid, pitch_path, tonic_path, n_expected = args
    T = tdms_module(ds)
    tp = T.read_pitch(pitch_path)
    tonic = float(np.loadtxt(T.long_path(tonic_path)))
    t, f0 = tp[:, 0], tp[:, 1]
    hop = t[1] - t[0]
    duration = float(t[-1] + hop)
    n_clips = int(duration // CHUNK_SEC)
    assert n_clips == n_expected, (mbid, n_clips, n_expected)
    out, rows = [], []
    for c in range(n_clips):
        m = (t >= c * CHUNK_SEC) & (t < (c + 1) * CHUNK_SEC)
        idx = np.flatnonzero(m)
        assert len(idx) and np.all(np.diff(idx) == 1)
        seg_abs = tp[idx]
        tau_abs = int(np.round(T.DELAY_TAP_S / (seg_abs[1, 0] - seg_abs[0, 0])))
        tp_local = np.column_stack([np.arange(len(idx), dtype=np.float64) * hop, seg_abs[:, 1]])
        mtx, info = T.phase_space_emb_pitch_signal(tp_local, tonic)
        ok = info["n_pairs_kept"] > 0
        s = np.full((121, 121), np.nan)
        if ok:
            s = T.post_process(mtx)
            ok = bool(np.all(np.isfinite(s)))
        out.append(s)
        rows.append({"dataset": ds, "mbid": mbid, "chunk_index": c,
                     "n_voiced_frames": int((seg_abs[:, 1] >= T.MIN_PITCH_HZ).sum()),
                     "tau_frames": info["tau_frames"], "tdms_ok": int(ok),
                     "tau_frames_abs": tau_abs, "n_frames": info["n_frames"],
                     "first_frame": int(idx[0]), "hop_s": info["hop_s"], "tonic_hz": tonic,
                     "n_pairs_total": info["n_pairs_total"], "n_pairs_kept": info["n_pairs_kept"]})
    return mbid, np.stack(out), rows


def main():
    import scipy
    t_start = time.time()
    all_rows, params = [], {}
    for ds in DATASETS:
        t0 = time.time()
        T = tdms_module(ds)
        cf = pd.read_csv(os.path.join(RES, f"clip_folds_{ds}.csv"))
        counts = cf.groupby("mbid").size()
        mbids = sorted(counts.index)
        files = T.locate_feature_files(DATA_ROOT[ds], mbids, [T.PITCH_EXT, T.TONIC_EXT])

        # spot check: reader equals np.loadtxt and mirdata load_pitch (01's reader) on 3 files
        import mirdata.datasets.compmusic_raga as cr
        for m in mbids[:3]:
            a = T.read_pitch(files[m][T.PITCH_EXT])
            b = np.loadtxt(T.long_path(files[m][T.PITCH_EXT]))
            f0 = cr.load_pitch(T.long_path(files[m][T.PITCH_EXT]))
            assert np.array_equal(a, b) and np.array_equal(a[:, 0], f0.times) and np.array_equal(a[:, 1], f0.frequencies), m
        print(f"{ds}: read_pitch == np.loadtxt == mirdata load_pitch on 3 files: OK", flush=True)

        tasks = [(ds, m, files[m][T.PITCH_EXT], files[m][T.TONIC_EXT], int(counts[m])) for m in mbids]
        res = {}
        with ProcessPoolExecutor(max_workers=16) as ex:
            for i, (m, S, rows) in enumerate(ex.map(process, tasks, chunksize=2)):
                res[m] = (S, rows)
                if (i + 1) % 50 == 0:
                    print(f"  {ds} {i + 1}/{len(mbids)} {time.time() - t0:.0f}s", flush=True)
        # assemble in clip_folds order (sorted by mbid, chunk_index)
        S_all = np.concatenate([res[m][0] for m in mbids])
        rows = [r for m in mbids for r in res[m][1]]
        key = list(zip(cf.mbid, cf.chunk_index))
        assert key == [(r["mbid"], r["chunk_index"]) for r in rows]
        np.save(os.path.join(WORK, f"tdms_{ds}.npy"), S_all)
        all_rows += rows
        df = pd.DataFrame(rows)
        params[ds] = {"n_clips": len(df), "n_tdms_ok": int(df.tdms_ok.sum()), "n_no_tdms": int((df.tdms_ok == 0).sum()),
                      "tau_frames_values": sorted(df.tau_frames.unique().tolist()),
                      "tau_frames_abs_values": sorted(df.tau_frames_abs.unique().tolist()),
                      "n_clips_tau_abs_not_68": int((df.tau_frames_abs != 68).sum()),
                      "hop_s_values": sorted({round(float(x), 12) for x in df.hop_s}),
                      "n_frames_min": int(df.n_frames.min()), "n_frames_max": int(df.n_frames.max()),
                      "runtime_s": round(time.time() - t0, 1)}
        print(ds, json.dumps(params[ds]), flush=True)
    info = pd.DataFrame(all_rows)
    info.to_csv(os.path.join(RES, "tdms_clip_info.csv"), index=False)
    T = tdms_module("hmd")
    params["settings"] = {"pitch_ext": T.PITCH_EXT, "tonic_ext": T.TONIC_EXT, "delay_tap_s": T.DELAY_TAP_S,
                          "min_pitch_hz": T.MIN_PITCH_HZ, "resolution_cents": T.RESOLUTION,
                          "range_cents": T.RANGE_CENTS, "oct_fold": T.OCT_FOLD, "compression_alpha": T.COMPRESSION,
                          "gaussian_sigma_bins": T.SMOOTH_SIGMA, "normalize": "L1", "kld_eps": T.EPS,
                          "time_column": "clip-local k*hop, hop = recording t[1]-t[0]",
                          "data_home": DATA_HOME, "numpy": np.__version__, "scipy": scipy.__version__,
                          "total_runtime_s": round(time.time() - t_start, 1)}
    json.dump(params, open(os.path.join(RES, "tdms_params.json"), "w"), indent=2)
    assert all(params[ds]["tau_frames_values"] == [68] for ds in DATASETS), "tau != 68"


if __name__ == "__main__":
    main()
