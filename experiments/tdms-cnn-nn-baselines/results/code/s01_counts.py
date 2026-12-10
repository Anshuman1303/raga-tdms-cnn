"""Step 1: raw pitch-pair counts (before compression, smoothing and normalisation) for every 30 s clip
and every whole recording, with the ported TDMS functions and the clip rule of the clip-leakage run
(experiments/clip-leakage-compmusic/results/code/s02_tdms_clips.py):
  duration = last pitch timestamp + one hop; n_clips = floor(duration / 30);
  clip c = frames with 30c <= t < 30(c+1), clip-local time column k * hop, pitch unchanged.
Whole recording: the full pitch track with its own time column (as experiments/tdms2016-*/results/code/02_compute_tdms.py).

Checks (the script stops if any fails):
  - post_process(counts, alpha 0.75, sigma 2) equals the stored clip surfaces work/tdms_<ds>.npy bit for bit,
    and the clips with no frame pair left are exactly the stored tdms_ok = 0 clips;
  - post_process(recording counts) equals the stored whole-recording surfaces tdms_features.npz bit for bit.

Writes work/counts_clip_<ds>.npy (N x 121 x 121 uint16, rows in clip table order),
work/counts_rec_<ds>.npy (R x 121 x 121 float64, recordings sorted by mbid), work/s01_check_<ds>.json.
Resumable: a dataset whose three files exist is skipped.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CHUNK_SEC, CL_WORK, DATA_ROOT, DATASETS, N_WORKERS, REC_RES, WORK, clip_table,  # noqa: E402
                    rec_table, tdms_module)

import numpy as np  # noqa: E402


def process(args):
    ds, mbid, pitch_path, tonic_path, n_expected = args
    T = tdms_module(ds)
    tp = T.read_pitch(pitch_path)
    tonic = float(np.loadtxt(T.long_path(tonic_path)))
    t = tp[:, 0]
    hop = t[1] - t[0]
    duration = float(t[-1] + hop)
    n_clips = int(duration // CHUNK_SEC)
    assert n_clips == n_expected, (mbid, n_clips, n_expected)
    clips, kept = [], []
    for c in range(n_clips):
        idx = np.flatnonzero((t >= c * CHUNK_SEC) & (t < (c + 1) * CHUNK_SEC))
        assert len(idx) and np.all(np.diff(idx) == 1)
        tp_local = np.column_stack([np.arange(len(idx), dtype=np.float64) * hop, tp[idx, 1]])
        mtx, info = T.phase_space_emb_pitch_signal(tp_local, tonic)
        assert info["tau_frames"] == 68
        assert mtx.max() < 65535 and np.array_equal(mtx, np.round(mtx))
        clips.append(mtx.astype(np.uint16))
        kept.append(info["n_pairs_kept"])
    rec, rinfo = T.phase_space_emb_pitch_signal(tp, tonic)
    return mbid, np.stack(clips), np.array(kept), rec, rinfo


def main():
    os.makedirs(WORK, exist_ok=True)
    for ds in DATASETS:
        f_clip = os.path.join(WORK, f"counts_clip_{ds}.npy")
        f_rec = os.path.join(WORK, f"counts_rec_{ds}.npy")
        f_chk = os.path.join(WORK, f"s01_check_{ds}.json")
        if all(os.path.exists(f) for f in (f_clip, f_rec, f_chk)):
            print(f"{ds}: counts exist, skipped", flush=True)
            continue
        t0 = time.time()
        T = tdms_module(ds)
        ct, ok = clip_table(ds)
        rt = rec_table(ds)
        counts = ct.groupby("mbid").size()
        mbids = sorted(counts.index)
        assert mbids == rt.mbid.tolist()
        files = T.locate_feature_files(DATA_ROOT[ds], mbids, [T.PITCH_EXT, T.TONIC_EXT])
        tasks = [(ds, m, files[m][T.PITCH_EXT], files[m][T.TONIC_EXT], int(counts[m])) for m in mbids]
        res = {}
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for i, (m, C, kept, rec, rinfo) in enumerate(ex.map(process, tasks, chunksize=2)):
                res[m] = (C, kept, rec, rinfo)
                if (i + 1) % 100 == 0:
                    print(f"  {ds} {i + 1}/{len(mbids)} {time.time() - t0:.0f}s", flush=True)
        Cc = np.concatenate([res[m][0] for m in mbids])
        kept = np.concatenate([res[m][1] for m in mbids])
        R = np.stack([res[m][2] for m in mbids])
        assert len(Cc) == len(ct)
        # check 1: clips without a pair are exactly the stored no-TDMS clips
        assert np.array_equal(np.flatnonzero(kept > 0), ok), f"{ds}: tdms_ok mismatch"
        # check 2: stored clip surfaces reproduced bit for bit
        S = np.load(os.path.join(CL_WORK, f"tdms_{ds}.npy"), mmap_mode="r")
        n_diff = 0
        for i in ok:
            s = T.post_process(Cc[i].astype(np.float64), 0.75, 2, 2)
            n_diff += int(not np.array_equal(s, S[i]))
        assert n_diff == 0, f"{ds}: {n_diff} clip surfaces differ from the stored ones"
        # check 3: stored whole-recording surfaces reproduced bit for bit
        Z = np.load(os.path.join(REC_RES[ds], "tdms_features.npz"))
        n_rdiff = sum(int(not np.array_equal(T.post_process(R[j], 0.75, 2, 2), Z[m])) for j, m in enumerate(mbids))
        assert n_rdiff == 0, f"{ds}: {n_rdiff} recording surfaces differ from the stored ones"
        np.save(f_clip, Cc)
        np.save(f_rec, R)
        chk = {"dataset": ds, "n_clips": len(ct), "n_clips_with_pairs": int((kept > 0).sum()),
               "n_recordings": len(mbids), "clip_surfaces_equal_stored": True, "n_clip_surfaces_compared": len(ok),
               "recording_surfaces_equal_stored": True, "n_recording_surfaces_compared": len(mbids),
               "recording_tau_frames": sorted({int(res[m][3]["tau_frames"]) for m in mbids}),
               "runtime_s": round(time.time() - t0, 1)}
        json.dump(chk, open(f_chk, "w"), indent=2)
        print(json.dumps(chk), flush=True)


if __name__ == "__main__":
    main()
