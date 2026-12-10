"""Step 2: one TDMS per clip with reference_code/tdms/tdms_common.py (unchanged).

Clip c of a song = pitch frames i with c*30 <= i*196/44100 < (c+1)*30, i.e. i in [6750c, 6750(c+1)),
computed in integers. Each clip is passed with a clip-local time column (i - 6750c)*196/44100, so the
hop that phase_space_emb_pitch_signal() derives from rows 0 and 1 is the same for every clip and
tau = round(0.3/hop) = 68 (with absolute times, float error gives 67 for clips 1-4; DEVIATIONS.md).
Writes results/clips_index.csv, results/tdms_clips.npz, results/tdms_clip_info.csv, results/params.json.
"""
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy

from common import CACHE, CFG, PITCH_DIR, RES, read_song_list
import tdms_common as T   # reference_code/tdms (on sys.path via common)

SR, HOP, CLIP_S = CFG["sr"], CFG["hop_size"], CFG["clip_seconds"]
assert (CLIP_S * SR) % HOP == 0
FPC = CLIP_S * SR // HOP   # frames per clip = 6750


def key(song_id, clip_id):
    return f"{song_id}__clip{clip_id}"


def main():
    t0 = time.time()
    rows = read_song_list()
    clips_audio = list(csv.DictReader(open(os.path.join(CACHE, "clips_audio.csv"))))
    have = {(c["song_id"], int(c["clip_id"])) for c in clips_audio}
    tonic = {r["song_id"]: float(r["tonic_hz"]) for r in csv.DictReader(open(os.path.join(RES, "tonics.csv")))}

    idx_rows, info_rows, feats = [], [], {}
    for r in rows:
        tp_full = np.load(os.path.join(PITCH_DIR, f"{r['song_id']}.npy"))
        for c in range(r["n_clips"]):
            assert (r["song_id"], c) in have, (r["song_id"], c)
            seg = tp_full[c * FPC:(c + 1) * FPC]
            assert len(seg) == FPC, (r["song_id"], c, len(seg))
            f0 = seg[:, 1]
            tp = np.column_stack([np.arange(FPC, dtype=np.float64) * HOP / SR, f0])
            mtx, info = T.phase_space_emb_pitch_signal(tp, tonic[r["song_id"]])
            assert info["tau_frames"] == 68, info
            n_voiced = int((f0 >= T.MIN_PITCH_HZ).sum())
            ok = info["n_pairs_kept"] > 0
            if ok:
                s = T.post_process(mtx)
                ok = bool(np.all(np.isfinite(s)))
                if ok:
                    feats[key(r["song_id"], c)] = s
            idx_rows.append({"song_id": r["song_id"], "clip_id": c, "thaat": r["thaat"], "raga": r["raga"],
                             "song_index": r["song_index"], "n_voiced_frames": n_voiced, "tdms_ok": int(ok)})
            info_rows.append({"song_id": r["song_id"], "clip_id": c, "tonic_hz": tonic[r["song_id"]],
                              "first_frame": c * FPC, "n_frames": info["n_frames"], "hop_s": info["hop_s"],
                              "tau_frames": info["tau_frames"], "n_voiced_frames": n_voiced,
                              "n_pairs_total": info["n_pairs_total"], "n_pairs_kept": info["n_pairs_kept"],
                              "tdms_ok": int(ok)})
    assert len(idx_rows) == 1488, len(idx_rows)

    with open(os.path.join(RES, "clips_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(idx_rows[0]))
        w.writeheader()
        w.writerows(idx_rows)
    with open(os.path.join(RES, "tdms_clip_info.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(info_rows[0]))
        w.writeheader()
        w.writerows(info_rows)
    np.savez_compressed(os.path.join(RES, "tdms_clips.npz"), **feats)
    shapes = sorted({"x".join(map(str, v.shape)) for v in feats.values()})
    params = {"frames_per_clip": FPC, "hop_s": HOP / SR, "delay_tap_s": T.DELAY_TAP_S,
              "tau_frames_values": sorted({x["tau_frames"] for x in info_rows}),
              "min_pitch_hz": T.MIN_PITCH_HZ, "resolution_cents": T.RESOLUTION, "range_cents": T.RANGE_CENTS,
              "oct_fold": T.OCT_FOLD, "surface_shapes": shapes, "compression_alpha": T.COMPRESSION,
              "gaussian_sigma_bins": T.SMOOTH_SIGMA, "normalize": "L1 (divide by sum)", "kld_eps": T.EPS,
              "seed": T.SEED, "n_clips": len(idx_rows), "n_tdms_ok": len(feats),
              "n_no_tdms": len(idx_rows) - len(feats),
              "numpy_version": np.__version__, "scipy_version": scipy.__version__,
              "runtime_s": round(time.time() - t0, 1)}
    json.dump(params, open(os.path.join(RES, "params.json"), "w"), indent=2)
    print(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
