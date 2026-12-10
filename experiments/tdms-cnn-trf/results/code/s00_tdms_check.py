"""Step 0: reproduce the TRF pitch-control TDMS 1-NN predictions under S (S4 song folds) from the stored
distance matrices, and check the stored per-clip surfaces against the matrices.

Rule (copied from the TRF pitch control s03_evaluate.run): for each task (thaat; raga:<thaat> = test clips
compared only with reference clips of their own thaat) and variant (MKL, MB), one
np.random.default_rng(42) per run; test clips in clips_index order; reference = clips of the task pool with
a TDMS whose song_index differs from the test clip's; nearest = minimum distance, ties broken by
rng.choice over the tied reference clips. Clips without a TDMS: pred NA, incorrect.

Asserted equal to experiments/trf-pitch-control/results/predictions_clips.csv (protocol S) for every clip: pred,
nearest-neighbour song and clip, correct. Surfaces: the reference distance functions on the stored
surfaces must reproduce the stored matrices for 3000 random pairs per variant (rel. tol 1e-9).
Writes work/tdms_check.txt.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NA, TRF_CACHE, TRF_RES, WORK, clip_index, tdms_module

VARIANTS = ("MKL", "MB")


def tasks(idx):
    n = len(idx)
    out = [("thaat", np.ones(n, bool), idx.thaat.values)]
    for th in sorted(idx.thaat.unique()):
        out.append((f"raga:{th}", (idx.thaat == th).values, idx.raga.values))
    return out


def run_s(idx, task, pool, labels, D):
    rng = np.random.default_rng(42)
    si = idx.song_index.values
    OK = idx.tdms_ok.values.astype(bool)
    rows = []
    for i in np.flatnonzero(pool):
        base = dict(fold=int(si[i]), task=task, song_id=idx.song_id[i], clip_id=int(idx.clip_id[i]),
                    true=labels[i])
        if not OK[i]:
            rows.append({**base, "pred": NA, "nn_song_id": "", "nn_clip_id": "", "correct": 0})
            continue
        ref_idx = np.flatnonzero(pool & (si != si[i]) & OK)
        d = D[i, ref_idx]
        best = d.min()
        assert np.isfinite(best)
        cands = ref_idx[d == best]
        j = int(cands[0]) if len(cands) == 1 else int(rng.choice(cands))
        rows.append({**base, "pred": labels[j], "nn_song_id": idx.song_id[j], "nn_clip_id": str(int(idx.clip_id[j])),
                     "correct": int(labels[j] == labels[i])})
    return rows


def main():
    idx = clip_index()
    lines = []
    ref = pd.read_csv(os.path.join(TRF_RES, "predictions_clips.csv"), dtype=str, keep_default_na=False)
    ref = ref[ref.protocol == "S"]
    T = tdms_module()
    z = np.load(os.path.join(TRF_RES, "tdms_clips.npz"))
    OK = idx.tdms_ok.values.astype(bool)
    assert set(z.keys()) == set(idx.key[OK]), "npz keys differ from the clips with a TDMS"
    rng = np.random.default_rng(0)
    for v in VARIANTS:
        D = np.load(os.path.join(TRF_CACHE, f"dist_{v}.npy"))
        assert D.shape == (len(idx), len(idx))
        # surfaces vs matrix
        okr = np.flatnonzero(OK)
        worst = 0.0
        for _ in range(3000):
            i, j = rng.choice(okr, 2, replace=False)
            d = T.DISTANCES[v](z[idx.key[i]], z[idx.key[j]])
            if np.isinf(D[i, j]) or np.isinf(d):
                assert np.isinf(D[i, j]) and np.isinf(d)
                continue
            worst = max(worst, abs(d - D[i, j]) / max(abs(D[i, j]), 1e-300))
        assert worst < 1e-9, (v, worst)
        lines.append(f"{v}: stored surfaces reproduce 3000 random matrix entries, max rel. diff {worst:.2e}")
        # predictions
        mine = pd.DataFrame([r for task, pool, lab in tasks(idx) for r in run_s(idx, task, pool, lab, D)])
        r = ref[ref.variant == v].copy()
        r["fold"] = r.fold.astype(int)
        r["clip_id"] = r.clip_id.astype(int)
        r["correct"] = r.correct.astype(int)
        m = mine.merge(r, on=["task", "song_id", "clip_id"], how="outer", suffixes=("", "_ref"), indicator=True)
        assert (m._merge == "both").all(), (v, m._merge.value_counts())
        assert len(m) == len(mine) == len(r) == 2 * len(idx)
        for c in ("fold", "true", "pred", "nn_song_id", "nn_clip_id", "correct"):
            bad = (m[c].astype(str) != m[c + "_ref"].astype(str)).sum()
            assert bad == 0, (v, c, bad)
        th = mine[mine.task == "thaat"]
        rg = mine[mine.task != "thaat"]
        lines.append(f"{v}: S predictions identical to predictions_clips.csv for all {len(m)} rows "
                     f"(thaat {len(th)}, raga-within-thaat {len(rg)}); fold, pred, nn song, nn clip, correct. "
                     f"Thaat clip acc. {100 * th.correct.mean():.6f}, raga pooled {100 * rg.correct.mean():.6f}")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(WORK, exist_ok=True)
    open(os.path.join(WORK, "tdms_check.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
