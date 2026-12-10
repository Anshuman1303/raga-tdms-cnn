"""Step 4: TDMS-CNN versus the nearest-neighbour baselines on the same test clips.

TDMS-CNN: experiments/tdms-cnn-robustness/results/predictions_clips.csv.gz, method 'TDMS-CNN', variant 'full', setting
'cnn_wd1e-4_do0.3', seeds 42, 142, 242. Per clip, correctness is averaged over the three seeds (clips without a
TDMS count as incorrect, as in that run). Checked: the pooled clip accuracy of the seed-averaged correctness
equals clip_acc_mean in experiments/tdms-cnn-robustness/results/seeds_mean_sd.csv.

Difference = CNN minus baseline pooled clip accuracy over the test clips of all five folds. 95% interval from a
recording-clustered bootstrap: per draw, for every raga (sorted by raga id) the raga's recordings are resampled
with replacement (as many as it has), and the statistic is recomputed on all clips of the drawn recordings;
10,000 draws, one numpy.random.default_rng(0) per comparison (so every comparison within a dataset x protocol
uses the same resampled recordings); percentile interval (2.5, 97.5);
two-sided p = min(1, 2 * min(share of draws <= 0, share >= 0)).
Compared: every baseline variant and distance in work/variants_summary.csv (the selected k and setting).

Writes work/bootstrap_cnn_minus_baseline.csv, work/cnn_reference.csv, work/s04_timing.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, N_BOOT, PROTOCOLS, ROB_RES, WORK, clip_table, setting_tag  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CNN = dict(method="TDMS-CNN", variant="full", setting="cnn_wd1e-4_do0.3")
SEEDS = (42, 142, 242)


def cnn_correct():
    p = pd.read_csv(os.path.join(ROB_RES, "predictions_clips.csv.gz"))
    p = p[(p.method == CNN["method"]) & (p.variant == CNN["variant"]) & (p.setting == CNN["setting"])]
    assert sorted(p.seed.unique()) == list(SEEDS)
    g = p.groupby(["dataset", "protocol", "mbid", "chunk_index"])
    c = g.correct.agg(["mean", "size"]).reset_index()
    assert (c["size"] == 3).all()
    return c.rename(columns={"mean": "cnn_correct"}).drop(columns="size")


def boot(rec_raga, n, a, b, seed=0):
    """rec arrays: raga, clip count, CNN correct sum, baseline correct sum."""
    rng = np.random.default_rng(seed)
    tot_n = np.zeros(N_BOOT)
    tot_d = np.zeros(N_BOOT)
    for r in np.unique(rec_raga):  # rec_raga: raga ids (strings), np.unique sorts them
        idx = np.flatnonzero(rec_raga == r)
        draw = idx[rng.integers(0, len(idx), size=(N_BOOT, len(idx)))]
        tot_n += n[draw].sum(axis=1)
        tot_d += (a - b)[draw].sum(axis=1)
    d = 100 * tot_d / tot_n
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return lo, hi, p


def main():
    t0 = time.time()
    cc = cnn_correct()
    ref = pd.read_csv(os.path.join(ROB_RES, "seeds_mean_sd.csv"))
    ref = ref[(ref.method == CNN["method"]) & (ref.variant == CNN["variant"]) & (ref.setting == CNN["setting"])]
    S = pd.read_csv(os.path.join(WORK, "variants_summary.csv"))
    rows, crow = [], []
    need = {}
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        for p in PROTOCOLS:
            c = cc[(cc.dataset == ds) & (cc.protocol == p)]
            m = ct[["mbid", "chunk_index", "raga_id"]].merge(c, on=["mbid", "chunk_index"], how="left",
                                                             validate="one_to_one")
            assert m.cnn_correct.notna().all() and len(m) == len(ct)
            r = ref[(ref.dataset == ds) & (ref.protocol == p)].iloc[0]
            acc = 100 * m.cnn_correct.mean()
            assert abs(acc - r.clip_acc_mean) < 1e-9, (ds, p, acc, r.clip_acc_mean)
            crow.append(dict(dataset=ds, protocol=p, clip_acc=acc, clip_acc_sd_seeds=r.clip_acc_sd,
                             vote_acc_mean=r.vote_acc_mean, vote_acc_sd_seeds=r.vote_acc_sd,
                             macro_f1_mean=r.macro_f1_mean))
            need[(ds, p)] = m
    pd.DataFrame(crow).to_csv(os.path.join(WORK, "cnn_reference.csv"), index=False)

    # baseline per-clip correctness of every variant row (written by s03: eval_correct_<ds>.npz)
    for ds in DATASETS:
        Zc = np.load(os.path.join(WORK, f"eval_correct_{ds}.npz"))
        for p in PROTOCOLS:
            m = need[(ds, p)]
            mb = m.mbid.values
            umb, inv = np.unique(mb, return_inverse=True)
            n = np.bincount(inv).astype(float)
            raga = m.groupby("mbid", sort=True).raga_id.first().reindex(umb).values
            a = np.bincount(inv, weights=m.cnn_correct.values)
            for _, s in S[(S.dataset == ds) & (S.protocol == p)].iterrows():
                key = f"{setting_tag(s.alpha, s.sigma)}|{s.distance}|{p}|{s.family}|{int(s.k)}"
                corr = Zc[key]
                assert abs(100 * corr.mean() - s.clip_acc) < 1e-9
                b = np.bincount(inv, weights=corr.astype(float))
                diff = 100 * (a.sum() - b.sum()) / n.sum()
                lo, hi, pv = boot(raga, n, a, b)
                rows.append(dict(dataset=ds, protocol=p, variant=s.variant, distance=s.distance, alpha=s.alpha,
                                 sigma=s.sigma, k=s.k, baseline_clip_acc=s.clip_acc, cnn_clip_acc=100 * a.sum() / n.sum(),
                                 diff=diff, ci95_lo=lo, ci95_hi=hi, p_boot=pv, n_recordings=len(umb),
                                 n_clips=int(n.sum())))
            print(ds, p, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(WORK, "bootstrap_cnn_minus_baseline.csv"), index=False)
    json.dump({"s04_runtime_s": round(time.time() - t0, 1)}, open(os.path.join(WORK, "s04_timing.json"), "w"))


if __name__ == "__main__":
    main()
