"""Recording-level comparison on the same folds (no training).

For every dataset x protocol (D, E, F) x seed (42, 142, 242):
  - TDMS-CNN, majority vote over the recording's test clips with a prediction (ties -> the tied raga with the
    highest mean probability over the voting clips; as the pilot's vote accuracy);
  - TDMS-CNN, mean of the clip softmax probabilities over the recording's clips with a TDMS, then argmax.
Seed-independent references:
  - TDMS 1-NN clip vote, MKL and MB (clip predictions from experiments/tdms-cnn-pilot/results/predictions_tdms.csv;
    ties -> the tied raga with the smallest mean nearest-neighbour distance, as in the pilot);
  - published whole-recording TDMS 1-NN, MKL and MB (experiments/tdms2016-reevaluation/results/predictions.csv for HMD,
    experiments/tdms2016-carnatic-reevaluation/results/predictions.csv for CMD), protocols D, E, F. The fold of every
    recording in those files is asserted equal to the fold used for the clips.
A recording with no clip prediction counts as incorrect.

Tests: exact two-sided binomial McNemar on all recordings matched on mbid, each TDMS-CNN aggregation against
each whole-recording TDMS variant, per seed. 95% bootstrap CI (percentile) over recordings for every
recording-level accuracy: 10,000 resamples of the recordings with replacement, numpy default_rng(0).

Writes to experiments/tdms-cnn-robustness/results/: recording_accuracy.csv, recording_mcnemar.csv,
recording_cnn_mean_sd.csv, predictions_recordings.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATASETS, OUT, PILOT_RES, PROTOCOL_COL, PROTOCOLS, SEEDS, SEL, TDMS_REC, clip_table, label_map,
                    mcnemar, run_dir)
from s02_clip_stats import load_probs, model_votes

N_BOOT = 10000


def boot_ci(correct):
    c = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(c), size=(N_BOOT, len(c)))
    acc = 100 * c[idx].mean(axis=1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def tdms_clip_vote(df):
    out = []
    for mbid, g in df.groupby("mbid", sort=True):
        true = g.true.iloc[0]
        gv = g[g.pred != "<none>"]
        if len(gv) == 0:
            out.append((mbid, true, "<none>", 0))
            continue
        cnt = gv.pred.value_counts()
        tied = cnt.index[cnt == cnt.max()].tolist()
        pred = gv[gv.pred.isin(tied)].groupby("pred")["nn_distance"].mean().idxmin() if len(tied) > 1 else tied[0]
        out.append((mbid, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["mbid", "true", "pred", "correct"])


def mean_prob(ct, prob, has, ragas):
    out = []
    for mbid, g in ct.groupby("mbid", sort=True):
        true = g.raga_id.iloc[0]
        ix = g.index.values[has[g.index.values]]
        if len(ix) == 0:
            out.append((mbid, true, "<none>", 0))
            continue
        pred = ragas[int(prob[ix].mean(axis=0).argmax())]
        out.append((mbid, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["mbid", "true", "pred", "correct"])


def main():
    tdms = pd.read_csv(os.path.join(PILOT_RES, "predictions_tdms.csv"), keep_default_na=False,
                       na_values={"nn_distance": [""]})
    acc_rows, mc_rows, pred_rows = [], [], []
    st = SEL["cnn"]
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        rec = ct.groupby("mbid", sort=True).first()
        rec_ids = list(rec.index)
        pub = pd.read_csv(TDMS_REC[ds])
        for p in PROTOCOLS:
            res = {}  # (method, seed) -> per-recording DataFrame sorted by mbid
            for v in ("MKL", "MB"):
                w = pub[(pub.protocol == p) & (pub.variant == v)].sort_values("mbid").reset_index(drop=True)
                assert list(w.mbid) == rec_ids, (ds, p, v)
                assert (w.true_raga.values == rec.raga_id.values).all()
                assert (w.fold.astype(int).values == rec[PROTOCOL_COL[p]].values).all(), (ds, p, v, "fold mismatch")
                assert (w.correct.values == (w.predicted_raga == w.true_raga).astype(int).values).all()
                res[(f"TDMS 1-NN whole recording, {v}", "")] = pd.DataFrame(
                    {"mbid": w.mbid, "true": w.true_raga, "pred": w.predicted_raga, "correct": w.correct})
                d = tdms[(tdms.dataset == ds) & (tdms.protocol == p) & (tdms.variant == v)].reset_index(drop=True)
                assert list(d.mbid) == list(ct.mbid) and list(d.chunk_index) == list(ct.chunk_index)
                res[(f"TDMS 1-NN clip vote, {v}", "")] = tdms_clip_vote(d)
            for seed in SEEDS:
                r = load_probs(ds, p, st, seed, ct, ragas, [])
                if r is None:
                    continue
                prob, has = r
                pred = np.where(has, np.array(ragas)[prob.argmax(1)], "<none>")
                df = pd.DataFrame({"mbid": ct.mbid, "true": ct.raga_id, "pred": pred})
                res[("TDMS-CNN, clip majority vote", seed)] = model_votes(df, prob, lab)
                res[("TDMS-CNN, mean clip probability", seed)] = mean_prob(ct, prob, has, ragas)
            for (meth, seed), d in res.items():
                assert list(d.mbid) == rec_ids
                lo, hi = boot_ci(d.correct.values)
                acc_rows.append({"dataset": ds, "protocol": p, "method": meth, "seed": seed,
                                 "n_recordings": len(d), "n_correct": int(d.correct.sum()),
                                 "accuracy": 100 * d.correct.mean(), "ci95_lo": lo, "ci95_hi": hi})
                pred_rows.append(d.assign(dataset=ds, protocol=p, method=meth, seed=seed,
                                          fold=rec[PROTOCOL_COL[p]].values))
            for (meth, seed), d in res.items():
                if not meth.startswith("TDMS-CNN"):
                    continue
                for v in ("MKL", "MB"):
                    ref = res[(f"TDMS 1-NN whole recording, {v}", "")]
                    b, c, pv = mcnemar(d.correct.values, ref.correct.values)
                    mc_rows.append({"dataset": ds, "protocol": p, "method": meth, "seed": seed,
                                    "vs": f"TDMS 1-NN whole recording, {v}", "n_recordings": len(d),
                                    "acc_method": 100 * d.correct.mean(), "acc_ref": 100 * ref.correct.mean(),
                                    "diff_points": 100 * (d.correct.mean() - ref.correct.mean()),
                                    "b_method_only": b, "c_ref_only": c, "p": pv})
    A = pd.DataFrame(acc_rows)
    A.to_csv(os.path.join(OUT, "recording_accuracy.csv"), index=False)
    pd.DataFrame(mc_rows).to_csv(os.path.join(OUT, "recording_mcnemar.csv"), index=False)
    cnn = A[A.method.str.startswith("TDMS-CNN")]
    ms = []
    for (ds, p, meth), g in cnn.groupby(["dataset", "protocol", "method"], sort=False):
        ms.append({"dataset": ds, "protocol": p, "method": meth, "n_seeds": len(g),
                   "accuracy_mean": g.accuracy.mean(), "accuracy_sd": g.accuracy.std(ddof=1) if len(g) > 1 else np.nan,
                   "accuracies": " ".join(f"{x:.2f}" for x in g.accuracy)})
    pd.DataFrame(ms).to_csv(os.path.join(OUT, "recording_cnn_mean_sd.csv"), index=False)
    cols = ["dataset", "protocol", "method", "seed", "fold", "mbid", "true", "pred", "correct"]
    pd.concat(pred_rows)[cols].to_csv(os.path.join(OUT, "predictions_recordings.csv"), index=False)
    print(A.to_string(index=False))
    print(pd.DataFrame(mc_rows).to_string(index=False))


if __name__ == "__main__":
    main()
