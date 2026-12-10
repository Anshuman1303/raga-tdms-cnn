"""Clip-level metrics over seeds and ablations.

Definitions (as in the pilot, experiments/tdms-cnn-pilot/results/RESULTS.md)
- clip_acc: % of all test clips correct; clips without a TDMS have no prediction and count as incorrect.
- macro_f1: sklearn macro-F1 over the ragas present in the test clips ('<none>' for clips without a TDMS).
- vote_acc: majority vote over each recording's test clips with a prediction; ties -> the tied raga with the
  highest mean probability over the recording's voting clips.
- fold mean and sample sd of clip_acc over the five test folds.
- McNemar: exact binomial, two-sided, on all clips matched on (mbid, chunk_index).
- Over seeds: mean and sample sd (ddof 1) over seeds 42, 142, 242.

Seed 42 of the selected settings is the pilot's run; its pooled metrics are asserted equal to the pilot's
summary.csv.

Writes to experiments/tdms-cnn-robustness/results/: summary_per_seed.csv (pooled and per fold), seeds_mean_sd.csv,
mcnemar_vs_tdms_per_seed.csv, drops_per_seed.csv, drops_mean_sd.csv, ablation_per_seed.csv,
ablation_mean_sd.csv, gain_vs_tdms_mean_sd.csv, predictions_clips.csv.gz, run_info.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DATASETS, OUT, PILOT_RES, PROTOCOL_COL, PROTOCOLS, SEEDS, SEL, WORK, clip_table, label_map,
                    macro_f1, mcnemar, run_dir)
from train_fold import SETTINGS, VARIANTS

VARIANT_LABEL = {"full": "Full TDMS-CNN", "zeropad": "(a) zero padding", "nocoord": "(b) no coordinate channels",
                 "gap": "(c) global-average-pooling head", "plain": "(d) plain CNN: (b) + (c)",
                 "nosqrt": "(e) no square-root input",
                 "zpnc": "(f) zero-padded CNN with flattened head, no coordinate channels: (a) + (b)",
                 "zpnc48": "(f48) as (f) on a 48 x 48 grid"}


def model_votes(df, scores, lab):
    out = []
    for mbid, g in df.groupby("mbid", sort=True):
        true = g.true.iloc[0]
        gv = g[g.pred != "<none>"]
        if len(gv) == 0:
            out.append((mbid, true, "<none>", 0))
            continue
        cnt = gv.pred.value_counts()
        tied = cnt.index[cnt == cnt.max()].tolist()
        if len(tied) > 1:
            sc = scores[gv.index.values].mean(axis=0)
            pred = max(tied, key=lambda r: sc[lab[r]])
        else:
            pred = tied[0]
        out.append((mbid, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["mbid", "true", "pred", "correct"])


def metrics(df, votes):
    okd = df[df.tdms_ok == 1]
    return {"clip_acc": 100 * df.correct.mean(), "clip_acc_with_tdms": 100 * okd.correct.mean(),
            "macro_f1": macro_f1(df.true, df.pred), "vote_acc": 100 * votes.correct.mean(),
            "n_test": len(df), "n_no_tdms": int((df.tdms_ok == 0).sum()), "n_recordings": len(votes)}


def load_probs(ds, p, st, seed, ct, ragas, runinfo):
    run = run_dir(ds, p, st, seed)
    if not all(os.path.exists(os.path.join(run, f"fold{k}_metrics.json")) for k in range(5)):
        return None
    N, C = len(ct), len(ragas)
    fold = ct[PROTOCOL_COL[p]].values
    prob = np.zeros((N, C), dtype=np.float32)
    has = np.zeros(N, dtype=bool)
    for k in range(5):
        z = np.load(os.path.join(run, f"fold{k}.npz"))
        ti = z["test_idx"]
        assert np.all(fold[ti] == k) and not has[ti].any()
        prob[ti] = z["test_prob"]
        has[ti] = True
        m = json.load(open(os.path.join(run, f"fold{k}_metrics.json")))
        assert m["labels"] == ragas and m["seed"] == seed and m["setting"] == st
        runinfo.append({"variant": SETTINGS[st][4], **{k2: m[k2] for k2 in (
            "dataset", "protocol", "setting", "model", "lr", "weight_decay", "dropout", "seed", "fold", "val_fold",
            "n_train", "n_val", "n_test_with_tdms", "n_params", "best_epoch", "epochs_run", "val_f1_restored",
            "test_acc_with_tdms", "train_seconds", "paused_seconds")}})
    assert np.array_equal(has, ct.tdms_ok.values == 1)
    return prob, has


def msd(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else float("nan"))


def main():
    os.makedirs(OUT, exist_ok=True)
    tdms = pd.read_csv(os.path.join(PILOT_RES, "predictions_tdms.csv"), keep_default_na=False,
                       na_values={"nn_distance": [""]})
    pilot = pd.read_csv(os.path.join(PILOT_RES, "summary.csv"))
    summ, mc, drops, abl, runinfo, preds = [], [], [], [], [], []
    store = {}
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        correct = {}  # (method, setting, protocol, seed) -> per-clip correctness
        for (p, v), df in tdms[tdms.dataset == ds].groupby(["protocol", "variant"]):
            df = df.reset_index(drop=True)
            assert list(df.mbid) == list(ct.mbid) and list(df.chunk_index) == list(ct.chunk_index)
            correct[(f"TDMS {v}", "", p, 0)] = df.correct.values
        for st, (kind, lr, wd, do, variant) in SETTINGS.items():
            method = {"linear": "Linear softmax"}.get(kind, "TDMS-CNN")
            for p in PROTOCOLS:
                for seed in SEEDS:
                    r = load_probs(ds, p, st, seed, ct, ragas, runinfo)
                    if r is None:
                        continue
                    prob, has = r
                    pred = np.where(has, np.array(ragas)[prob.argmax(1)], "<none>")
                    df = pd.DataFrame({"mbid": ct.mbid, "chunk_index": ct.chunk_index,
                                       "fold": ct[PROTOCOL_COL[p]].values, "true": ct.raga_id, "pred": pred,
                                       "tdms_ok": ct.tdms_ok})
                    df["correct"] = (df.pred == df.true).astype(int)
                    df["prob_pred"] = np.where(has, prob.max(1), np.nan)
                    fa = []
                    for fold in ["pooled"] + list(range(5)):
                        d = df if fold == "pooled" else df[df.fold == fold]
                        row = {"dataset": ds, "method": method, "variant": variant, "setting": st, "protocol": p,
                               "seed": seed, "fold": fold, **metrics(d, model_votes(d, prob, lab))}
                        if fold != "pooled":
                            fa.append(row["clip_acc"])
                        summ.append(row)
                    summ[-6]["fold_mean"], summ[-6]["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
                    correct[(method, variant, p, seed)] = df.correct.values
                    preds.append(df.assign(dataset=ds, protocol=p, method=method, variant=variant, setting=st,
                                           seed=seed))
                    if seed == 42 and variant == "full":  # must equal the pilot's pooled values
                        q = pilot[(pilot.dataset == ds) & (pilot.variant_or_setting == st) & (pilot.protocol == p)
                                  & (pilot.fold == "pooled")]
                        assert len(q) == 1
                        for col in ("clip_acc", "macro_f1", "vote_acc", "fold_mean", "fold_sd"):
                            assert abs(q[col].iloc[0] - summ[-6][col]) < 1e-9, (ds, st, p, col)
        store[ds] = correct
        # ---- McNemar vs TDMS (same protocol), per seed
        for (meth, variant, p, seed), cv in correct.items():
            if meth.startswith("TDMS ") or variant != "full":
                continue
            for ref in ("TDMS MKL", "TDMS MB"):
                rv = correct[(ref, "", p, 0)]
                b, c, pv = mcnemar(cv, rv)
                mc.append({"dataset": ds, "protocol": p, "method": meth, "seed": seed, "vs": ref, "n_clips": len(cv),
                           "acc_method": 100 * cv.mean(), "acc_ref": 100 * rv.mean(),
                           "gain_points": 100 * (cv.mean() - rv.mean()), "b_method_only": b, "c_ref_only": c,
                           "p": pv})
        # ---- drops D - E, D - F, per seed (TDMS: seed 0 = deterministic)
        for (meth, variant, p, seed) in list(correct):
            if p != "D" or variant not in ("full", ""):
                continue
            for q in ("E", "F"):
                if (meth, variant, q, seed) not in correct:
                    continue
                a_, b_ = correct[(meth, variant, "D", seed)], correct[(meth, variant, q, seed)]
                b, c, pv = mcnemar(a_, b_)
                drops.append({"dataset": ds, "method": meth, "seed": seed if seed else "",
                              "comparison": f"D - {q}", "acc_D": 100 * a_.mean(), "acc_other": 100 * b_.mean(),
                              "drop_points": 100 * (a_.mean() - b_.mean()), "b_D_only": b, "c_other_only": c,
                              "mcnemar_p": pv})
        # ---- ablations (protocol D): paired difference to the full model of the same seed
        for v in VARIANTS:
            for seed in SEEDS:
                if (("TDMS-CNN", v, "D", seed) not in correct) or (("TDMS-CNN", "full", "D", seed) not in correct):
                    continue
                av, fv = correct[("TDMS-CNN", v, "D", seed)], correct[("TDMS-CNN", "full", "D", seed)]
                b, c, pv = mcnemar(av, fv)
                abl.append({"dataset": ds, "variant": v, "label": VARIANT_LABEL[v], "seed": seed,
                            "acc_variant": 100 * av.mean(), "acc_full": 100 * fv.mean(),
                            "diff_points": 100 * (av.mean() - fv.mean()), "b_variant_only": b, "c_full_only": c,
                            "mcnemar_p": pv})
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(OUT, "summary_per_seed.csv"), index=False)
    pooled = S[S.fold == "pooled"]
    # ---- mean +- sd over seeds (complete seed sets only)
    rows = []
    for (ds, meth, v, st, p), g in pooled.groupby(["dataset", "method", "variant", "setting", "protocol"], sort=False):
        r = {"dataset": ds, "method": meth, "variant": v, "setting": st, "protocol": p, "n_seeds": len(g),
             "seeds": " ".join(str(s) for s in g.seed)}
        for col in ("clip_acc", "macro_f1", "vote_acc", "clip_acc_with_tdms"):
            r[f"{col}_mean"], r[f"{col}_sd"] = msd(g[col])
            for s, val in zip(g.seed, g[col]):
                r[f"{col}_seed{s}"] = val
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "seeds_mean_sd.csv"), index=False)
    M = pd.DataFrame(mc)
    M.to_csv(os.path.join(OUT, "mcnemar_vs_tdms_per_seed.csv"), index=False)
    Dr = pd.DataFrame(drops)
    Dr.to_csv(os.path.join(OUT, "drops_per_seed.csv"), index=False)
    dm = []
    for (ds, meth, comp), g in Dr.groupby(["dataset", "method", "comparison"], sort=False):
        mu, sd = msd(g.drop_points)
        dm.append({"dataset": ds, "method": meth, "comparison": comp, "n_seeds": len(g), "drop_mean": mu,
                   "drop_sd": sd, "drops": " ".join(f"{x:.2f}" for x in g.drop_points),
                   "p_values": " ".join(f"{x:.3g}" for x in g.mcnemar_p)})
    gm = []
    for (ds, p, meth, ref), g in M.groupby(["dataset", "protocol", "method", "vs"], sort=False):
        mu, sd = msd(g.gain_points)
        gm.append({"dataset": ds, "protocol": p, "method": meth, "vs": ref, "n_seeds": len(g), "gain_mean": mu,
                   "gain_sd": sd, "max_p": g.p.max()})
    pd.DataFrame(dm).to_csv(os.path.join(OUT, "drops_mean_sd.csv"), index=False)
    pd.DataFrame(gm).to_csv(os.path.join(OUT, "gain_vs_tdms_mean_sd.csv"), index=False)
    A = pd.DataFrame(abl)
    A.to_csv(os.path.join(OUT, "ablation_per_seed.csv"), index=False)
    am = []
    for (ds, v), g in (A.groupby(["dataset", "variant"], sort=False) if len(A) else []):
        f = pooled[(pooled.dataset == ds) & (pooled.variant == "full") & (pooled.method == "TDMS-CNN")
                   & (pooled.protocol == "D") & pooled.seed.isin(g.seed)]
        r = {"dataset": ds, "variant": v, "label": VARIANT_LABEL[v], "n_seeds": len(g),
             "seeds": " ".join(str(s) for s in g.seed)}
        r["acc_mean"], r["acc_sd"] = msd(g.acc_variant)
        r["full_acc_mean_same_seeds"], r["full_acc_sd_same_seeds"] = msd(f.clip_acc)
        r["diff_mean"], r["diff_sd"] = msd(g.diff_points)
        r["diffs"] = " ".join(f"{x:.2f}" for x in g.diff_points)
        r["p_values"] = " ".join(f"{x:.3g}" for x in g.mcnemar_p)
        vv = pooled[(pooled.dataset == ds) & (pooled.variant == v) & (pooled.protocol == "D")]
        r["macro_f1_mean"], r["macro_f1_sd"] = msd(vv.macro_f1)
        r["vote_acc_mean"], r["vote_acc_sd"] = msd(vv.vote_acc)
        am.append(r)
    pd.DataFrame(am).to_csv(os.path.join(OUT, "ablation_mean_sd.csv"), index=False)
    pd.DataFrame(runinfo).to_csv(os.path.join(OUT, "run_info.csv"), index=False)
    cols = ["dataset", "protocol", "method", "variant", "setting", "seed", "fold", "mbid", "chunk_index", "true",
            "pred", "prob_pred", "correct", "tdms_ok"]
    pd.concat(preds)[cols].to_csv(os.path.join(OUT, "predictions_clips.csv.gz"), index=False,
                                  float_format="%.6g", compression="gzip")
    print(pd.DataFrame(rows)[["dataset", "method", "variant", "protocol", "n_seeds", "clip_acc_mean", "clip_acc_sd",
                              "vote_acc_mean"]].to_string(index=False))
    print(pd.DataFrame(am).to_string(index=False) if am else "no ablations yet")
    print("written", OUT)


if __name__ == "__main__":
    main()
