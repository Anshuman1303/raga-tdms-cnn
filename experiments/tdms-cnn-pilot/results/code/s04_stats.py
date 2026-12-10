"""Metrics, paired tests and drops for TDMS 1-NN (Step 0) and the learned classifiers (Step 1).

Definitions (as in the clip-leakage run)
- clip_acc: % of all test clips correct; clips without a TDMS have no prediction and count as incorrect.
  clip_acc_with_tdms: % over the clips with a TDMS (secondary).
- macro_f1: sklearn macro-F1 over the ragas present in the test clips; a clip without a TDMS has prediction
  '<none>'.
- vote_acc: majority vote over each recording's test clips that have a prediction; ties -> TDMS: the raga
  with the smallest mean nearest-neighbour distance among the tied ragas; classifiers: the tied raga with
  the highest mean probability (fusion: fused score) over the recording's voting clips.
- fold mean and sample sd of clip_acc over the five test folds.
- McNemar: exact binomial, two-sided, on all clips matched on (mbid, chunk_index); b = method correct only,
  c = reference (TDMS, or for fusion also the TDMS-CNN) correct only; drops: b = correct under D only,
  c = correct under F / E only.

Writes to experiments/tdms-cnn-pilot/results/: summary.csv, mcnemar_vs_tdms.csv, drops.csv, predictions_tdms.csv,
predictions_models.csv, selection.csv, fusion_selected.csv, fusion_grid.csv, run_info.csv, step0_stats.csv,
td_reproduction.txt, inputs_info.json.
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CL_RES, DATASETS, OUT, WORK, clip_table, label_map, macro_f1, mcnemar, vote
from train_fold import SETTINGS

PROTOCOLS = ("D", "E", "F")


def model_votes(df, scores):
    """df index = clip row (aligned with scores, N x C, larger = better); columns mbid, true, pred."""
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
            pred = max(tied, key=lambda r: sc[LAB[r]])
        else:
            pred = tied[0]
        out.append((mbid, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["mbid", "true", "pred", "correct"])


LAB = {}


def metrics(df, votes):
    okd = df[df.tdms_ok == 1]
    return {"clip_acc": 100 * df.correct.mean(), "clip_acc_with_tdms": 100 * okd.correct.mean(),
            "macro_f1": macro_f1(df.true, df.pred), "vote_acc": 100 * votes.correct.mean(),
            "n_test": len(df), "n_no_tdms": int((df.tdms_ok == 0).sum()), "n_recordings": len(votes)}


def main(seed=42):
    os.makedirs(OUT, exist_ok=True)
    tdms = pd.read_csv(os.path.join(WORK, "step0_predictions.csv"), keep_default_na=False,
                       na_values={"nn_distance": [""]})
    sel = pd.read_csv(os.path.join(WORK, "selection.csv"))
    fus_sel = pd.read_csv(os.path.join(WORK, "fusion_selected.csv")) if os.path.exists(
        os.path.join(WORK, "fusion_selected.csv")) else pd.DataFrame(columns=["dataset", "protocol"])
    summ, preds, mc, drops, runinfo = [], [], [], [], []
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        LAB.clear(); LAB.update(lab)
        N, C = len(ct), len(ragas)
        correct = {}  # (method, protocol) -> per-clip correctness aligned with ct
        # ---------------- TDMS
        for (p, v), df in tdms[tdms.dataset == ds].groupby(["protocol", "variant"]):
            df = df.reset_index(drop=True)
            assert list(df.mbid) == list(ct.mbid) and list(df.chunk_index) == list(ct.chunk_index)
            correct[(f"TDMS {v}", p)] = df.correct.values
            fa = []
            for fold in ["pooled"] + list(range(5)):
                d = df if fold == "pooled" else df[df.fold == fold]
                vt = vote(d, score_col="nn_distance", tie="min")
                row = {"dataset": ds, "method": "TDMS 1-NN", "variant_or_setting": v, "protocol": p,
                       "fold": fold, **metrics(d, vt)}
                if fold != "pooled":
                    fa.append(row["clip_acc"])
                summ.append(row)
            summ[-6]["fold_mean"], summ[-6]["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
        # ---------------- learned classifiers
        fold_cols = {p: ct[{"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}[p]].values for p in PROTOCOLS}
        for st, (kind, lr, wd, do) in SETTINGS.items():
            is_sel = bool(sel[(sel.dataset == ds) & (sel.setting == st)].selected.iloc[0])
            for p in PROTOCOLS:
                run = os.path.join(WORK, "runs", ds, p, st, f"seed{seed}")
                if not all(os.path.exists(os.path.join(run, f"fold{k}_metrics.json")) for k in range(5)):
                    continue
                prob = np.zeros((N, C), dtype=np.float32)
                has = np.zeros(N, dtype=bool)
                for k in range(5):
                    z = np.load(os.path.join(run, f"fold{k}.npz"))
                    ti = z["test_idx"]
                    assert np.all(fold_cols[p][ti] == k) and not has[ti].any()
                    prob[ti] = z["test_prob"]
                    has[ti] = True
                    m = json.load(open(os.path.join(run, f"fold{k}_metrics.json")))
                    assert m["labels"] == ragas
                    runinfo.append({k2: m[k2] for k2 in ("dataset", "protocol", "setting", "model", "lr",
                                                          "weight_decay", "dropout", "seed", "fold", "val_fold",
                                                          "n_train", "n_val", "n_test_with_tdms", "n_params",
                                                          "best_epoch", "epochs_run", "val_f1_restored",
                                                          "test_acc_with_tdms", "train_seconds", "paused_seconds")})
                assert np.array_equal(has, ct.tdms_ok.values == 1)
                methods = [(kind, st, prob)]
                fz = fus_sel[(fus_sel.dataset == ds) & (fus_sel.protocol == p)]
                if kind == "cnn" and is_sel and len(fz):
                    z = np.load(os.path.join(WORK, "fusion", f"{ds}_{p}.npz"))
                    fs = np.zeros((N, C), dtype=np.float32)
                    fs[z["test_idx"]] = z["score"]
                    assert np.array_equal(np.sort(z["test_idx"]), ok)
                    methods.append(("fusion", f"{st}+TDMS MB (w {fz.w.iloc[0]}, beta {fz.beta.iloc[0]})", fs))
                for mname, label, sc in methods:
                    pred = np.where(has, np.array(ragas)[sc.argmax(1)], "<none>")
                    df = pd.DataFrame({"mbid": ct.mbid, "chunk_index": ct.chunk_index, "fold": fold_cols[p],
                                       "true": ct.raga_id, "pred": pred, "tdms_ok": ct.tdms_ok})
                    df["correct"] = (df.pred == df.true).astype(int)
                    df["prob_pred"] = np.where(has, sc.max(1), np.nan)
                    fa = []
                    for fold in ["pooled"] + list(range(5)):
                        d = df if fold == "pooled" else df[df.fold == fold]
                        row = {"dataset": ds, "method": {"linear": "Linear softmax", "cnn": "TDMS-CNN",
                                                         "fusion": "Fusion CNN + TDMS MB"}[mname],
                               "variant_or_setting": label, "selected": is_sel, "protocol": p, "fold": fold,
                               **metrics(d, model_votes(d, sc))}
                        if fold != "pooled":
                            fa.append(row["clip_acc"])
                        summ.append(row)
                    summ[-6]["fold_mean"], summ[-6]["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
                    if is_sel:
                        key = {"linear": "Linear", "cnn": "TDMS-CNN", "fusion": "Fusion"}[mname]
                        correct[(key, p)] = df.correct.values
                        preds.append(df.assign(dataset=ds, protocol=p, method=key, setting=label))
        # ---------------- McNemar vs TDMS (same protocol, all clips matched by construction)
        for (meth, p), cv in correct.items():
            if meth in ("TDMS MKL", "TDMS MB"):
                continue
            refs = ["TDMS MKL", "TDMS MB"] + (["TDMS-CNN"] if meth == "Fusion" else [])
            for ref in refs:
                b, c, pv = mcnemar(cv, correct[(ref, p)])
                mc.append({"dataset": ds, "protocol": p, "method": meth, "vs": ref, "n_clips": len(cv),
                           "acc_method": 100 * cv.mean(), "acc_ref": 100 * correct[(ref, p)].mean(),
                           "diff_points": 100 * (cv.mean() - correct[(ref, p)].mean()),
                           "b_method_only": b, "c_ref_only": c, "p": pv})
        # ---------------- drops D - F, D - E
        for meth in sorted({m for m, _ in correct}):
            for q in ("F", "E"):
                if (meth, "D") in correct and (meth, q) in correct:
                    a_, b_ = correct[(meth, "D")], correct[(meth, q)]
                    b, c, pv = mcnemar(a_, b_)
                    drops.append({"dataset": ds, "method": meth, "comparison": f"D - {q}", "acc_D": 100 * a_.mean(),
                                  "acc_other": 100 * b_.mean(), "drop_points": 100 * (a_.mean() - b_.mean()),
                                  "b_D_only": b, "c_other_only": c, "mcnemar_p": pv})
    # ---------------- protocol D metrics must equal the published TD rows (clip-leakage summary.csv)
    S = pd.DataFrame(summ)
    pub = pd.read_csv(os.path.join(CL_RES, "summary.csv"))
    pub = pub[(pub.method == "TDMS") & (pub.protocol == "TD")]
    mine = S[(S.method == "TDMS 1-NN") & (S.protocol == "D")].astype({"fold": str})
    m = pub.merge(mine, left_on=["dataset", "variant_or_seed", "fold"],
                  right_on=["dataset", "variant_or_setting", "fold"], suffixes=("_pub", ""))
    assert len(m) == 24, len(m)
    lines = []
    for a_, b_ in (("clip_acc_pub", "clip_acc"), ("macro_f1_pub", "macro_f1"), ("vote_acc_pub", "vote_acc"),
                   ("clip_acc_excl_no_tdms", "clip_acc_with_tdms")):
        d = float((m[a_] - m[b_]).abs().max())
        lines.append(f"{b_}: {len(m)} rows (2 datasets x 2 variants x pooled + 5 folds), max |difference| {d:.1e} (limit 1e-9, floating-point summation order)")
        assert d < 1e-9, lines[-1]
    with open(os.path.join(OUT, "td_metric_check.txt"), "w") as fh:
        fh.write("Protocol D (TDMS 1-NN) vs published TD rows of experiments/clip-leakage-compmusic/results/summary.csv\n"
                 + "\n".join(lines) + "\nPASSED\n")
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.DataFrame(mc).to_csv(os.path.join(OUT, "mcnemar_vs_tdms.csv"), index=False)
    pd.DataFrame(drops).to_csv(os.path.join(OUT, "drops.csv"), index=False)
    pd.DataFrame(runinfo).to_csv(os.path.join(OUT, "run_info.csv"), index=False)
    tdms.to_csv(os.path.join(OUT, "predictions_tdms.csv"), index=False)
    if preds:
        cols = ["dataset", "protocol", "method", "setting", "fold", "mbid", "chunk_index", "true", "pred",
                "prob_pred", "correct", "tdms_ok"]
        pd.concat(preds)[cols].to_csv(os.path.join(OUT, "predictions_models.csv"), index=False)
    for f in ("selection.csv", "fusion_selected.csv", "fusion_grid.csv", "step0_stats.csv", "td_reproduction.txt",
              "inputs_info.json"):
        if os.path.exists(os.path.join(WORK, f)):
            shutil.copy(os.path.join(WORK, f), os.path.join(OUT, f))
    print("written", OUT)


if __name__ == "__main__":
    main()
