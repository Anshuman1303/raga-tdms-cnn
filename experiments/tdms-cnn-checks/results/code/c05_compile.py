"""Compile the results of both checks into experiments/tdms-cnn-checks/results/ (CSVs, figure, markdown tables).

Definitions (as in the pilot and the robustness runs)
- clip_acc: % of all test clips correct; clips without a TDMS have no prediction and count as incorrect.
- macro_f1: sklearn macro-F1 over the ragas present in the test clips ('<none>' for clips without a TDMS).
- vote_acc: majority vote over each recording's test clips with a prediction; ties -> classifiers: highest mean
  probability over the recording's voting clips; 1-NN: smallest mean nearest-neighbour distance.
- fold mean and sample sd of clip_acc over the five test folds.
- McNemar: exact binomial, two-sided, on all clips matched on (mbid, chunk_index).
- Over seeds: mean and sample sd (ddof 1) over seeds 42, 142, 242.

Check 1 reference methods: full TDMS-CNN (cnn_wd1e-4_do0.3) per seed from
experiments/tdms-cnn-robustness/work/runs (seed 42 = the pilot's run), asserted equal to
experiments/tdms-cnn-robustness/results/summary_per_seed.csv; TDMS 1-NN MKL / MB from experiments/tdms-cnn-pilot/results/predictions_tdms.csv.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CNN2D, DATASETS, OUT, PILOT_RES, PROTOCOL_COL, PROTOCOLS, ROB_RES, ROB_WORK, SEEDS, WORK,
                    clip_table, fmt_p, label_map, macro_f1, mcnemar, model_votes, msd, nn_votes)
from train1d import SETTINGS1D, run_dir1d

FAM_LABEL = {"linear": "h1 linear softmax", "mlp": "h2 MLP", "cnn1d": "h3 1-D CNN"}
INP_LABEL = {"marg": "TDMS marginal", "hist": "pitch histogram"}
SHIFT_ORDER = ["-20", "-10", "-5", "-3", "-2", "-1", "0", "0u", "1", "2", "3", "5", "10", "20", "50", "70"]


def metrics(df, votes):
    okd = df[df.tdms_ok == 1]
    return {"clip_acc": 100 * df.correct.mean(), "clip_acc_with_tdms": 100 * okd.correct.mean(),
            "macro_f1": macro_f1(df.true, df.pred), "vote_acc": 100 * votes.correct.mean(),
            "n_test": len(df), "n_no_tdms": int((df.tdms_ok == 0).sum()), "n_recordings": len(votes)}


def load_run(run, ct, ragas, p, runinfo=None, extra=None):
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
        assert m["labels"] == ragas
        if runinfo is not None:
            runinfo.append({**(extra or {}), **{c: m.get(c) for c in (
                "input", "dataset", "protocol", "setting", "model", "lr", "weight_decay", "dropout", "seed", "fold",
                "val_fold", "n_train", "n_val", "n_test_with_tdms", "n_params", "best_epoch", "epochs_run",
                "val_f1_restored", "test_acc_with_tdms", "train_seconds", "paused_seconds", "device")}})
    assert np.array_equal(has, ct.tdms_ok.values == 1)
    return prob, has


def frame(ct, p, prob, has, ragas):
    pred = np.where(has, np.array(ragas)[prob.argmax(1)], "<none>")
    df = pd.DataFrame({"mbid": ct.mbid, "chunk_index": ct.chunk_index, "fold": ct[PROTOCOL_COL[p]].values,
                       "true": ct.raga_id, "pred": pred, "tdms_ok": ct.tdms_ok})
    df["correct"] = (df.pred == df.true).astype(int)
    return df


def summarise(df, votes_fn, base):
    rows, fa = [], []
    for fold in ["pooled"] + list(range(5)):
        d = df if fold == "pooled" else df[df.fold == fold]
        row = {**base, "fold": fold, **metrics(d, votes_fn(d))}
        if fold != "pooled":
            fa.append(row["clip_acc"])
        rows.append(row)
    rows[0]["fold_mean"], rows[0]["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
    return rows


def check1():
    summ, mc, runinfo, preds = [], [], [], []
    tdms = pd.read_csv(os.path.join(PILOT_RES, "predictions_tdms.csv"), keep_default_na=False,
                       na_values={"nn_distance": [""]})
    rob = pd.read_csv(os.path.join(ROB_RES, "summary_per_seed.csv"))
    nn1 = pd.read_csv(os.path.join(WORK, "nn1d_predictions.csv.gz"), keep_default_na=False,
                      na_values={"nn_distance": [""]})
    sel = {inp: json.load(open(os.path.join(WORK, f"selected_{inp}.json"))) for inp in ("marg", "hist")
           if os.path.exists(os.path.join(WORK, f"selected_{inp}.json"))}
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        correct = {}
        for (p, v), df in tdms[tdms.dataset == ds].groupby(["protocol", "variant"]):
            df = df.reset_index(drop=True)
            assert list(df.mbid) == list(ct.mbid) and list(df.chunk_index) == list(ct.chunk_index)
            correct[("2-D", f"TDMS 1-NN {v}", p, 0)] = df.correct.values
        # full TDMS-CNN, per seed (reference)
        for p in PROTOCOLS:
            for seed in SEEDS:
                r = load_run(os.path.join(ROB_WORK, "runs", ds, p, CNN2D, f"seed{seed}"), ct, ragas, p)
                assert r is not None, (ds, p, seed)
                df = frame(ct, p, *r, ragas)
                rows = summarise(df, lambda d: model_votes(d, r[0], lab),
                                 {"dataset": ds, "input": "2-D TDMS", "method": "Full TDMS-CNN", "setting": CNN2D,
                                  "protocol": p, "seed": seed})
                q = rob[(rob.dataset == ds) & (rob.setting == CNN2D) & (rob.protocol == p) & (rob.seed == seed)
                        & (rob.fold == "pooled")]
                assert len(q) == 1 and abs(q.clip_acc.iloc[0] - rows[0]["clip_acc"]) < 1e-9
                assert abs(q.vote_acc.iloc[0] - rows[0]["vote_acc"]) < 1e-9
                summ += rows
                correct[("2-D", "Full TDMS-CNN", p, seed)] = df.correct.values
        # 1-D models
        for inp in ("marg", "hist"):
            for fam in ("linear", "mlp", "cnn1d"):
                st = sel.get(inp, {}).get(ds, {}).get(fam)
                if st is None:
                    continue
                for p in PROTOCOLS:
                    for seed in SEEDS:
                        r = load_run(run_dir1d(inp, ds, p, st, seed), ct, ragas, p, runinfo, {"check": 1})
                        if r is None:
                            continue
                        df = frame(ct, p, *r, ragas)
                        summ += summarise(df, lambda d: model_votes(d, r[0], lab),
                                          {"dataset": ds, "input": INP_LABEL[inp], "method": FAM_LABEL[fam],
                                           "setting": st, "protocol": p, "seed": seed})
                        correct[(inp, fam, p, seed)] = df.correct.values
                        preds.append(df[["mbid", "chunk_index", "pred", "correct"]].assign(
                            dataset=ds, input=inp, model=fam, setting=st, protocol=p, seed=seed))
            # 1-NN on the 1-D distribution
            for p in PROTOCOLS:
                df = nn1[(nn1.input == inp) & (nn1.dataset == ds) & (nn1.protocol == p)].reset_index(drop=True)
                assert list(df.mbid) == list(ct.mbid) and list(df.chunk_index) == list(ct.chunk_index)
                summ += summarise(df, lambda d: nn_votes(d, "nn_distance"),
                                  {"dataset": ds, "input": INP_LABEL[inp], "method": "1-NN, Bhattacharyya (MB)",
                                   "setting": "", "protocol": p, "seed": 0})
                correct[(inp, "nn1d", p, 0)] = df.correct.values
        # McNemar: every 1-D method vs full TDMS-CNN (same seed) and vs TDMS 1-NN MB / MKL (same protocol)
        for (inp, meth, p, seed), cv in correct.items():
            if inp == "2-D":
                continue
            refs = [("TDMS 1-NN MB", ("2-D", "TDMS 1-NN MB", p, 0)), ("TDMS 1-NN MKL", ("2-D", "TDMS 1-NN MKL", p, 0))]
            if seed:
                refs.insert(0, ("Full TDMS-CNN, same seed", ("2-D", "Full TDMS-CNN", p, seed)))
            else:
                for s2 in SEEDS:
                    refs.append((f"Full TDMS-CNN, seed {s2}", ("2-D", "Full TDMS-CNN", p, s2)))
            for name, key in refs:
                rv = correct[key]
                b, c, pv = mcnemar(cv, rv)
                mc.append({"dataset": ds, "input": INP_LABEL[inp],
                           "method": FAM_LABEL.get(meth, "1-NN, Bhattacharyya (MB)"), "protocol": p, "seed": seed,
                           "vs": name, "n_clips": len(cv), "acc_method": 100 * cv.mean(), "acc_ref": 100 * rv.mean(),
                           "diff_points": 100 * (cv.mean() - rv.mean()), "b_method_only": b, "c_ref_only": c,
                           "p_value": pv})
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(OUT, "check1_summary_per_seed.csv"), index=False)
    pooled = summ[summ.fold == "pooled"]
    ms = []
    for (ds, inp, meth, st, p), g in pooled.groupby(["dataset", "input", "method", "setting", "protocol"], sort=False):
        row = {"dataset": ds, "input": inp, "method": meth, "setting": st, "protocol": p, "n_seeds": len(g),
               "seeds": " ".join(str(s) for s in g.seed)}
        for col in ("clip_acc", "macro_f1", "vote_acc", "clip_acc_with_tdms"):
            row[f"{col}_mean"], row[f"{col}_sd"] = msd(g[col])
            row[f"{col}_per_seed"] = " ".join(f"{v:.2f}" for v in g[col])
        ms.append(row)
    ms = pd.DataFrame(ms)
    ms.to_csv(os.path.join(OUT, "check1_mean_sd.csv"), index=False)
    mc = pd.DataFrame(mc)
    mc.to_csv(os.path.join(OUT, "check1_mcnemar.csv"), index=False)
    # differences to the full TDMS-CNN, mean +- sd over seeds
    dd = []
    for (ds, inp, meth, p), g in mc[mc.vs == "Full TDMS-CNN, same seed"].groupby(
            ["dataset", "input", "method", "protocol"], sort=False):
        m, s = msd(g.diff_points)
        dd.append({"dataset": ds, "input": inp, "method": meth, "protocol": p, "n_seeds": len(g),
                   "diff_mean": m, "diff_sd": s, "diff_per_seed": " ".join(f"{v:+.2f}" for v in g.diff_points),
                   "p_per_seed": " ".join(fmt_p(v) for v in g.p_value), "max_p": g.p_value.max()})
    pd.DataFrame(dd).to_csv(os.path.join(OUT, "check1_diff_vs_full_cnn.csv"), index=False)
    if preds:
        pd.concat(preds).to_csv(os.path.join(OUT, "check1_predictions_clips.csv.gz"), index=False, compression="gzip")
    # selection table
    sl = []
    for inp in ("marg", "hist"):
        f = os.path.join(WORK, f"selection_{inp}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            g = d.groupby(["input", "dataset", "family", "setting"], sort=False).agg(
                n_folds=("fold", "size"), mean_val_macro_f1=("val_f1_restored", "mean"),
                mean_best_epoch=("best_epoch", "mean"), d_test_acc_with_tdms_mean=("test_acc_with_tdms", "mean"))
            g = g.reset_index()
            g["kind"] = [SETTINGS1D[s][0] for s in g.setting]
            g["weight_decay"] = [SETTINGS1D[s][2] for s in g.setting]
            g["dropout"] = [SETTINGS1D[s][3] for s in g.setting]
            g["selected"] = [sel.get(i, {}).get(ds_, {}).get(fa) == s for i, ds_, fa, s in
                             zip(g.input, g.dataset, g.family, g.setting)]
            sl.append(g)
    if sl:
        pd.concat(sl).to_csv(os.path.join(OUT, "check1_selection.csv"), index=False)
    return runinfo


def check2():
    runinfo = []
    curves, retrain, clips = [], [], []
    pil = pd.read_csv(os.path.join(PILOT_RES, "summary.csv"))
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        f = os.path.join(WORK, "shift", f"cnn_{ds}.csv")
        if not os.path.exists(f):
            continue
        # step 1: retrained seed-42 model vs the original seed-42 run
        r = load_run(os.path.join(WORK, "runs", ds, "D", CNN2D, "seed42"), ct, ragas, "D", runinfo, {"check": 2})
        df = frame(ct, "D", *r, ragas)
        new = summarise(df, lambda d: model_votes(d, r[0], lab), {})
        r0 = load_run(os.path.join(ROB_WORK, "runs", ds, "D", CNN2D, "seed42"), ct, ragas, "D")
        df0 = frame(ct, "D", *r0, ragas)
        q = pil[(pil.dataset == ds) & (pil.variant_or_setting == CNN2D) & (pil.protocol == "D")]
        qp = q[q.fold == "pooled"].iloc[0]
        assert abs(qp.clip_acc - 100 * df0.correct.mean()) < 1e-9
        b, c, pv = mcnemar(df.correct.values, df0.correct.values)
        for row in new:
            fo = row["fold"]
            o = q[q.fold.astype(str) == str(fo)].iloc[0]
            retrain.append({"dataset": ds, "fold": fo, "retrained_clip_acc": row["clip_acc"],
                            "original_clip_acc": o.clip_acc, "diff_points": row["clip_acc"] - o.clip_acc,
                            "retrained_vote_acc": row["vote_acc"], "original_vote_acc": o.vote_acc,
                            "retrained_macro_f1": row["macro_f1"], "original_macro_f1": o.macro_f1,
                            **({"b_retrained_only": b, "c_original_only": c, "mcnemar_p": pv,
                                "n_same_prediction": int((df.pred.values == df0.pred.values).sum()),
                                "n_clips": len(df)} if fo == "pooled" else {})})
        cnn = pd.read_csv(f)
        cnn["shift"] = cnn["shift"].astype(str)
        for _, x in cnn.iterrows():
            curves.append({"dataset": ds, "method": "TDMS-CNN", "shift": x["shift"], "clip_acc": x.clip_acc,
                           "vote_acc": x.vote_acc})
        cc = pd.read_csv(os.path.join(WORK, "shift", f"cnn_{ds}_clips.csv.gz"), keep_default_na=False,
                         na_values={"prob_pred": [""]})
        clips.append(cc.assign(method="TDMS-CNN")[["dataset", "method", "shift", "mbid", "chunk_index", "fold",
                                                   "true", "pred", "correct"]])
        assert abs(cnn[cnn["shift"] == "0"].clip_acc.iloc[0] - new[0]["clip_acc"]) < 1e-9
        for v in ("MKL", "MB"):
            g = os.path.join(WORK, "shift", f"tdms_{ds}_{v}.csv.gz")
            if not os.path.exists(g):
                continue
            t = pd.read_csv(g, keep_default_na=False, na_values={"nn_distance": [""]}, dtype={"shift": str})
            for s, d in t.groupby("shift", sort=False):
                d = d.reset_index(drop=True)
                curves.append({"dataset": ds, "method": f"TDMS 1-NN {v}", "shift": s,
                               "clip_acc": 100 * d.correct.mean(),
                               "vote_acc": 100 * nn_votes(d, "nn_distance").correct.mean()})
            clips.append(t.assign(method=f"TDMS 1-NN {v}")[["dataset", "method", "shift", "mbid", "chunk_index",
                                                             "fold", "true", "pred", "correct"]])
    if not curves:
        return runinfo
    cv = pd.DataFrame(curves)
    out = []
    for (ds, meth), g in cv.groupby(["dataset", "method"], sort=False):
        a0 = g[g["shift"] == "0"].iloc[0]
        for _, x in g.iterrows():
            out.append({**x.to_dict(), "clip_acc_minus_s0": x.clip_acc - a0.clip_acc,
                        "clip_acc_rel_s0_pct": 100 * x.clip_acc / a0.clip_acc,
                        "vote_acc_minus_s0": x.vote_acc - a0.vote_acc,
                        "vote_acc_rel_s0_pct": 100 * x.vote_acc / a0.vote_acc})
    cv = pd.DataFrame(out)
    cv["order"] = cv["shift"].map({s: i for i, s in enumerate(SHIFT_ORDER)})
    cv = cv.sort_values(["dataset", "method", "order"]).drop(columns="order")
    cv.to_csv(os.path.join(OUT, "check2_shift_curves.csv"), index=False)
    pd.DataFrame(retrain).to_csv(os.path.join(OUT, "check2_retrain_vs_original.csv"), index=False)
    pd.concat(clips).to_csv(os.path.join(OUT, "check2_predictions_clips.csv.gz"), index=False, compression="gzip")
    for f in glob.glob(os.path.join(WORK, "shift", "*check*.json")):
        with open(f) as fh:
            data = json.load(fh)
        json.dump(data, open(os.path.join(OUT, "check2_" + os.path.basename(f)), "w"), indent=1)
    plot(cv)
    return runinfo


def plot(cv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"TDMS-CNN": "#1f5fa8", "TDMS 1-NN MB": "#c2571a", "TDMS 1-NN MKL": "#7a7a7a"}
    sh = [s for s in SHIFT_ORDER if s not in ("0u", "50", "70")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for meth in ("TDMS-CNN", "TDMS 1-NN MB", "TDMS 1-NN MKL"):
            g = cv[(cv.dataset == ds) & (cv.method == meth)].set_index("shift")
            if g.empty:
                continue
            xs = [int(s) for s in sh if s in g.index]
            ys = [g.loc[s, "clip_acc"] for s in sh if s in g.index]
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.6, color=colors[meth], label=meth)
            for s, mk in (("50", "s"), ("70", "^")):
                if s in g.index:
                    ax.plot([int(s) - 22], [g.loc[s, "clip_acc"]], marker=mk, color=colors[meth], ls="none", ms=5)
        ax.set_xticks([-20, -10, -5, 0, 5, 10, 20, 28, 48])
        ax.set_xticklabels(["-20", "-10", "-5", "0", "5", "10", "20", "+50\n(Pa)", "+70\n(Ma)"])
        ax.set_title({"hmd": "HMD", "cmd": "CMD"}[ds])
        ax.set_xlabel("Shift of the test surface (bins of 10 cents)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Clip accuracy (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "check2_shift_curves.png"), dpi=160)


def main():
    os.makedirs(OUT, exist_ok=True)
    ri = []
    if os.path.exists(os.path.join(WORK, "nn1d_predictions.csv.gz")):
        ri += check1()
    ri += check2()
    # run_info: every fold run of both checks (grid and final), from the fold metrics files
    rows = []
    files = (sorted(glob.glob(os.path.join(WORK, "runs1d", "*", "*", "*", "*", "*", "fold*_metrics.json")))
             + sorted(glob.glob(os.path.join(WORK, "runs", "*", "*", "*", "*", "fold*_metrics.json"))))
    for f in files:
        m = json.load(open(f))
        chk = 1 if "runs1d" in f else 2
        sel_ = json.load(open(os.path.join(WORK, f"selected_{m['input']}.json"))) if chk == 1 else None
        rows.append({"check": chk, "input": m.get("input", "2-D TDMS"),
                     **{c: m.get(c) for c in ("dataset", "protocol", "setting", "model", "lr", "weight_decay", "dropout",
                                              "seed", "fold", "val_fold", "n_train", "n_val", "n_test_with_tdms",
                                              "n_params", "best_epoch", "epochs_run", "val_f1_restored",
                                              "test_acc_with_tdms", "train_seconds", "paused_seconds")},
                     "device": m.get("device") if chk == 1 else "cuda",
                     "selected_setting": (sel_[m["dataset"]][m["model"]] == m["setting"]) if chk == 1 else True})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "run_info.csv"), index=False)


if __name__ == "__main__":
    main()
