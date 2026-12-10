"""Step 2: metrics, comparisons and output tables for the TRF thaat and raga-within-thaat runs.

Per method (linear, TDMS-CNN), task and seed, all metrics follow the TRF pitch control (s03_evaluate):
  clip accuracy over all clips of the test songs (clips without a TDMS: pred NA, incorrect), pooled and per fold;
  macro-F1 per fold over the classes in y_true and y_pred (NA excluded); song accuracy per fold = majority
  vote over the song's clips with a prediction (ties: the tied class with the highest mean probability over the
  voting clips); raga within thaat: per thaat and fold, then the mean over the 10 thaats per fold, then
  mean and sample sd over the 5 folds; also clip accuracy pooled over all thaats' models.
Seeds: each per-seed value (fold mean, pooled) is computed first; tables give the mean and sample sd over
seeds 42, 142, 242.
Comparisons: exact two-sided McNemar on clips matched on (song_id, clip_id, fold, task) against TDMS 1-NN
MKL and MB (experiments/trf-pitch-control/results/predictions_clips.csv, protocol S) and Majumder S4
(experiments/majumder2025-reevaluation/results/predictions_clips.csv, protocol S4), per seed; and TDMS-CNN vs linear.
The TDMS and Majumder rows are recomputed here with the same metric code from their predictions and checked
against their summary.csv files.
Majority-class and chance baselines are copied from experiments/trf-pitch-control/results/summary.csv.

Writes to experiments/tdms-cnn-trf/results/: predictions_models.csv, summary.csv, summary_seeds.csv, raga_per_thaat.csv,
mcnemar.csv, run_info.csv, confusion_thaat_cnn_seed42.csv, baselines.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MAJ_RES, N_FOLDS, NA, OUT, TRF_RES, WORK, clip_index, mcnemar, metrics, thaats

SETTING = {"linear": "lin_wd1e-1", "cnn": "cnn_wd1e-4_do0.3"}
METHOD_NAME = {"linear": "Linear softmax", "cnn": "TDMS-CNN", "tdms_mkl": "TDMS 1-NN, MKL",
               "tdms_mb": "TDMS 1-NN, MB", "majumder": "Majumder S4"}
SEEDS = (42, 142, 242)


def model_predictions(idx, method, task, seed):
    """per-clip predictions of one (method, task, seed) over all 5 folds; clips without a TDMS -> NA."""
    rows = []
    base = os.path.join(WORK, "runs", task, SETTING[method], f"seed{seed}")
    for k in range(N_FOLDS):
        z = np.load(os.path.join(base, f"fold{k}.npz"))
        met = json.load(open(os.path.join(base, f"fold{k}_metrics.json")))
        test_rows = np.flatnonzero(idx.song_index.values == k)
        if task == "thaat":
            units = [("thaat", np.ones(len(idx), bool), idx.thaat.values)]
        else:
            units = [(f"raga:{th}", (idx.thaat == th).values, idx.raga.values) for th in thaats(idx)]
        for (name, pool, lab), info in zip(units, met["models"]):
            assert info["model"] == name
            labels = np.array(info["labels"])
            ti, tp = z[f"{name}|test_idx"], z[f"{name}|test_prob"]
            done = set(ti.tolist())
            for i, p in zip(ti, tp):
                rows.append({"fold": k, "task": name, "song_id": idx.song_id[i], "clip_id": int(idx.clip_id[i]),
                             "true": lab[i], "pred": labels[p.argmax()], "p_pred": float(p.max()),
                             "prob": dict(zip(labels, p.astype(float)))})
            for i in test_rows[pool[test_rows]]:
                if i not in done:
                    assert idx.tdms_ok[i] == 0
                    rows.append({"fold": k, "task": name, "song_id": idx.song_id[i], "clip_id": int(idx.clip_id[i]),
                                 "true": lab[i], "pred": NA, "p_pred": np.nan, "prob": {}})
    df = pd.DataFrame(rows)
    df["correct"] = (df.pred == df.true).astype(int)
    df["method"], df["seed"] = method, seed
    return df


def song_votes_prob(df):
    out = []
    for (task, sid), g in df.groupby(["task", "song_id"], sort=False):
        gv = g[g.pred != NA]
        if len(gv) == 0:
            pred = NA
        else:
            cnt = gv.pred.value_counts()
            tied = cnt.index[cnt == cnt.max()].tolist()
            if len(tied) > 1:
                means = {r: np.mean([p[r] for p in gv.prob]) for r in tied}
                pred = max(tied, key=lambda r: means[r])
            else:
                pred = tied[0]
        out.append({"fold": g.fold.iloc[0], "task": task, "song_id": sid, "true": g.true.iloc[0], "pred": pred,
                    "correct": int(pred == g.true.iloc[0])})
    return pd.DataFrame(out)


def per_fold_table(clips, songs, method, seed):
    """rows: task (thaat, raga:<th>, raga:mean_over_thaats, raga:pooled) x fold (0-4, pooled, mean, sd)."""
    rows = []
    tasks = sorted(clips.task.unique())
    for task in tasks:
        d, s = clips[clips.task == task], songs[songs.task == task]
        fr = []
        for k in range(N_FOLDS):
            dk, sk = d[d.fold == k], s[s.fold == k]
            r = {"method": method, "seed": seed, "task": task, "fold": str(k), **metrics(dk.true, dk.pred),
                 "song_acc": 100 * float(sk.correct.mean()), "n_test": len(dk)}
            rows.append(r)
            fr.append(r)
        rows.append({"method": method, "seed": seed, "task": task, "fold": "pooled", **metrics(d.true, d.pred),
                     "song_acc": 100 * float(s.correct.mean()), "n_test": len(d)})
        f = pd.DataFrame(fr)
        for stat in ("mean", "sd"):
            rows.append({"method": method, "seed": seed, "task": task, "fold": stat,
                         **{c: float(f[c].mean() if stat == "mean" else f[c].std(ddof=1))
                            for c in ("clip_acc", "macro_f1", "song_acc")}, "n_test": int(f.n_test.sum())})
    if any(t.startswith("raga:") for t in tasks):
        t = pd.DataFrame(rows)
        rg = t[t.task.str.startswith("raga:") & t.fold.isin([str(k) for k in range(N_FOLDS)])]
        per = rg.groupby("fold")[["clip_acc", "macro_f1", "song_acc"]].mean()
        for k, r in per.iterrows():
            rows.append({"method": method, "seed": seed, "task": "raga:mean_over_thaats", "fold": k, **r.to_dict()})
        for stat in ("mean", "sd"):
            v = per.mean() if stat == "mean" else per.std(ddof=1)
            rows.append({"method": method, "seed": seed, "task": "raga:mean_over_thaats", "fold": stat, **v.to_dict()})
        d = clips[clips.task.str.startswith("raga:")]
        rows.append({"method": method, "seed": seed, "task": "raga:pooled", "fold": "pooled",
                     "clip_acc": 100 * float(d.correct.mean()), "n_test": len(d)})
        pf = [100 * float(d[d.fold == k].correct.mean()) for k in range(N_FOLDS)]
        rows.append({"method": method, "seed": seed, "task": "raga:pooled", "fold": "mean",
                     "clip_acc": float(np.mean(pf))})
        rows.append({"method": method, "seed": seed, "task": "raga:pooled", "fold": "sd",
                     "clip_acc": float(np.std(pf, ddof=1))})
    return rows


def reference_predictions(idx):
    """TDMS S (MKL, MB) and Majumder S4 per-clip predictions in the same layout."""
    out = {}
    t = pd.read_csv(os.path.join(TRF_RES, "predictions_clips.csv"), dtype=str, keep_default_na=False)
    t = t[t.protocol == "S"]
    for v, name in (("MKL", "tdms_mkl"), ("MB", "tdms_mb")):
        d = t[t.variant == v].copy()
        d["fold"], d["clip_id"], d["correct"] = d.fold.astype(int), d.clip_id.astype(int), d.correct.astype(int)
        d["nn_distance"] = pd.to_numeric(d.nn_distance.replace("", np.nan))
        out[name] = d[["fold", "task", "song_id", "clip_id", "true", "pred", "correct", "nn_distance"]]
    m = pd.read_csv(os.path.join(MAJ_RES, "predictions_clips.csv"), dtype={"fold": str})
    m = m[m.protocol == "S4"].rename(columns={"model": "task"}).copy()
    m["fold"] = m.fold.astype(int)
    out["majumder"] = m[["fold", "task", "song_id", "clip_id", "true", "pred", "correct"]]
    for name, d in out.items():
        assert len(d) == 2 * len(idx), name
    return out


def ref_song_votes(name, d):
    if name == "majumder":
        s = pd.read_csv(os.path.join(MAJ_RES, "predictions_songs.csv"), dtype={"fold": str})
        s = s[s.protocol == "S4"].rename(columns={"model": "task"}).copy()
        s["fold"] = s.fold.astype(int)
        return s[["fold", "task", "song_id", "true", "pred", "correct"]]
    s = pd.read_csv(os.path.join(TRF_RES, "predictions_songs.csv"), dtype={"fold": str})
    s = s[(s.protocol == "S") & (s.variant == ("MKL" if name == "tdms_mkl" else "MB"))].copy()
    s["fold"] = s.fold.astype(int)
    return s[["fold", "task", "song_id", "true", "pred", "correct"]]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["linear", "cnn"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    idx = clip_index()
    th_list = thaats(idx)

    # ---------------- per-clip predictions and per-fold metrics of the trained models
    preds, table = [], []
    for method in args.methods:
        for task in ("thaat", "raga"):
            for seed in SEEDS:
                d = model_predictions(idx, method, task, seed)
                s = song_votes_prob(d)
                table += per_fold_table(d, s, method, seed)
                preds.append(d)
    P = pd.concat(preds)
    assert P.groupby(["method", "seed"]).size().eq(2 * len(idx)).all()
    P.drop(columns="prob").to_csv(os.path.join(out, "predictions_models.csv"), index=False)

    # ---------------- reference methods with the same metric code (checked against their summaries)
    REF = reference_predictions(idx)
    for name, d in REF.items():
        table += per_fold_table(d, ref_song_votes(name, d), name, "")
    T = pd.DataFrame(table)
    trf = pd.read_csv(os.path.join(TRF_RES, "summary.csv"), dtype={"fold": str})
    trf = trf[trf.protocol == "S"]
    maj = pd.read_csv(os.path.join(MAJ_RES, "summary.csv"), dtype={"fold": str})
    checks = []
    for name, v in (("tdms_mkl", "MKL"), ("tdms_mb", "MB")):
        for task in ["thaat", "raga:mean_over_thaats"] + [f"raga:{th}" for th in th_list]:
            for fold in [str(k) for k in range(N_FOLDS)] + ["mean", "sd"]:
                a = T[(T.method == name) & (T.task == task) & (T.fold == fold)].iloc[0]
                b = trf[(trf.variant == v) & (trf.task == task) & (trf.fold == fold)].iloc[0]
                for c in ("clip_acc", "macro_f1", "song_acc"):
                    checks.append(abs(a[c] - 100 * b[c]))
    assert max(checks) < 1e-9, max(checks)
    print(f"TDMS rows recomputed: max abs diff vs trf-pitch-control summary.csv {max(checks):.1e} "
          f"over {len(checks)} values")
    maj = maj[maj.protocol == "S4"]
    mchecks = []
    for task in ["thaat"] + [f"raga:{th}" for th in th_list]:
        for k in range(N_FOLDS):
            a = T[(T.method == "majumder") & (T.task == task) & (T.fold == str(k))].iloc[0]
            b = maj[(maj.model == task) & (maj.fold == str(k))].iloc[0]
            mchecks += [abs(a.clip_acc - 100 * b.test_clip_acc), abs(a.song_acc - 100 * b.test_song_acc)]
    print(f"Majumder rows recomputed: max abs diff (clip and song acc.) vs its summary.csv {max(mchecks):.1e} "
          f"over {len(mchecks)} values")
    assert max(mchecks) < 1e-9

    # ---------------- baselines (copied)
    bl = []
    for task in ["thaat", "raga:mean_over_thaats"] + [f"raga:{th}" for th in th_list]:
        r = trf[(trf.variant == "MKL") & (trf.task == task)]
        mean, sd = r[r.fold == "mean"].iloc[0], r[r.fold == "sd"].iloc[0]
        bl.append({"task": task, "chance": 100 * mean.chance, "majority_mean": 100 * mean.majority_baseline,
                   "majority_sd": 100 * sd.majority_baseline})
    BL = pd.DataFrame(bl)
    BL.to_csv(os.path.join(out, "baselines.csv"), index=False)

    # ---------------- seed aggregation
    T.insert(0, "method_name", T.method.map(METHOD_NAME))
    T.to_csv(os.path.join(out, "summary.csv"), index=False)
    agg = []
    for method in [*args.methods, "tdms_mkl", "tdms_mb", "majumder"]:
        for task in ["thaat", "raga:mean_over_thaats", "raga:pooled"] + [f"raga:{th}" for th in th_list]:
            t = T[(T.method == method) & (T.task == task)]
            if t.empty:
                continue
            row = {"method": method, "method_name": METHOD_NAME[method], "task": task}
            for c, fold, lab in (("clip_acc", "pooled", "clip_acc_pooled"), ("clip_acc", "mean", "clip_acc_foldmean"),
                                 ("clip_acc", "sd", "clip_acc_foldsd"), ("macro_f1", "mean", "macro_f1_foldmean"),
                                 ("song_acc", "mean", "song_acc_foldmean"), ("song_acc", "sd", "song_acc_foldsd"),
                                 ("song_acc", "pooled", "song_acc_pooled")):
                v = t[t.fold == fold][c].astype(float).values
                if len(v) == 0 or np.all(np.isnan(v)):
                    continue
                row[f"{lab}_mean"] = float(np.mean(v))
                row[f"{lab}_seedsd"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
                row["n_seeds"] = len(v)
            agg.append(row)
    A = pd.DataFrame(agg)
    A.to_csv(os.path.join(out, "summary_seeds.csv"), index=False)
    A[A.task.str.startswith("raga:") & ~A.task.isin(["raga:pooled"])].to_csv(
        os.path.join(out, "raga_per_thaat.csv"), index=False)

    # ---------------- McNemar
    mc = []
    key = ["fold", "task", "song_id", "clip_id"]
    for method in [m for m in ("cnn", "linear") if m in args.methods]:
        for seed in SEEDS:
            d = P[(P.method == method) & (P.seed == seed)]
            others = [("tdms_mkl", REF["tdms_mkl"]), ("tdms_mb", REF["tdms_mb"]), ("majumder", REF["majumder"])]
            if method == "cnn" and "linear" in args.methods:
                others.append(("linear", P[(P.method == "linear") & (P.seed == seed)]))
            for oname, o in others:
                j = d.merge(o[key + ["true", "correct"]], on=key, how="outer", suffixes=("", "_o"), indicator=True)
                assert (j._merge == "both").all(), (method, seed, oname)
                assert (j.true == j.true_o).all()
                for tname, sel in (("thaat", j.task == "thaat"), ("raga (pooled over thaats)", j.task != "thaat")):
                    g = j[sel]
                    b, c, p = mcnemar(g.correct, g.correct_o)
                    mc.append({"method": method, "seed": seed, "vs": oname, "task": tname, "n_matched": len(g),
                               "acc": 100 * g.correct.mean(), "acc_vs": 100 * g.correct_o.mean(),
                               "diff": 100 * (g.correct.mean() - g.correct_o.mean()),
                               "b_method_only": b, "c_vs_only": c, "p_value": p,
                               "test": "exact McNemar: binomtest(min(b,c), b+c, 0.5), two-sided"})
    pd.DataFrame(mc).to_csv(os.path.join(out, "mcnemar.csv"), index=False)

    # ---------------- run info and confusion
    ri = []
    for method in args.methods:
        for task in ("thaat", "raga"):
            for seed in SEEDS:
                for k in range(N_FOLDS):
                    met = json.load(open(os.path.join(WORK, "runs", task, SETTING[method], f"seed{seed}",
                                                      f"fold{k}_metrics.json")))
                    for m in met["models"]:
                        ri.append({"method": method, "task": m["model"], "seed": seed, "fold": k,
                                   "device": met["device"], "n_classes": m["n_classes"], "n_train": m["n_train"],
                                   "n_val": m["n_val"], "n_test_with_tdms": m["n_test_with_tdms"],
                                   "n_params": m["n_params"], "best_epoch": m["best_epoch"],
                                   "epochs_run": m["epochs_run"], "val_f1_best": m["best_val_f1_during_training"],
                                   "val_f1_restored": m["val_f1_restored"], "test_acc_with_tdms": m["test_acc_with_tdms"],
                                   "train_seconds": m["train_seconds"], "paused_seconds": m["paused_seconds"]})
    pd.DataFrame(ri).to_csv(os.path.join(out, "run_info.csv"), index=False)
    cm_method = "cnn" if "cnn" in args.methods else args.methods[0]
    d = P[(P.method == cm_method) & (P.seed == 42) & (P.task == "thaat")]
    cm = pd.crosstab(pd.Categorical(d.true, th_list), pd.Categorical(d.pred, th_list + [NA]), dropna=False)
    cm.index.name, cm.columns.name = "true \\ pred", None
    cm.to_csv(os.path.join(out, f"confusion_thaat_{cm_method}_seed42.csv"))

    pd.set_option("display.width", 250)
    print(A[A.task.isin(["thaat", "raga:mean_over_thaats", "raga:pooled"])].round(2).to_string(index=False))
    print(pd.DataFrame(mc).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
