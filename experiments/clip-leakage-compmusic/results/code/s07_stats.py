"""Step 7: metrics, leakage effects, paired tests, contamination.

Writes results/summary.csv, leakage_effect.csv, contamination_clip.csv, same_recording_nn.csv,
reference_values.csv.

Definitions
- clip_acc: % of test clips correct; TDMS clips without a TDMS count as incorrect (primary);
  clip_acc_excl_no_tdms: secondary, over clips with a TDMS.
- macro_f1: sklearn f1_score(average='macro', labels = ragas present in the test clips, zero_division=0);
  a TDMS clip without a TDMS has prediction '<none>' (counts against its true raga).
- vote_acc: majority vote over each recording's test clips (TC: per (recording, fold); NC: 03's own vote
  per pseudo-recording = (recording, fold_clip), ties -> highest mean softmax prob, as in 03).
  TDMS vote ties -> raga with the smallest mean nearest-neighbour distance among the tied ragas;
  clips without a TDMS do not vote; a group with no votes counts as incorrect.
- ND (recording-disjoint CNN, protocol D): chunk predictions copied from
  reference_results/cnn/predictions_chunks.csv; vote_acc = recording accuracy from
  reference_results/cnn/predictions_recordings.csv.
- McNemar: exact binomial, two-sided (scipy.stats.binomtest(min(b, c), b + c, 0.5)), b = correct under the
  clip-random protocol only, c = correct under the recording-disjoint protocol only.
- Wilcoxon: per recording, mean clip correctness under each protocol; scipy.stats.wilcoxon(x, y),
  two-sided, default zero_method ('wilcox'); n = recordings; median difference x - y in points.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, REF_RES, RES, read_csv

KEY = ["mbid", "chunk_index"]


def macro_f1(true, pred):
    return 100 * f1_score(true, pred, average="macro", labels=np.unique(true), zero_division=0)


def tdms_votes(df, group_cols):
    out = []
    for key, g in df.groupby(group_cols, sort=True):
        gv = g[g.tdms_ok == 1]
        true = g.true.iloc[0]
        if len(gv) == 0:
            out.append((key, true, "<none>", 0))
            continue
        cnt = gv.pred.value_counts()
        tied = cnt.index[cnt == cnt.max()].tolist()
        if len(tied) > 1:
            md = gv[gv.pred.isin(tied)].groupby("pred").nn_distance.mean()
            pred = md.idxmin()
        else:
            pred = tied[0]
        out.append((key, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["group", "true", "pred", "correct"])


def mcnemar(x, y):
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c else 1.0
    return b, c, float(p)


def paired(dfa, dfb, label):
    m = dfa[KEY + ["correct"]].merge(dfb[KEY + ["correct"]], on=KEY, how="outer", suffixes=("_a", "_b"),
                                      indicator=True)
    if not (m._merge == "both").all() or len(m) != len(dfa) or len(m) != len(dfb):
        sys.exit(f"{label}: clips do not match between protocols (stop and check)")
    b, c, p = mcnemar(m.correct_a.values, m.correct_b.values)
    r = m.groupby("mbid")[["correct_a", "correct_b"]].mean()
    d = r.correct_a - r.correct_b
    w = wilcoxon(r.correct_a.values, r.correct_b.values)
    return {"mcnemar_n": len(m), "b_cliprandom_only": b, "c_recdisjoint_only": c, "mcnemar_p": p,
            "wilcoxon_n_recordings": len(r), "wilcoxon_n_nonzero": int((d != 0).sum()),
            "median_diff_points": 100 * float(d.median()), "mean_diff_points": 100 * float(d.mean()),
            "wilcoxon_stat": float(w.statistic), "wilcoxon_p": float(w.pvalue)}


def main():
    pt = pd.read_csv(os.path.join(RES, "predictions_tdms.csv"), keep_default_na=False,
                     na_values={"nn_distance": [""]})
    pn = pd.read_csv(os.path.join(RES, "predictions_cnn_NC.csv"))
    pnr = pd.read_csv(os.path.join(RES, "predictions_cnn_NC_pseudorec.csv"))
    ref_ch = pd.read_csv(os.path.join(REF_RES, "cnn", "predictions_chunks.csv"))
    ref_rec = pd.read_csv(os.path.join(REF_RES, "cnn", "predictions_recordings.csv"))
    ref_sum = pd.read_csv(os.path.join(REF_RES, "cnn", "summary.csv"))
    summ, eff, cont, same, refv = [], [], [], [], []

    for ds in DATASETS:
        cf = pd.read_csv(os.path.join(RES, f"clip_folds_{ds}.csv"))
        # ---------------- TDMS summary
        for (p, v), df in pt[pt.dataset == ds].groupby(["protocol", "variant"]):
            assert len(df) == len(cf)
            groups = ["mbid"] if p != "TC" else ["mbid", "fold"]
            vt = tdms_votes(df, groups)
            fold_rows = []
            parts = [("pooled", df, vt)]
            if p != "TL":
                for k in range(5):
                    dk = df[df.fold.astype(str) == str(k)]
                    gk = tdms_votes(dk, groups)
                    parts.append((str(k), dk, gk))
            for fold, d, g in parts:
                ok = d[d.tdms_ok == 1]
                pred = d.pred.where(d.tdms_ok == 1, "<none>")
                row = {"dataset": ds, "method": "TDMS", "protocol": p, "variant_or_seed": v, "fold": fold,
                       "clip_acc": 100 * d.correct.mean(), "macro_f1": macro_f1(d.true, pred),
                       "vote_acc": 100 * g.correct.mean(), "n_test": len(d), "n_vote_groups": len(g),
                       "n_no_tdms": int((d.tdms_ok == 0).sum()), "clip_acc_excl_no_tdms": 100 * ok.correct.mean(),
                       "n_tied_predictions": int((d.n_tied_at_min > 1).sum()), "source": "this run"}
                if fold != "pooled":
                    fold_rows.append(row["clip_acc"])
                summ.append(row)
            if fold_rows:
                for r in summ:
                    if (r["dataset"], r["method"], r["protocol"], r["variant_or_seed"], r["fold"]) == (ds, "TDMS", p, v, "pooled"):
                        r["fold_mean"], r["fold_sd"] = float(np.mean(fold_rows)), float(np.std(fold_rows, ddof=1))
        # ---------------- CNN NC summary
        for seed, df in pn[pn.dataset == ds].groupby("seed"):
            rv = pnr[(pnr.dataset == ds) & (pnr.seed == seed)]
            fa = []
            for k in range(5):
                dk, rk = df[df.fold == k], rv[rv.fold == k]
                fa.append(100 * dk.correct.mean())
                summ.append({"dataset": ds, "method": "CNN", "protocol": "NC", "variant_or_seed": seed, "fold": str(k),
                             "clip_acc": fa[-1], "macro_f1": macro_f1(dk.true_raga, dk.pred_raga),
                             "vote_acc": 100 * rk.correct.mean(), "n_test": len(dk), "n_vote_groups": len(rk),
                             "source": "this run"})
            summ.append({"dataset": ds, "method": "CNN", "protocol": "NC", "variant_or_seed": seed, "fold": "pooled",
                         "clip_acc": 100 * df.correct.mean(), "macro_f1": macro_f1(df.true_raga, df.pred_raga),
                         "vote_acc": 100 * rv.correct.mean(), "n_test": len(df), "n_vote_groups": len(rv),
                         "fold_mean": float(np.mean(fa)), "fold_sd": float(np.std(fa, ddof=1)), "source": "this run"})
        # ---------------- CNN ND (copied predictions)
        for seed, df in ref_ch[(ref_ch.dataset == ds) & (ref_ch.protocol == "D")].groupby("seed"):
            df = df.assign(correct=(df.true_raga == df.pred_raga).astype(int))
            rr = ref_rec[(ref_rec.dataset == ds) & (ref_rec.protocol == "D") & (ref_rec.seed == seed)]
            rs = ref_sum[(ref_sum.dataset == ds) & (ref_sum.protocol == "D") & (ref_sum.seed == seed)]
            fa = []
            for k in range(5):
                dk, rk = df[df.fold == k], rr[rr.fold == k]
                ca = 100 * dk.correct.mean()
                assert abs(ca - float(rs[rs.fold.astype(str) == str(k)].chunk_acc.iloc[0])) < 1e-9
                fa.append(ca)
                summ.append({"dataset": ds, "method": "CNN", "protocol": "ND", "variant_or_seed": seed, "fold": str(k),
                             "clip_acc": ca, "macro_f1": macro_f1(dk.true_raga, dk.pred_raga),
                             "vote_acc": 100 * rk.correct.mean(), "n_test": len(dk), "n_vote_groups": len(rk),
                             "source": "reference_results/cnn (predictions copied)"})
            summ.append({"dataset": ds, "method": "CNN", "protocol": "ND", "variant_or_seed": seed, "fold": "pooled",
                         "clip_acc": 100 * df.correct.mean(), "macro_f1": macro_f1(df.true_raga, df.pred_raga),
                         "vote_acc": 100 * rr.correct.mean(), "n_test": len(df), "n_vote_groups": len(rr),
                         "fold_mean": float(np.mean(fa)), "fold_sd": float(np.std(fa, ddof=1)),
                         "source": "reference_results/cnn (predictions copied)"})

        # ---------------- leakage effects and paired tests
        acc = lambda m, p, v: next(r["clip_acc"] for r in summ if (r["dataset"], r["method"], r["protocol"],
                                                                  str(r["variant_or_seed"]), r["fold"]) == (ds, m, p, str(v), "pooled"))
        T = pt[pt.dataset == ds]
        for v in ("MKL", "MB"):
            for pa in ("TC", "TL"):
                row = {"dataset": ds, "method": "TDMS", "variant_or_seed": v, "comparison": f"{pa} - TD",
                       "acc_cliprandom": acc("TDMS", pa, v), "acc_recdisjoint": acc("TDMS", "TD", v)}
                row["diff_points"] = row["acc_cliprandom"] - row["acc_recdisjoint"]
                if pa == "TC":
                    row.update(paired(T[(T.protocol == "TC") & (T.variant == v)], T[(T.protocol == "TD") & (T.variant == v)],
                                      f"{ds} TDMS {v}"))
                eff.append(row)
        N = pn[pn.dataset == ds]
        R = ref_ch[(ref_ch.dataset == ds) & (ref_ch.protocol == "D")]
        R = R.assign(correct=(R.true_raga == R.pred_raga).astype(int))
        for seed in sorted(N.seed.unique()):
            row = {"dataset": ds, "method": "CNN", "variant_or_seed": int(seed), "comparison": "NC - ND",
                   "acc_cliprandom": acc("CNN", "NC", seed), "acc_recdisjoint": acc("CNN", "ND", seed)}
            row["diff_points"] = row["acc_cliprandom"] - row["acc_recdisjoint"]
            if not (R.seed == seed).any():
                sys.exit(f"no ND predictions for {ds} seed {seed}")
            row.update(paired(N[N.seed == seed], R[R.seed == seed], f"{ds} CNN seed {seed}"))
            eff.append(row)

        # ---------------- same-recording nearest neighbours (TL, TC)
        for (p, v), df in T[T.protocol.isin(["TL", "TC"])].groupby(["protocol", "variant"]):
            okd = df[df.tdms_ok == 1]
            sr = okd.nn_mbid == okd.mbid
            same.append({"dataset": ds, "protocol": p, "variant": v, "n_test": len(df), "n_with_tdms": len(okd),
                         "n_nn_same_recording": int(sr.sum()), "pct_nn_same_recording": 100 * sr.sum() / len(df),
                         "pct_nn_same_recording_of_tdms_clips": 100 * sr.mean(),
                         "clip_acc_nn_same_recording": 100 * okd[sr].correct.mean() if sr.any() else np.nan,
                         "n_nn_other_recording": int((~sr).sum()),
                         "clip_acc_nn_other_recording": 100 * okd[~sr].correct.mean() if (~sr).any() else np.nan})

        # ---------------- clip-level contamination (from the fold files; TDMS reference = clips with a TDMS)
        info = pd.read_csv(os.path.join(RES, "tdms_clip_info.csv"))
        info = info[info.dataset == ds]
        c = cf.merge(info[KEY + ["tdms_ok"]], on=KEY)
        assert len(c) == len(cf)
        for proto in ("TL", "TC", "TD", "NC", "ND"):
            flags, folds = [], []
            for mbid, g in c.groupby("mbid"):
                for r in g.itertuples():
                    others = g[g.chunk_index != r.chunk_index]
                    if proto in ("TL", "TC", "TD"):
                        others = others[others.tdms_ok == 1]
                    if proto == "TL":
                        hit, fold = len(others) > 0, "-"
                    elif proto == "TC":
                        hit, fold = (others.fold_clip != r.fold_clip).any(), r.fold_clip
                    elif proto == "TD":
                        hit, fold = (others.fold_recording != r.fold_recording).any(), r.fold_recording
                    elif proto == "NC":
                        train = ~others.fold_clip.isin([r.fold_clip, (r.fold_clip + 1) % 5])
                        hit, fold = bool(train.any()), r.fold_clip
                    else:
                        train = ~others.fold_recording.isin([r.fold_recording, (r.fold_recording + 1) % 5])
                        hit, fold = bool(train.any()), r.fold_recording
                    flags.append(bool(hit))
                    folds.append(fold)
            f = pd.DataFrame({"hit": flags, "fold": folds})
            method = "TDMS" if proto.startswith("T") else "CNN"
            setname = "reference set" if method == "TDMS" else "training folds"
            groups = [("pooled", f)] + ([(str(k), f[f.fold == k]) for k in range(5)] if proto != "TL" else [])
            for fold, g in groups:
                cont.append({"dataset": ds, "method": method, "protocol": proto, "fold": fold, "set": setname,
                             "n_test": len(g), "n_with_same_recording": int(g.hit.sum()),
                             "pct_with_same_recording": 100 * g.hit.mean()})

        # ---------------- reference values (copied, labelled)
        tr = read_csv(os.path.join(REF_RES, f"tdms_{ds}", "summary.csv"))
        t = next(r for r in tr if r["protocol"] == "D" and r["variant"] == "MKL" and r["fold"] == "pooled")
        refv.append({"dataset": ds, "quantity": "TDMS recording accuracy, protocol D, MKL, pooled",
                     "value": float(t["accuracy"]), "source": f"reference_results/tdms_{ds}/summary.csv"})
        rr = ref_rec[(ref_rec.dataset == ds) & (ref_rec.protocol == "D") & (ref_rec.seed == 42)]
        refv.append({"dataset": ds, "quantity": "CNN recording accuracy, protocol D, seed 42, pooled",
                     "value": 100 * rr.correct.mean(), "source": "reference_results/cnn/predictions_recordings.csv"})

    pd.DataFrame(summ).to_csv(os.path.join(RES, "summary.csv"), index=False)
    pd.DataFrame(eff).to_csv(os.path.join(RES, "leakage_effect.csv"), index=False)
    pd.DataFrame(cont).to_csv(os.path.join(RES, "contamination_clip.csv"), index=False)
    pd.DataFrame(same).to_csv(os.path.join(RES, "same_recording_nn.csv"), index=False)
    pd.DataFrame(refv).to_csv(os.path.join(RES, "reference_values.csv"), index=False)
    print(pd.DataFrame(eff).to_string())


if __name__ == "__main__":
    main()
