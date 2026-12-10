"""Step 3: 1-NN over clip TDMSs under protocols L and S, thaat and raga-within-thaat, MKL and MB.

Distances: tdms_common.kld_symm (MKL) and tdms_common.bhattacharya (MB), unchanged, computed for i<j and
mirrored as in reference_code/tdms/03_evaluate.py. NN ties: random choice with
np.random.default_rng(42), one generator per (protocol, task, variant) run, as in 03_evaluate.py.
Clips without a TDMS: never in a reference set; as test clips they are counted as incorrect (pred "NA").
Writes predictions_clips.csv, predictions_songs.csv, summary.csv, confusion_thaat_{L,S}[_MB].csv,
leakage_L.csv, accuracy_excl_no_tdms.csv, binomial_test.csv, paired_vs_majumder.csv.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, f1_score

from common import CACHE, CFG, MAJ_PRED, RES
import tdms_common as T

NA = "NA"
VARIANTS = ("MKL", "MB")

idx = pd.read_csv(os.path.join(RES, "clips_index.csv"))
n = len(idx)
KEYS = [f"{s}__clip{c}" for s, c in zip(idx.song_id, idx.clip_id)]
OK = idx.tdms_ok.values.astype(bool)
_F = None


def _load():
    global _F
    if _F is None:
        z = np.load(os.path.join(RES, "tdms_clips.npz"))
        _F = [z[k] if ok else None for k, ok in zip(KEYS, OK)]
    return _F


def _rows(args):
    variant, i0, i1 = args
    F = _load()
    f = T.DISTANCES[variant]
    out = np.full((i1 - i0, n), np.inf)
    for ii in range(i0, i1):
        if not OK[ii]:
            continue
        for jj in range(ii + 1, n):
            if OK[jj]:
                out[ii - i0, jj] = f(F[ii], F[jj])
    return i0, out


def distance_matrix(variant):
    path = os.path.join(CACHE, f"dist_{variant}.npy")
    if os.path.exists(path):
        D = np.load(path)
        if D.shape == (n, n):
            return D
    D = np.full((n, n), np.inf)
    chunks = [(variant, a, min(a + 24, n)) for a in range(0, n, 24)]
    with ProcessPoolExecutor(12) as ex:
        for i0, block in ex.map(_rows, chunks):
            D[i0:i0 + block.shape[0]] = block
    iu = np.triu_indices(n, 1)
    D[(iu[1], iu[0])] = D[iu]          # mirror (D[jj, ii] = D[ii, jj])
    np.fill_diagonal(D, np.inf)
    os.makedirs(CACHE, exist_ok=True)
    np.save(path, D)
    return D


def tasks():
    out = [("thaat", np.ones(n, bool), idx.thaat.values)]
    for th in sorted(idx.thaat.unique()):
        out.append((f"raga:{th}", (idx.thaat == th).values, idx.raga.values))
    return out


def run(protocol, task, pool, labels, variant, D):
    rng = np.random.default_rng(CFG["seed"])
    si = idx.song_index.values
    rows = []
    for i in np.flatnonzero(pool):
        fold = "x" if protocol == "L" else int(si[i])
        base = dict(protocol=protocol, fold=fold, task=task, variant=variant, song_id=idx.song_id[i],
                    clip_id=int(idx.clip_id[i]), true=labels[i])
        if protocol == "L":
            ref = pool.copy()
            ref[i] = False
        else:
            ref = pool & (si != si[i])
        ref &= OK
        if not OK[i]:
            rows.append({**base, "pred": NA, "nn_song_id": "", "nn_clip_id": "", "nn_distance": np.nan,
                         "correct": 0, "n_tied_at_min": 0})
            continue
        ref_idx = np.flatnonzero(ref)
        d = D[i, ref_idx]
        best = d.min()
        assert np.isfinite(best), (protocol, task, variant, i)
        cands = ref_idx[d == best]
        j = int(cands[0]) if len(cands) == 1 else int(rng.choice(cands))
        rows.append({**base, "pred": labels[j], "nn_song_id": idx.song_id[j], "nn_clip_id": int(idx.clip_id[j]),
                     "nn_distance": float(D[i, j]), "correct": int(labels[j] == labels[i]),
                     "n_tied_at_min": int(len(cands))})
    return rows


def song_votes(df):
    """Majority vote over a song's clip predictions; ties -> class with the smallest mean NN distance."""
    out = []
    for (p, task, v, sid), g in df.groupby(["protocol", "task", "variant", "song_id"], sort=False):
        g2 = g[g.pred != NA]
        if len(g2) == 0:
            pred = NA
        else:
            votes = g2.pred.value_counts()
            tied = votes.index[votes == votes.max()].tolist()
            if len(tied) > 1:
                md = g2[g2.pred.isin(tied)].groupby("pred").nn_distance.mean()
                pred = md.idxmin()
            else:
                pred = tied[0]
        out.append({"protocol": p, "fold": g.fold.iloc[0], "task": task, "variant": v, "song_id": sid,
                    "true": g.true.iloc[0], "pred": pred, "correct": int(pred == g.true.iloc[0])})
    return pd.DataFrame(out)


def metrics(df):
    yt, yp = df.true.values, df.pred.values
    labs = sorted(set(yt) | (set(yp) - {NA}))
    return {"clip_acc": float(np.mean(yt == yp)),
            "macro_f1": float(f1_score(yt, yp, labels=labs, average="macro", zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(yt, yp))}


def majority_pred(task_pool, labels, k):
    """Most frequent class among the reference clips of fold k (ties: alphabetically first)."""
    ref = task_pool & (idx.song_index.values != k)
    vc = pd.Series(labels[ref]).value_counts()
    return sorted(vc.index[vc == vc.max()])[0]


def main():
    t0 = time.time()
    DIST = {v: distance_matrix(v) for v in VARIANTS}
    print(f"distances ready {time.time() - t0:.0f}s", flush=True)
    # MKL adds eps and must be finite. The ported bhattacharya() has no eps: two surfaces without a common
    # non-zero cell give -log(0) = +inf (maximal distance). Kept as is (DEVIATIONS.md); NaN is never allowed,
    # and run() asserts that every test clip's nearest neighbour is at a finite distance.
    dstat = []
    for v, D in DIST.items():
        sub = D[np.ix_(OK, OK)][~np.eye(OK.sum(), dtype=bool)]
        assert not np.any(np.isnan(sub)), v
        if v == "MKL":
            assert np.all(np.isfinite(sub)), v
        n_inf = int(np.isinf(sub).sum() // 2)
        dstat.append({"variant": v, "n_clips_with_tdms": int(OK.sum()), "n_pairs": int(sub.size // 2),
                      "n_pairs_inf": n_inf, "n_pairs_nan": 0,
                      "n_clips_with_any_inf": int(np.isinf(np.where(np.eye(OK.sum(), dtype=bool), 0,
                                                                     D[np.ix_(OK, OK)])).any(1).sum())})
    pd.DataFrame(dstat).to_csv(os.path.join(RES, "distance_stats.csv"), index=False)

    preds = pd.DataFrame([r for p in ("L", "S") for task, pool, lab in tasks() for v in VARIANTS
                          for r in run(p, task, pool, lab, v, DIST[v])])
    songs = song_votes(preds)
    preds.drop(columns="n_tied_at_min").to_csv(os.path.join(RES, "predictions_clips.csv"), index=False)
    songs.to_csv(os.path.join(RES, "predictions_songs.csv"), index=False)
    ties = preds.groupby(["protocol", "variant"]).agg(
        n_predictions=("n_tied_at_min", "size"),
        n_tied_nn=("n_tied_at_min", lambda s: int((s > 1).sum()))).reset_index()
    ties.to_csv(os.path.join(RES, "nn_ties.csv"), index=False)
    print("NN ties per protocol/variant:\n", ties.to_string(index=False))

    # ---------------- summary
    summ = []
    for task, pool, lab in tasks():
        n_classes = len(set(lab[pool]))
        chance = 1.0 / n_classes
        maj = {k: majority_pred(pool, lab, k) for k in range(5)}
        for p in ("L", "S"):
            for v in VARIANTS:
                d = preds[(preds.protocol == p) & (preds.task == task) & (preds.variant == v)]
                s = songs[(songs.protocol == p) & (songs.task == task) & (songs.variant == v)]
                groups = [("x", d, s)] if p == "L" else \
                    [(str(k), d[d.fold == k], s[s.fold == k]) for k in range(5)] + [("pooled", d, s)]
                fold_rows = []
                for fold, dk, sk in groups:
                    if p == "S":
                        mp = dk.fold.map(maj)
                        mb = float(np.mean(mp.values == dk.true.values))
                    else:
                        mb = np.nan
                    row = {"protocol": p, "fold": fold, "task": task, "variant": v, **metrics(dk),
                           "song_acc": float(sk.correct.mean()), "n_test": len(dk), "chance": chance,
                           "majority_baseline": mb}
                    summ.append(row)
                    if fold not in ("x", "pooled"):
                        fold_rows.append(row)
                if p == "S":
                    fr = pd.DataFrame(fold_rows)
                    cols = ["clip_acc", "macro_f1", "bal_acc", "song_acc", "majority_baseline"]
                    summ.append({"protocol": p, "fold": "mean", "task": task, "variant": v,
                                 **{c: float(fr[c].mean()) for c in cols}, "n_test": int(fr.n_test.sum()),
                                 "chance": chance})
                    summ.append({"protocol": p, "fold": "sd", "task": task, "variant": v,
                                 **{c: float(fr[c].std(ddof=1)) for c in cols}, "n_test": int(fr.n_test.sum()),
                                 "chance": chance})
    summary = pd.DataFrame(summ)
    # raga mean over the 10 thaats: per fold, then mean and sd over folds (as the Majumder Table 2)
    rg = summary[summary.task.str.startswith("raga:") & (summary.protocol == "S")]
    cols = ["clip_acc", "macro_f1", "bal_acc", "song_acc", "majority_baseline", "chance"]
    for v in VARIANTS:
        per = rg[(rg.variant == v) & rg.fold.isin([str(k) for k in range(5)])].groupby("fold")[cols].mean()
        for fold, r in per.iterrows():
            summary.loc[len(summary)] = {"protocol": "S", "fold": fold, "task": "raga:mean_over_thaats",
                                         "variant": v, **r.to_dict(), "n_test": np.nan}
        summary.loc[len(summary)] = {"protocol": "S", "fold": "mean", "task": "raga:mean_over_thaats",
                                     "variant": v, **per.mean().to_dict(), "n_test": np.nan}
        summary.loc[len(summary)] = {"protocol": "S", "fold": "sd", "task": "raga:mean_over_thaats",
                                     "variant": v, **per.std(ddof=1).to_dict(), "n_test": np.nan}
    summary = summary[["protocol", "fold", "task", "variant", "clip_acc", "macro_f1", "bal_acc", "song_acc",
                       "n_test", "chance", "majority_baseline"]]
    summary.to_csv(os.path.join(RES, "summary.csv"), index=False)

    # ---------------- confusion matrices (pooled, thaat)
    thaats = sorted(idx.thaat.unique())
    for p in ("L", "S"):
        for v in VARIANTS:
            d = preds[(preds.protocol == p) & (preds.task == "thaat") & (preds.variant == v)]
            cm = pd.crosstab(pd.Categorical(d.true, thaats), pd.Categorical(d.pred, thaats + [NA]),
                             dropna=False)
            cm.index.name, cm.columns.name = "true \\ pred", None
            if cm[NA].sum() == 0:
                cm = cm.drop(columns=NA)
            cm.to_csv(os.path.join(RES, f"confusion_thaat_{p}{'' if v == 'MKL' else '_MB'}.csv"))

    # ---------------- leakage within L
    lk = []
    L = preds[(preds.protocol == "L") & (preds.pred != NA)]
    for v in VARIANTS:
        for name, d in (("thaat", L[(L.variant == v) & (L.task == "thaat")]),
                        ("raga (pooled over thaats)", L[(L.variant == v) & L.task.str.startswith("raga:")])):
            same = d.nn_song_id == d.song_id
            lk.append({"variant": v, "task": name, "n_test_with_tdms": len(d), "n_nn_same_song": int(same.sum()),
                       "pct_nn_same_song": 100.0 * same.mean(),
                       "clip_acc_when_nn_same_song": float(d[same].correct.mean()) if same.any() else np.nan,
                       "clip_acc_when_nn_other_song": float(d[~same].correct.mean()) if (~same).any() else np.nan})
    pd.DataFrame(lk).to_csv(os.path.join(RES, "leakage_L.csv"), index=False)

    # ---------------- accuracy without clips lacking a TDMS (secondary)
    ex = []
    for p in ("L", "S"):
        for v in VARIANTS:
            for name, sel in (("thaat", preds.task == "thaat"), ("raga (pooled over thaats)",
                                                                  preds.task.str.startswith("raga:"))):
                d = preds[(preds.protocol == p) & (preds.variant == v) & sel]
                d2 = d[d.pred != NA]
                ex.append({"protocol": p, "variant": v, "task": name, "n_test": len(d), "n_no_tdms": len(d) - len(d2),
                           "clip_acc_all": float(d.correct.mean()), "clip_acc_excl_no_tdms": float(d2.correct.mean())})
    pd.DataFrame(ex).to_csv(os.path.join(RES, "accuracy_excl_no_tdms.csv"), index=False)

    # ---------------- exact binomial test, S thaat pooled vs uniform chance
    bt = []
    for v in VARIANTS:
        d = preds[(preds.protocol == "S") & (preds.task == "thaat") & (preds.variant == v)]
        k, m = int(d.correct.sum()), len(d)
        res = binomtest(k, m, 0.1, alternative="greater")
        bt.append({"variant": v, "n_correct": k, "n_test": m, "clip_acc": k / m, "p0": 0.1,
                   "alternative": "greater", "p_value": float(res.pvalue),
                   "test": "scipy.stats.binomtest (exact)"})
    pd.DataFrame(bt).to_csv(os.path.join(RES, "binomial_test.csv"), index=False)

    # ---------------- paired comparison with Majumder S4
    mj = pd.read_csv(MAJ_PRED, dtype={"fold": str})
    mj = mj[mj.protocol == "S4"].rename(columns={"model": "task", "correct": "maj_correct", "pred": "maj_pred",
                                                 "true": "maj_true"})
    mj["fold"] = mj.fold.astype(int)
    S = preds[preds.protocol == "S"].copy()
    S["fold"] = S.fold.astype(int)
    pr = []
    for v in VARIANTS:
        Sv = S[S.variant == v]
        j = Sv.merge(mj[["fold", "task", "song_id", "clip_id", "maj_true", "maj_pred", "maj_correct"]],
                     on=["song_id", "clip_id", "fold", "task"], how="outer", indicator=True)
        assert (j[j._merge == "both"].true == j[j._merge == "both"].maj_true).all(), "label mismatch"
        groups = [(t, j[j.task == t]) for t in ["thaat"] + [f"raga:{th}" for th in thaats]]
        groups.append(("raga (pooled over thaats)", j[j.task.str.startswith("raga:")]))
        for name, g in groups:
            b_ = g[g._merge == "both"]
            x, y = b_.correct.astype(int), b_.maj_correct.astype(int)
            b = int(((x == 1) & (y == 0)).sum())
            c = int(((x == 0) & (y == 1)).sum())
            pval = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c > 0 else 1.0
            pr.append({"variant": v, "task": name, "n_common": len(b_),
                       "n_unmatched_tdms": int((g._merge == "left_only").sum()),
                       "n_unmatched_majumder": int((g._merge == "right_only").sum()),
                       "tdms_acc": float(x.mean()), "majumder_acc": float(y.mean()),
                       "n_both_correct": int(((x == 1) & (y == 1)).sum()),
                       "n_both_wrong": int(((x == 0) & (y == 0)).sum()),
                       "b_tdms_correct_majumder_wrong": b, "c_tdms_wrong_majumder_correct": c,
                       "p_value": float(pval), "test": "exact McNemar: binomtest(min(b,c), b+c, 0.5), two-sided"})
    pd.DataFrame(pr).to_csv(os.path.join(RES, "paired_vs_majumder.csv"), index=False)

    print(summary[summary.fold.isin(["x", "pooled", "mean"]) & (summary.task == "thaat")].to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
