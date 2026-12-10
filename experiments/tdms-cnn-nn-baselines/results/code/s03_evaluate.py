"""Step 3: predictions, metrics, selection of k and of (alpha, sigma), reproduction check.

Classifiers (each with MKL and MB, for every surface setting, protocol and reference set):
  clip-kNN : the k nearest reference clips, majority vote; a tie between ragas goes to the tied raga whose
             nearest member comes first in the sorted neighbour list. k = 1 is the existing clip 1-NN.
  rec-kNN  : the same with the whole-recording surfaces of the reference recordings as references.
  clip-mean: nearest raga mean of the reference clip surfaces.
  rec-mean : nearest raga mean of the reference whole-recording surfaces.
  (a tie between raga means, which did not occur in practice if n_mean_ties = 0, goes to the lower raga index)
Clips without a TDMS get no prediction and count as incorrect (as in the existing baseline).

Selection (validation only; test results are never used):
  k: per dataset x setting x distance x protocol x family, on pooled validation clip accuracy (each clip
     of fold f predicted with the reference set 'val', i.e. the three training folds of test fold (f-1)%5);
     ties go to the smaller k. Specified grid k in {1, 3, 5, 7, 9, 15, 25}; the 'extended k' variants choose
     from {1, ..., 25, 35, 50, 75, 100}.
  (alpha, sigma): per dataset x distance x variant, on pooled protocol-D validation clip accuracy (at the
     protocol-D validation k for the k-NN variants); ties go to the default (0.75, 2), then grid order.
     The chosen setting is used for D, E and F; k is then chosen per protocol as above.
  best variant per dataset x protocol: the highest pooled validation clip accuracy over all variants and
     both distances ('best (validation)'); the highest test accuracy is also reported ('best (test)',
     an optimistic upper bound for the baselines).

Reproduction check: the default-setting clip-kNN k = 1 test predictions must equal the existing 1-NN
predictions (experiments/tdms-cnn-pilot/results/predictions_tdms.csv: pred, nn_mbid, nn_chunk_index, correct) for every
clip, dataset, protocol and distance, and the pooled and per-fold clip accuracy, macro-F1 and vote accuracy
must equal experiments/tdms-cnn-pilot/results/summary.csv (|diff| <= 1e-9). Otherwise the script stops.

Writes, in work/: eval_all_configs.csv, eval_per_fold.csv, variants_summary.csv, variants_per_fold.csv,
best_variants.csv, predictions_variants.csv.gz, eval_correct_<ds>.npz (per-clip correctness of every
variant row), reproduction_check.txt, s03_timing.json.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ALPHAS, BIG, DATASETS, DEFAULT, DISTANCES, K_GRID, K_GRID_EXT, PILOT_RES, PROTOCOL_COL,  # noqa: E402
                    PROTOCOLS, REFSETS, SIGMAS, WORK, clip_table, label_map, rec_table, setting_tag)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

FAMILIES = ("clip-kNN", "rec-kNN", "clip-mean", "rec-mean")
GRID = [DEFAULT] + [(a, s) for a in ALPHAS for s in SIGMAS if (a, s) != DEFAULT]
# table rows: (variant name, family, k rule, tuned)
VARIANTS = [
    ("clip 1-NN (existing)", "clip-kNN", "1", False),
    ("clip k-NN", "clip-kNN", "val", False),
    ("clip-to-recording 1-NN", "rec-kNN", "1", False),
    ("clip-to-recording k-NN", "rec-kNN", "val", False),
    ("nearest mean of clips", "clip-mean", "-", False),
    ("nearest mean of recordings", "rec-mean", "-", False),
    ("clip 1-NN, tuned", "clip-kNN", "1", True),
    ("clip k-NN, tuned", "clip-kNN", "val", True),
    ("clip-to-recording 1-NN, tuned", "rec-kNN", "1", True),
    ("clip-to-recording k-NN, tuned", "rec-kNN", "val", True),
    ("nearest mean of clips, tuned", "clip-mean", "-", True),
    ("nearest mean of recordings, tuned", "rec-mean", "-", True),
    ("clip k-NN, extended k", "clip-kNN", "val-ext", False),
    ("clip-to-recording k-NN, extended k", "rec-kNN", "val-ext", False),
    ("clip k-NN, extended k, tuned", "clip-kNN", "val-ext", True),
    ("clip-to-recording k-NN, extended k, tuned", "rec-kNN", "val-ext", True),
]


def knn_vote(L, D, k, C):
    """L, D (n, >=k) labels and distances sorted by distance. Returns pred, score (distance of the
    nearest neighbour of the predicted raga) and whether the vote was tied."""
    L, D = L[:, :k], D[:, :k]
    n = len(L)
    rows = np.arange(n)
    cnt = np.bincount((rows[:, None] * C + L).ravel(), minlength=n * C).reshape(n, C)
    mx = cnt.max(axis=1)
    tied = cnt == mx[:, None]
    flag = tied[rows[:, None], L]
    first = np.argmax(flag, axis=1)
    return L[rows, first], D[rows, first], tied.sum(axis=1) > 1


def macro_f1(true, pred):
    return 100 * f1_score(true, pred, average="macro", labels=np.unique(true), zero_division=0)


def vote_records(rec_of_clip, pred, score, n_rec, C, true_rec):
    """Majority vote over each recording's clips with a prediction (pred >= 0); tie: smallest mean score.
    Recordings without a voting clip count as incorrect. Returns per-recording prediction (-1 = none)."""
    v = pred >= 0
    r, p, s = rec_of_clip[v], pred[v], score[v]
    cnt = np.bincount(r * C + p, minlength=n_rec * C).reshape(n_rec, C)
    ssum = np.bincount(r * C + p, weights=s, minlength=n_rec * C).reshape(n_rec, C)
    mx = cnt.max(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt == mx[:, None], ssum / np.maximum(cnt, 1), np.inf)
    out = np.argmin(mean, axis=1)
    out[mx == 0] = -1
    return out


def main():
    t_start = time.time()
    all_rows, fold_rows, pred_store = [], [], {}
    meta = {}
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        rt = rec_table(ds)
        lab, ragas = label_map(ct)
        C = len(ragas)
        N = len(ct)
        y_all = ct.raga_id.map(lab).values
        rec_index = {m: j for j, m in enumerate(rt.mbid)}
        rec_of_clip = ct.mbid.map(rec_index).values
        yr = rt.raga_id.map(lab).values
        assert np.array_equal(yr[rec_of_clip], y_all)
        folds = {p: ct[PROTOCOL_COL[p]].values.astype(int) for p in PROTOCOLS}
        Fr = {p: rt[PROTOCOL_COL[p]].values.astype(int) for p in PROTOCOLS}
        meta[ds] = dict(ct=ct, ok=ok, C=C, N=N, y=y_all, rec_of_clip=rec_of_clip, yr=yr, folds=folds,
                        ragas=ragas, rt=rt)
        for alpha, sigma in GRID:
            tag = setting_tag(alpha, sigma)
            path = os.path.join(WORK, f"nb_{ds}_{tag}.npz")
            if not os.path.exists(path):
                print(f"missing {path}; run s02 first", flush=True)
                continue
            Z = np.load(path)
            assert np.array_equal(Z["ok"], ok)
            yok = Z["y"]
            assert np.array_equal(yok, y_all[ok])
            for dist in DISTANCES:
                nn_idx, nn_d = Z[f"nn_idx_{dist}"], Z[f"nn_dist_{dist}"]
                recd = Z[f"rec_{dist}"]
                for pi, p in enumerate(PROTOCOLS):
                    fq = folds[p][ok]
                    for ri, r in enumerate(REFSETS):
                        # clip-to-recording neighbour lists for this protocol / reference set
                        excl_val = (fq - 1) % 5
                        mask = Fr[p][None, :] != fq[:, None]
                        if r == "val":
                            mask &= Fr[p][None, :] != excl_val[:, None]
                        Dm = np.where(mask, recd, np.inf)
                        order = np.lexsort((np.broadcast_to(np.arange(Dm.shape[1]), Dm.shape), Dm), axis=1)
                        order = order[:, :max(K_GRID_EXT)]
                        rd = np.take_along_axis(Dm, order, axis=1)
                        assert np.all(np.isfinite(rd))
                        cand = []
                        Lc = yok[nn_idx[:, pi, ri]]
                        Dc = nn_d[:, pi, ri]
                        Lr = yr[order]
                        for k in K_GRID_EXT:
                            pr, sc, tie = knn_vote(Lc, Dc, k, C)
                            cand.append(("clip-kNN", k, pr, sc, int(tie.sum()), nn_idx[:, pi, ri, 0]))
                            pr, sc, tie = knn_vote(Lr, rd, k, C)
                            cand.append(("rec-kNN", k, pr, sc, int(tie.sum()), order[:, 0]))
                        for fam, key in (("clip-mean", "cm"), ("rec-mean", "rm")):
                            Dmn = Z[f"{key}_{dist}"][:, pi, ri]
                            srt = np.sort(Dmn, axis=1)
                            pr = np.argmin(Dmn, axis=1)
                            cand.append((fam, 0, pr, srt[:, 0], int((srt[:, 0] == srt[:, 1]).sum()), None))
                        for fam, k, pr, sc, n_tie, nn1 in cand:
                            pred = np.full(N, -1)
                            pred[ok] = pr
                            score = np.full(N, np.nan)
                            score[ok] = sc
                            corr = (pred == y_all).astype(int)
                            base = dict(dataset=ds, alpha=alpha, sigma=sigma, setting=tag, distance=dist,
                                        protocol=p, refset=r, family=fam, k=k)
                            row = dict(base, clip_acc=100 * corr.mean(),
                                       clip_acc_with_tdms=100 * corr[ok].mean(),
                                       n_clips=N, n_no_tdms=N - len(ok), n_vote_ties=n_tie,
                                       n_inf_dist_used=int((sc == BIG).sum()))
                            if r == "test":
                                row["macro_f1"] = macro_f1(y_all, pred)
                                vr = vote_records(rec_of_clip, pred, score, len(rt), C, yr)
                                row["vote_acc"] = 100 * (vr == yr).mean()
                                for f in range(5):
                                    m = folds[p] == f
                                    mr = Fr[p] == f
                                    fold_rows.append(dict(base, fold=f, clip_acc=100 * corr[m].mean(),
                                                          macro_f1=macro_f1(y_all[m], pred[m]),
                                                          vote_acc=100 * (vr[mr] == yr[mr]).mean(),
                                                          n_clips=int(m.sum()), n_recordings=int(mr.sum())))
                                pred_store[(ds, tag, dist, p, fam, k)] = (pred, score, nn1)
                            all_rows.append(row)
            print(f"{ds} {tag} evaluated ({time.time() - t_start:.0f}s)", flush=True)
    A = pd.DataFrame(all_rows)
    Fo = pd.DataFrame(fold_rows)
    A.to_csv(os.path.join(WORK, "eval_all_configs.csv"), index=False)
    Fo.to_csv(os.path.join(WORK, "eval_per_fold.csv"), index=False)

    # ---------------- reproduction check of the existing clip 1-NN
    check_reproduction(A, Fo, pred_store, meta)

    # ---------------- selection
    key = ["dataset", "setting", "distance", "protocol", "family"]
    val = A[A.refset == "val"].set_index(key + ["k"]).clip_acc.sort_index()
    test = A[A.refset == "test"].set_index(key + ["k"]).sort_index()
    have = set(A.setting)
    grid = [g for g in GRID if setting_tag(*g) in have]

    def pick_k(ds, tag, dist, p, fam, rule):
        if rule == "1":
            return 1
        if rule == "-":
            return 0
        s = val.loc[(ds, tag, dist, p, fam)]
        if rule == "val":
            s = s[s.index.isin(K_GRID)]
        return int(s.index[s.values == s.values.max()].min())

    summ, fsum = [], []
    for ds in DATASETS:
        for name, fam, rule, tuned in VARIANTS:
            for dist in DISTANCES:
                if tuned:
                    sc = []
                    for g in grid:
                        tag = setting_tag(*g)
                        k = pick_k(ds, tag, dist, "D", fam, rule)
                        sc.append((val.loc[(ds, tag, dist, "D", fam, k)], g))
                    best = max(s for s, _ in sc)
                    g_sel = [g for s, g in sc if s == best][0]  # grid starts with the default
                else:
                    g_sel = DEFAULT
                tag = setting_tag(*g_sel)
                for p in PROTOCOLS:
                    k = pick_k(ds, tag, dist, p, fam, rule)
                    t = test.loc[(ds, tag, dist, p, fam, k)]
                    fd = Fo[(Fo.dataset == ds) & (Fo.setting == tag) & (Fo.distance == dist) & (Fo.protocol == p)
                            & (Fo.family == fam) & (Fo.k == k)].sort_values("fold")
                    summ.append(dict(dataset=ds, protocol=p, variant=name, family=fam, distance=dist,
                                     tuned=tuned, alpha=g_sel[0], sigma=g_sel[1], k=k,
                                     val_clip_acc=val.loc[(ds, tag, dist, p, fam, k)],
                                     clip_acc=t.clip_acc, clip_acc_with_tdms=t.clip_acc_with_tdms,
                                     macro_f1=t.macro_f1, vote_acc=t.vote_acc,
                                     fold_mean=fd.clip_acc.mean(), fold_sd=fd.clip_acc.std(ddof=1),
                                     n_clips=t.n_clips, n_vote_ties=t.n_vote_ties,
                                     n_inf_dist_used=t.n_inf_dist_used))
                    for _, r in fd.iterrows():
                        fsum.append(dict(dataset=ds, protocol=p, variant=name, distance=dist, alpha=g_sel[0],
                                         sigma=g_sel[1], k=k, fold=int(r.fold), clip_acc=r.clip_acc,
                                         macro_f1=r.macro_f1, vote_acc=r.vote_acc, n_clips=r.n_clips,
                                         n_recordings=r.n_recordings))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(WORK, "variants_summary.csv"), index=False)
    for ds in DATASETS:
        corr = {}
        for _, s in S[S.dataset == ds].iterrows():
            tag = setting_tag(s.alpha, s.sigma)
            pred = pred_store[(ds, tag, s.distance, s.protocol, s.family, int(s.k))][0]
            corr[f"{tag}|{s.distance}|{s.protocol}|{s.family}|{int(s.k)}"] = (pred == meta[ds]["y"]).astype(np.int8)
        np.savez(os.path.join(WORK, f"eval_correct_{ds}.npz"), **corr)
    pd.DataFrame(fsum).to_csv(os.path.join(WORK, "variants_per_fold.csv"), index=False)

    best = []
    for (ds, p), g in S.groupby(["dataset", "protocol"], sort=False):
        bv = g.loc[g.val_clip_acc.idxmax()]
        bt = g.loc[g.clip_acc.idxmax()]
        for sel, b in (("best (validation)", bv), ("best (test)", bt)):
            best.append(dict(dataset=ds, protocol=p, selection=sel, variant=b.variant, distance=b.distance,
                             alpha=b.alpha, sigma=b.sigma, k=b.k, family=b.family, val_clip_acc=b.val_clip_acc,
                             clip_acc=b.clip_acc, macro_f1=b.macro_f1, vote_acc=b.vote_acc))
    B = pd.DataFrame(best)
    B.to_csv(os.path.join(WORK, "best_variants.csv"), index=False)

    # ---------------- per-clip predictions of the existing 1-NN and of the best variants
    prow = []
    for _, b in B.iterrows():
        prow.append((b.dataset, b.protocol, b.selection, b.variant, b.distance, b.alpha, b.sigma, b.family, b.k))
    for ds in DATASETS:
        for p in PROTOCOLS:
            for dist in DISTANCES:
                prow.append((ds, p, "existing", "clip 1-NN (existing)", dist, DEFAULT[0], DEFAULT[1], "clip-kNN", 1))
    out = []
    for ds, p, selname, name, dist, al, si, fam, k in prow:
        mt = meta[ds]
        pred, score, _ = pred_store[(ds, setting_tag(al, si), dist, p, fam, k)]
        ct = mt["ct"]
        rg = np.array(mt["ragas"] + ["<none>"])
        out.append(pd.DataFrame({"dataset": ds, "protocol": p, "selection": selname, "variant": name,
                                 "distance": dist, "alpha": al, "sigma": si, "k": k,
                                 "fold": mt["folds"][p], "mbid": ct.mbid.values, "chunk_index": ct.chunk_index.values,
                                 "true": ct.raga_id.values, "pred": rg[pred], "score": score,
                                 "correct": (pred == mt["y"]).astype(int), "tdms_ok": ct.tdms_ok.values}))
    pd.concat(out).to_csv(os.path.join(WORK, "predictions_variants.csv.gz"), index=False)
    json.dump({"s03_runtime_s": round(time.time() - t_start, 1), "settings_evaluated": sorted(have)},
              open(os.path.join(WORK, "s03_timing.json"), "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(S[["dataset", "protocol", "variant", "distance", "alpha", "sigma", "k", "val_clip_acc", "clip_acc",
                 "vote_acc"]].round(2).to_string())
        print(B.round(2).to_string())


def check_reproduction(A, Fo, pred_store, meta):
    pub = pd.read_csv(os.path.join(PILOT_RES, "predictions_tdms.csv"), keep_default_na=False,
                      na_values={"nn_distance": [""]})
    summ = pd.read_csv(os.path.join(PILOT_RES, "summary.csv"))
    summ = summ[summ.method == "TDMS 1-NN"]
    tag = setting_tag(*DEFAULT)
    lines = []
    ok_all = True
    for ds in DATASETS:
        mt = meta[ds]
        ct, ok = mt["ct"], mt["ok"]
        rg = np.array(mt["ragas"] + ["<none>"])
        for p in PROTOCOLS:
            for dist in DISTANCES:
                pred, _, nn1 = pred_store[(ds, tag, dist, p, "clip-kNN", 1)]
                mine = pd.DataFrame({"mbid": ct.mbid.values, "chunk_index": ct.chunk_index.values,
                                     "pred": rg[pred], "correct": (pred == mt["y"]).astype(int),
                                     "fold": mt["folds"][p]})
                mine["nn_mbid"] = ""
                mine["nn_chunk_index"] = -1
                mine.loc[ok, "nn_mbid"] = ct.mbid.values[ok[nn1]]
                mine.loc[ok, "nn_chunk_index"] = ct.chunk_index.values[ok[nn1]]
                b = pub[(pub.dataset == ds) & (pub.protocol == p) & (pub.variant == dist)]
                m = mine.merge(b, on=["mbid", "chunk_index"], how="outer", suffixes=("", "_pub"), indicator=True)
                assert (m._merge == "both").all() and len(m) == len(mine) == len(b)
                same = ((m.pred == m.pred_pub).all() and (m.correct == m.correct_pub).all()
                        and (m.nn_mbid == m.nn_mbid_pub.astype(str)).all()
                        and (m.nn_chunk_index.astype(int) == m.nn_chunk_index_pub.astype(int)).all()
                        and (m.fold == m.fold_pub.astype(int)).all())
                a = A[(A.dataset == ds) & (A.setting == tag) & (A.distance == dist) & (A.protocol == p)
                      & (A.refset == "test") & (A.family == "clip-kNN") & (A.k == 1)].iloc[0]
                s = summ[(summ.dataset == ds) & (summ.protocol == p) & (summ.variant_or_setting == dist)]
                sp = s[s.fold == "pooled"].iloc[0]
                diffs = [abs(a.clip_acc - sp.clip_acc), abs(a.macro_f1 - sp.macro_f1), abs(a.vote_acc - sp.vote_acc)]
                fo = Fo[(Fo.dataset == ds) & (Fo.setting == tag) & (Fo.distance == dist) & (Fo.protocol == p)
                        & (Fo.family == "clip-kNN") & (Fo.k == 1)]
                for f in range(5):
                    sf = s[s.fold == str(f)].iloc[0]
                    ff = fo[fo.fold == f].iloc[0]
                    diffs += [abs(ff.clip_acc - sf.clip_acc), abs(ff.macro_f1 - sf.macro_f1),
                              abs(ff.vote_acc - sf.vote_acc)]
                good = same and max(diffs) <= 1e-9
                ok_all &= good
                lines.append(f"{ds} {p} {dist}: {len(mine)} clips; identical pred/nn/correct/fold {same}; "
                             f"clip acc {a.clip_acc:.6f} vs existing {sp.clip_acc:.6f}; max |metric diff| "
                             f"(clip acc, macro-F1, vote acc; pooled and 5 folds) {max(diffs):.1e}")
                print(lines[-1], flush=True)
    lines.append("REPRODUCTION PASSED" if ok_all else "REPRODUCTION FAILED")
    with open(os.path.join(WORK, "reproduction_check.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if not ok_all:
        sys.exit("REPRODUCTION FAILED")
    print("REPRODUCTION PASSED", flush=True)


if __name__ == "__main__":
    main()
