"""Collect run_armA.py outputs into the result CSVs and compute the
paired statistics. Reads only files written by our code plus
reference_results/ (TDMS) and reference_folds/.

Writes to results/: predictions_recordings.csv, predictions_chunks.csv,
training_log.csv, summary.csv, mcnemar.csv, paired_vs_tdms.csv,
drops.csv, contamination_copied.csv, seeds_summary.csv

Usage: python aggregate.py
"""
import csv
import glob
import json
import os

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS = os.environ.get("ARMA_RUNS", os.path.join(ROOT, "work", "runs"))  # override only for smoke tests
RES = os.environ.get("ARMA_RES", os.path.join(ROOT, "results"))
REF = os.path.join(ROOT, "reference_results")
PRIMARY_SEED = 42
PROTOCOLS = ("D", "E", "F")


def write_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def macro_f1(y_true, y_pred):
    # as 03_train.evaluate: averaged over the ragas present in y_true
    return 100 * f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true), zero_division=0)


def mcnemar(a, b):
    """a, b: dict mbid -> 0/1 correctness. b_ = a right & b wrong, c_ = a wrong & b right."""
    assert set(a) == set(b)
    bb = sum(a[m] and not b[m] for m in a)
    cc = sum(b[m] and not a[m] for m in a)
    p = binomtest(bb, bb + cc, 0.5, alternative="two-sided").pvalue if bb + cc else 1.0
    return bb, cc, p


def main():
    labels_of = {}
    for ds in ("hmd", "cmd"):
        for r in read_csv(os.path.join(ROOT, "reference_folds", f"folds_{ds}.csv")):
            labels_of[(ds, r["mbid"])] = r["raga_id"]

    rec_rows, chunk_rows, log_rows, summ_rows = [], [], [], []
    correct = {}  # (ds, protocol, seed) -> {mbid: 0/1}
    pooled = {}   # (ds, protocol, seed) -> pooled rec acc
    for run_dir in sorted(glob.glob(os.path.join(RUNS, "*", "*", "seed*"))):
        if not all(os.path.exists(os.path.join(run_dir, f"fold{k}_metrics.json")) for k in range(5)):
            print(f"SKIP incomplete run {run_dir}")
            continue
        with open(os.path.join(run_dir, "run_info.json"), encoding="utf-8") as f:
            info = json.load(f)
        ds, proto, seed = info["dataset"], info["protocol"], info["seed"]
        inv = {i: rid for rid, i in info["labels"].items()}
        folds = info["folds"]
        all_t, all_p, all_ct, all_cp, all_seen = [], [], [], [], []
        corr = {}
        fold_vals = []
        for k in range(5):
            train = {m for j in range(5) if j not in (k, (k + 1) % 5) for m in folds[j]}
            train_ragas = {labels_of[(ds, m)] for m in train}
            with open(os.path.join(run_dir, f"fold{k}_metrics.json")) as f:
                met = json.load(f)
            with open(os.path.join(run_dir, f"fold{k}_history.json")) as f:
                hist = json.load(f)
            for h in hist:
                log_rows.append([ds, proto, seed, k, h["epoch"], h["loss"], h["val_f1"], h["lr"]])
            nch = {}
            ct, cp = [], []
            for r in read_csv(os.path.join(run_dir, f"fold{k}_chunks.csv")):
                m = r["mbid"]
                nch[m] = nch.get(m, 0) + 1
                t, p = inv[int(r["true"])], inv[int(r["unit_pred"])]
                chunk_rows.append([ds, proto, seed, k, m, int(r["chunk_idx"]), t, p])
                ct.append(t)
                cp.append(p)
            yt, yp, seen = [], [], []
            for r in read_csv(os.path.join(run_dir, f"fold{k}_recordings.csv")):
                m = r["mbid"]
                t, p = inv[int(r["true"])], inv[int(r["pred"])]
                assert t == labels_of[(ds, m)]
                c = int(t == p)
                s = int(t in train_ragas)
                corr[m] = c
                rec_rows.append([ds, proto, seed, k, m, t, p, c, nch[m], s])
                yt.append(t)
                yp.append(p)
                seen.append(s)
            assert sorted(r[4] for r in rec_rows[-len(yt):]) == sorted(folds[k])  # fold k fully tested
            yt_a, yp_a, seen_a = np.array(yt), np.array(yp), np.array(seen, bool)
            acc = 100 * np.mean(yt_a == yp_a)
            acc_seen = 100 * np.mean(yt_a[seen_a] == yp_a[seen_a]) if seen_a.any() else float("nan")
            fold_vals.append(acc)
            summ_rows.append([ds, proto, seed, k, acc, macro_f1(yt, yp),
                              100 * np.mean(np.array(ct) == np.array(cp)), len(yt),
                              met["best_epoch"], len(hist), int((~seen_a).sum()), acc_seen])
            all_t += yt
            all_p += yp
            all_ct += ct
            all_cp += cp
            all_seen += seen
        t_a, p_a, s_a = np.array(all_t), np.array(all_p), np.array(all_seen, bool)
        acc = 100 * np.mean(t_a == p_a)
        summ_rows.append([ds, proto, seed, "pooled", acc, macro_f1(all_t, all_p),
                          100 * np.mean(np.array(all_ct) == np.array(all_cp)), len(all_t), "", "",
                          int((~s_a).sum()), 100 * np.mean(t_a[s_a] == p_a[s_a])])
        assert set(corr) == {m for (d, m) in labels_of if d == ds}  # every recording tested once
        correct[(ds, proto, seed)] = corr
        pooled[(ds, proto, seed)] = (acc, float(np.mean(fold_vals)), float(np.std(fold_vals, ddof=1)))

    write_csv("predictions_recordings.csv", ["dataset", "protocol", "seed", "fold", "mbid", "true_raga",
              "pred_raga", "correct", "n_chunks", "raga_in_train"], rec_rows)
    write_csv("predictions_chunks.csv", ["dataset", "protocol", "seed", "fold", "mbid", "chunk_index",
              "true_raga", "pred_raga"], chunk_rows)
    write_csv("training_log.csv", ["dataset", "protocol", "seed", "fold", "epoch", "train_loss",
              "val_macro_f1", "lr"], log_rows)
    write_csv("summary.csv", ["dataset", "protocol", "seed", "fold", "rec_acc", "macro_f1", "chunk_acc",
              "n_test", "best_epoch", "epochs_run", "n_unseen_raga", "rec_acc_seen"], summ_rows)

    # within-CNN McNemar, primary seed
    mc_rows = []
    for ds in ("hmd", "cmd"):
        for other in ("E", "F"):
            a, b = correct.get((ds, "D", PRIMARY_SEED)), correct.get((ds, other, PRIMARY_SEED))
            if a and b:
                bb, cc, p = mcnemar(a, b)
                mc_rows.append([ds, PRIMARY_SEED, f"D vs {other}", len(a), bb, cc, p])
    write_csv("mcnemar.csv", ["dataset", "seed", "comparison", "n", "b_first_only_correct",
              "c_second_only_correct", "p_exact_two_sided"], mc_rows)

    # paired vs TDMS (MKL), primary seed
    pv_rows, tdms_acc = [], {}
    for ds in ("hmd", "cmd"):
        for r in read_csv(os.path.join(REF, f"tdms_{ds}", "summary.csv")):
            if r["variant"] == "MKL" and r["fold"] == "pooled" and r["protocol"] in PROTOCOLS:
                tdms_acc[(ds, r["protocol"])] = float(r["accuracy"])
        tdms = {}
        for r in read_csv(os.path.join(REF, f"tdms_{ds}", "predictions.csv")):
            if r["variant"] == "MKL" and r["protocol"] in PROTOCOLS:
                tdms.setdefault(r["protocol"], {})[r["mbid"]] = int(r["correct"])
        for proto in PROTOCOLS:
            cnn = correct.get((ds, proto, PRIMARY_SEED))
            if not cnn:
                continue
            t = tdms[proto]
            if set(cnn) != set(t):
                raise SystemExit(f"{ds} {proto}: CNN and TDMS recordings differ (stop and check)")
            bb, cc, p = mcnemar(cnn, t)
            pv_rows.append([ds, proto, PRIMARY_SEED, len(cnn), 100 * np.mean(list(cnn.values())),
                            100 * np.mean(list(t.values())), bb, cc, p])
    write_csv("paired_vs_tdms.csv", ["dataset", "protocol", "seed", "n", "cnn_rec_acc",
              "tdms_mkl_rec_acc_from_predictions", "b_cnn_only_correct", "c_tdms_only_correct",
              "p_exact_two_sided"], pv_rows)

    # drops (points); TDMS values copied from reference_results/tdms_<ds>/summary.csv
    dr_rows = []
    for ds in ("hmd", "cmd"):
        for seed in sorted({s for (d, _, s) in pooled if d == ds}):
            if all((ds, p, seed) in pooled for p in PROTOCOLS):
                d, e, f = (pooled[(ds, p, seed)][0] for p in PROTOCOLS)
                dr_rows.append([ds, seed, "CNN", d - e, d - f])
        if all((ds, p) in tdms_acc for p in PROTOCOLS):
            d, e, f = (tdms_acc[(ds, p)] for p in PROTOCOLS)
            dr_rows.append([ds, "", "TDMS MKL (copied from reference_results summary.csv)", d - e, d - f])
    write_csv("drops.csv", ["dataset", "seed", "model", "drop_D_minus_E", "drop_D_minus_F"], dr_rows)

    # contamination: copied verbatim (D/E/F rows) from TDMS
    co_rows = []
    for ds in ("hmd", "cmd"):
        for r in read_csv(os.path.join(REF, f"tdms_{ds}", "contamination.csv")):
            if r["protocol"] in PROTOCOLS:
                co_rows.append([ds] + list(r.values()) + [f"copied from reference_results/tdms_{ds}/contamination.csv"])
    write_csv("contamination_copied.csv", ["dataset", "protocol", "fold", "n_test", "n_same_album",
              "pct_same_album", "n_same_artist", "pct_same_artist", "source"], co_rows)

    # extra seeds (HMD): mean +/- sd over seeds of pooled accuracy and drops
    sd_rows = []
    seeds = sorted({s for (d, p, s) in pooled if d == "hmd" and all(("hmd", q, s) in pooled for q in PROTOCOLS)})
    if len(seeds) > 1:
        for proto in PROTOCOLS:
            v = np.array([pooled[("hmd", proto, s)][0] for s in seeds])
            sd_rows.append(["hmd", f"pooled rec_acc {proto}", " ".join(map(str, seeds)), v.mean(), v.std(ddof=1)])
        for other in ("E", "F"):
            v = np.array([pooled[("hmd", "D", s)][0] - pooled[("hmd", other, s)][0] for s in seeds])
            sd_rows.append(["hmd", f"drop D-{other}", " ".join(map(str, seeds)), v.mean(), v.std(ddof=1)])
    write_csv("seeds_summary.csv", ["dataset", "quantity", "seeds", "mean", "sd"], sd_rows)
    print(f"runs aggregated: {sorted(pooled)}")


if __name__ == "__main__":
    main()
