"""Additional cluster-bootstrap intervals for the TDMS-CNN comparisons, from stored predictions (no training).

(a) Recording-clustered, rāga-stratified (same method as experiments/tdms-cnn-bootstrap/results/):
      clip k-NN (MB) - clip 1-NN (MB), linear softmax - clip k-NN (MB), TDMS-CNN - linear softmax,
      TDMS-CNN - clip k-NN (MB), TDMS-CNN - clip 1-NN (MB) (reproduction checks), and the same-model comparison
      linear softmax on the 2-D surface - linear softmax on the 1-D TDMS marginal,
      per dataset (HMD, CMD) and protocol (D, E, F).
(b) Artist-clustered (unit = lead artist, unstratified):
      TDMS-CNN - clip k-NN (MB), TDMS-CNN - clip 1-NN (MB) under D, E, F;
      cross-protocol drops D - F (and D - E) for the TDMS-CNN and TDMS 1-NN (MB), paired on the same clips,
      and the difference between the two drops on the same draws.

Inputs (read-only):
  experiments/tdms-cnn-nn-baselines/results/predictions_best_variants.csv.gz   clip 1-NN and clip k-NN predictions
  experiments/tdms-cnn-pilot/results, experiments/tdms-cnn-robustness/results, ...          via run_bootstrap.clip_table (TDMS-CNN, linear, TDMS 1-NN)
  experiments/tdms2016-reevaluation/results/folds_hmd.csv, experiments/tdms2016-carnatic-reevaluation/results/folds_cmd.csv   artist labels
Method code: experiments/tdms-cnn-bootstrap/results/code/bootstrap.py (bootstrap_accuracy), unchanged.
Outputs: experiments/tdms-cnn-bootstrap-extra/results/{recording_clustered.csv, artist_clustered.csv}
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # experiments/
sys.path.insert(0, os.path.join(EXP, "tdms-cnn-bootstrap", "results", "code"))
import bootstrap as bs  # noqa: E402
import run_bootstrap as rb  # noqa: E402

OUT = os.path.join(EXP, "tdms-cnn-bootstrap-extra", "results")
SEEDS = (42, 142, 242)
PROTOCOLS = ("D", "E", "F")
FOLDS = {"hmd": os.path.join(EXP, "tdms2016-reevaluation", "results", "folds_hmd.csv"),
         "cmd": os.path.join(EXP, "tdms2016-carnatic-reevaluation", "results", "folds_cmd.csv")}


def nn_table(ds):
    """clip_table plus 0/1 correctness of the stored clip 1-NN (MB) and validation-selected clip k-NN (MB)."""
    C = rb.clip_table(ds).copy()
    key = ["mbid", "chunk_index"]
    p = pd.read_csv(os.path.join(EXP, "tdms-cnn-nn-baselines", "results", "predictions_best_variants.csv.gz"),
                    keep_default_na=False, na_values=[""], dtype={"true": str, "pred": str})
    p = p[(p.dataset == ds) & (p.distance == "MB")]
    for name, sel in (("nn1", (p.variant == "clip 1-NN (existing)")),
                      ("knn", (p.variant == "clip k-NN") & (p.selection == "best (validation)"))):
        q = p[sel]
        for pr in PROTOCOLS:
            w = q[q.protocol == pr].set_index(key)
            assert not w.index.duplicated().any()
            w = w.reindex(pd.MultiIndex.from_frame(C[key]))
            assert not w.correct.isna().any(), f"unmatched clips {ds} {name} {pr}"
            assert (w["true"].values == C.raga.values).all(), "true label differs"
            C[f"{name}_{pr}"] = w.correct.values.astype(float)
    for pr in PROTOCOLS:  # the stored 1-NN here must equal the TDMS 1-NN MB used elsewhere
        assert (C[f"nn1_{pr}"].values == C[f"tdms_mb_{pr}"].values).all()
    f = pd.read_csv(FOLDS[ds])[["mbid", "artist_id"]]
    C = C.merge(f, on="mbid", how="left", validate="many_to_one")
    assert not C.artist_id.isna().any()
    C["all"] = "all"  # single stratum for the artist-clustered (unstratified) bootstrap
    return C


def seedmean(C, prefix, pr):
    return C[[f"{prefix}_{pr}_s{s}" for s in SEEDS]].mean(axis=1).values


def row(ds, level, pr, comparison, res, unit, stratified):
    return {"dataset": ds, "cluster": unit, "stratified_by_raga": stratified, "protocol": pr, "comparison": comparison,
            "level": level, "acc_a": res.get("acc_a", np.nan), "acc_b": res.get("acc_b", np.nan),
            "estimate": res["estimate"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"], "p_boot": res["p_boot"],
            "ci_excludes_zero": bool(res["ci_lo"] > 0 or res["ci_hi"] < 0), "n_units": res["n_units"],
            "n_clips": res["n_rows"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    rec_rows, art_rows = [], []
    for ds in ("hmd", "cmd"):
        C = nn_table(ds)
        for pr in PROTOCOLS:
            T = pd.DataFrame({"mbid": C.mbid, "raga": C.raga, "artist": C.artist_id, "all": C["all"],
                              "cnn": seedmean(C, "cnn_full", pr), "lin": seedmean(C, "lin", pr),
                              "knn": C[f"knn_{pr}"].values, "nn1": C[f"nn1_{pr}"].values,
                              "lin1d": seedmean(C, "oned_marg_linear", pr)})
            # (a) recording-clustered, stratified by raga
            for a, b, name in (("knn", "nn1", "clip k-NN MB - clip 1-NN MB"),
                               ("lin", "knn", "Linear softmax - clip k-NN MB"),
                               ("cnn", "lin", "TDMS-CNN - Linear softmax"),
                               ("cnn", "knn", "TDMS-CNN - clip k-NN MB"),
                               ("cnn", "nn1", "TDMS-CNN - clip 1-NN MB"),
                               ("lin", "lin1d", "Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal)")):
                res = bs.bootstrap_accuracy(T, "mbid", "raga", a, b)
                rec_rows.append(row(ds, "clip", pr, name, res, "recording", True))
            # (b) artist-clustered, unstratified
            for a, b, name in (("cnn", "knn", "TDMS-CNN - clip k-NN MB"),
                               ("cnn", "nn1", "TDMS-CNN - clip 1-NN MB"),
                               ("knn", "nn1", "clip k-NN MB - clip 1-NN MB"),
                               ("lin", "knn", "Linear softmax - clip k-NN MB"),
                               ("cnn", "lin", "TDMS-CNN - Linear softmax")):
                res = bs.bootstrap_accuracy(T, "artist", "all", a, b)
                art_rows.append(row(ds, "clip", pr, name, res, "artist", False))
        # (b) cross-protocol drops, artist-clustered, paired on the same clips and draws
        for q in ("E", "F"):
            T = pd.DataFrame({"artist": C.artist_id, "all": C["all"],
                              "cnnD": seedmean(C, "cnn_full", "D"), "cnnQ": seedmean(C, "cnn_full", q),
                              "mbD": C["tdms_mb_D"].values, "mbQ": C[f"tdms_mb_{q}"].values,
                              "knnD": C["knn_D"].values, "knnQ": C[f"knn_{q}"].values})
            draws = {}
            for m, name in (("cnn", "TDMS-CNN"), ("mb", "TDMS 1-NN MB"), ("knn", "clip k-NN MB")):
                res = bs.bootstrap_accuracy(T, "artist", "all", f"{m}D", f"{m}Q", return_draws=True)
                draws[m] = (res.pop("draws"), res["estimate"])
                art_rows.append(row(ds, "clip", f"D - {q}", f"{name}: drop D - {q}", res, "artist", False))
            for m_a, m_b, name in (("cnn", "mb", "TDMS-CNN"), ("cnn", "knn", "TDMS-CNN")):
                da, ea = draws[m_a]
                db, eb = draws[m_b]
                res = bs.summarise(ea - eb, da - db)
                res.update(acc_a=ea, acc_b=eb, n_units=T.artist.nunique(), n_rows=len(T))
                lab = {"mb": "TDMS 1-NN MB", "knn": "clip k-NN MB"}[m_b]
                art_rows.append(row(ds, "clip", f"D - {q}", f"drop D - {q}: TDMS-CNN - {lab}", res, "artist", False))
    rec = pd.DataFrame(rec_rows)
    art = pd.DataFrame(art_rows)
    # reproduction check against experiments/tdms-cnn-bootstrap/results/clip_comparisons.csv (CNN - linear) and drops.csv
    ref = pd.read_csv(os.path.join(EXP, "tdms-cnn-bootstrap", "results", "clip_comparisons.csv"))
    for _, r in rec[rec.comparison == "TDMS-CNN - Linear softmax"].iterrows():
        x = ref[(ref.dataset == r.dataset) & (ref.protocol == r.protocol) & (ref.comparison == "TDMS-CNN - Linear softmax")].iloc[0]
        assert abs(x.estimate - r.estimate) < 1e-9 and abs(x.ci_lo - r.ci_lo) < 1e-9 and abs(x.ci_hi - r.ci_hi) < 1e-9
    for _, r in rec[rec.comparison == "TDMS-CNN - clip 1-NN MB"].iterrows():
        x = ref[(ref.dataset == r.dataset) & (ref.protocol == r.protocol) & (ref.comparison == "TDMS-CNN - TDMS 1-NN MB")].iloc[0]
        assert abs(x.estimate - r.estimate) < 1e-9 and abs(x.ci_lo - r.ci_lo) < 1e-9 and abs(x.ci_hi - r.ci_hi) < 1e-9
    nb = pd.read_csv(os.path.join(EXP, "tdms-cnn-nn-baselines", "results", "bootstrap_cnn_minus_baseline.csv"))
    for _, r in rec[rec.comparison == "TDMS-CNN - clip k-NN MB"].iterrows():
        x = nb[(nb.dataset == r.dataset) & (nb.protocol == r.protocol) & (nb.variant == "clip k-NN") & (nb.distance == "MB")].iloc[0]
        assert abs(x["diff"] - r.estimate) < 1e-9 and abs(x.ci95_lo - r.ci_lo) < 1e-9 and abs(x.ci95_hi - r.ci_hi) < 1e-9
    dr = pd.read_csv(os.path.join(EXP, "tdms-cnn-robustness", "results", "drops_mean_sd.csv"))
    for _, r in art[art.comparison.str.contains(": drop D - ") & ~art.comparison.str.startswith("clip")].iterrows():
        m = r.comparison.split(":")[0].replace("TDMS 1-NN MB", "TDMS MB")
        x = dr[(dr.dataset == r.dataset) & (dr.method == m) & (dr.comparison == r.protocol)].iloc[0]
        assert abs(x.drop_mean - r.estimate) < 1e-6, (r.comparison, x.drop_mean, r.estimate)
    rec.to_csv(os.path.join(OUT, "recording_clustered.csv"), index=False)
    art.to_csv(os.path.join(OUT, "artist_clustered.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["dataset", "protocol", "comparison", "estimate", "ci_lo", "ci_hi", "p_boot", "n_units"]
    print(rec[cols].to_string(index=False))
    print(art[cols].to_string(index=False))


if __name__ == "__main__":
    main()
