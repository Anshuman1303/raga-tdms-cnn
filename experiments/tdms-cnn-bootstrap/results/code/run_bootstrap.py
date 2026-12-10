"""Recording-clustered bootstrap intervals for the comparisons of the TDMS-CNN study, from stored predictions.

Inputs (read-only; paths relative to the repository root):
  experiments/tdms-cnn-pilot/results/predictions_tdms.csv, summary.csv          TDMS 1-NN (MKL, MB) per clip, D/E/F
  experiments/tdms-cnn-robustness/results/predictions_clips.csv.gz               TDMS-CNN (full + ablations), linear softmax
  experiments/tdms-cnn-robustness/results/predictions_recordings.csv             whole-recording TDMS, CNN vote / mean prob.
  experiments/tdms-cnn-robustness/results/*.csv                                  reported values (checks)
  experiments/tdms-cnn-checks/results/check1_predictions_clips.csv.gz            1-D learned models
  experiments/tdms-cnn-checks/results/nn1d_predictions.csv.gz                    1-NN on 1-D distributions
  experiments/tdms-cnn-checks/results/check2_predictions_clips.csv.gz            retrained CNN and TDMS 1-NN under shifts
  experiments/pitch-cnn-reevaluation/results/predictions_chunks.csv, predictions_recordings.csv, summary.csv
  experiments/tdms-cnn-trf/results/predictions_models.csv, summary.csv, summary_seeds.csv, mcnemar.csv
  experiments/tdms-cnn-trf/results/thaat_fold_probabilities/<setting>/seed<s>/fold<k>.npz (+ _metrics.json)  probabilities
                                                                     for the song-vote tie-break
  experiments/trf-pitch-control/results/clips_index.csv, predictions_clips.csv, predictions_songs.csv
  experiments/majumder2025-reevaluation/results/predictions_clips.csv, predictions_songs.csv

Outputs: experiments/tdms-cnn-bootstrap/results/<section>.csv and <section>_per_seed.csv, written as each section finishes.
A section whose files exist is skipped (resumable); --force recomputes. Every point estimate that has a
reported counterpart is checked against the unrounded reported value (|diff| <= 1e-6 points); a mismatch
stops the run and is written to MISMATCH_<section>.txt.

Usage: python run_bootstrap.py [--force] [--sections clip ablations ...]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap as bs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # experiments/


def RES(name):
    return os.path.join(EXP, name, "results")


OUT = RES("tdms-cnn-bootstrap")
PILOT, ROB, CHK = (RES(d) for d in ("tdms-cnn-pilot", "tdms-cnn-robustness", "tdms-cnn-checks"))
PITCH, TRF = RES("pitch-cnn-reevaluation"), RES("tdms-cnn-trf")
TRFPC, MAJ = RES("trf-pitch-control"), RES("majumder2025-reevaluation")

DATASETS = ("hmd", "cmd")
PROTOCOLS = ("D", "E", "F")
SEEDS = (42, 142, 242)
TOL = 1e-6
ABLATIONS = {"zeropad": "(a) zero padding", "nocoord": "(b) no coordinate channels",
             "gap": "(c) global-average-pooling head", "plain": "(d) plain CNN: (b) + (c)",
             "nosqrt": "(e) no square-root input",
             "zpnc": "(f) zero padding, no coordinate channels: (a) + (b)",
             "zpnc48": "(f48) as (f) on a 48 x 48 grid"}
ONED_INPUT = {"marg": "TDMS marginal", "hist": "pitch histogram"}
ONED_MODEL = {"linear": "h1 linear softmax", "mlp": "h2 MLP", "cnn1d": "h3 1-D CNN"}
NN1D_LABEL = "1-NN, Bhattacharyya (MB)"


class Mismatch(Exception):
    pass


# ====================================================================== data loading (CompMusic)
_CACHE = {}


def _rc(path, **kw):
    return pd.read_csv(path, keep_default_na=False, na_values=[""], **kw)


def clip_table(ds):
    """Wide per-clip table: mbid, chunk_index, raga + correctness columns (0/1) and prediction columns."""
    if ds in _CACHE:
        return _CACHE[ds]
    key = ["mbid", "chunk_index"]
    t = _rc(os.path.join(PILOT, "predictions_tdms.csv"), dtype={"pred": str, "true": str})
    t = t[t.dataset == ds]
    base = t[(t.protocol == "D") & (t.variant == "MKL")][key + ["true"]].rename(columns={"true": "raga"})
    base = base.sort_values(key).reset_index(drop=True)
    assert not base.duplicated(key).any()
    cols = {}

    def add(df, name_col, value_col, prefix=""):
        assert not df.duplicated(key + [name_col]).any(), "a clip appears twice in one protocol/method/seed"
        w = df.set_index(key + [name_col])[value_col].unstack(name_col)
        w = w.reindex(pd.MultiIndex.from_frame(base[key]))
        assert len(w) == len(base) and not w.isna().any().any(), f"unmatched clips ({prefix}{value_col})"
        for c in w.columns:
            cols[prefix + c] = w[c].values

    def check_true(df, true_col="true"):
        m = df[key + [true_col]].merge(base, on=key, how="left")
        assert (m[true_col] == m.raga).all(), "true label differs from the TDMS table"

    # TDMS 1-NN
    t = t.copy()
    check_true(t)
    t["name"] = "tdms_" + t.variant.str.lower() + "_" + t.protocol
    add(t, "name", "correct")
    add(t, "name", "pred", "pred_")
    # TDMS-CNN, ablations, linear
    c = _rc(os.path.join(ROB, "predictions_clips.csv.gz"), dtype={"pred": str, "true": str})
    c = c[c.dataset == ds].copy()
    check_true(c)
    c["name"] = np.where(c.method == "TDMS-CNN", "cnn_" + c.variant, "lin") + "_" + c.protocol + "_s" + \
        c.seed.astype(str)
    add(c, "name", "correct")
    add(c[c.name.str.startswith("cnn_full_")], "name", "pred", "pred_")
    # 1-D learned models
    o = pd.read_csv(os.path.join(CHK, "check1_predictions_clips.csv.gz"))
    o = o[o.dataset == ds].copy()
    o["name"] = "oned_" + o.input + "_" + o.model + "_" + o.protocol + "_s" + o.seed.astype(str)
    add(o, "name", "correct")
    # 1-NN on 1-D distributions
    n = _rc(os.path.join(CHK, "nn1d_predictions.csv.gz"), dtype={"true": str})
    n = n[n.dataset == ds].copy()
    check_true(n)
    n["name"] = "nn1d_" + n.input + "_" + n.protocol
    add(n, "name", "correct")
    # pitch CNN (seed 42)
    p = pd.read_csv(os.path.join(PITCH, "predictions_chunks.csv"))
    p = p[(p.dataset == ds) & (p.seed == 42)].copy()
    check_true(p.rename(columns={"true_raga": "true"}))
    p["correct"] = (p.true_raga == p.pred_raga).astype(int)
    p["name"] = "pitch_" + p.protocol + "_s42"
    add(p, "name", "correct")
    cols = {k: (v if k.startswith("pred_") else np.asarray(v, dtype=float)) for k, v in cols.items()}
    out = pd.concat([base, pd.DataFrame(cols)], axis=1)
    _CACHE[ds] = out
    return out


def recording_table(ds):
    key = ("rec", ds)
    if key in _CACHE:
        return _CACHE[key]
    r = pd.read_csv(os.path.join(ROB, "predictions_recordings.csv"))
    r = r[r.dataset == ds].copy()
    nm = {"TDMS 1-NN whole recording, MKL": "tdmsrec_mkl", "TDMS 1-NN whole recording, MB": "tdmsrec_mb",
          "TDMS-CNN, clip majority vote": "vote", "TDMS-CNN, mean clip probability": "prob"}
    r = r[r.method.isin(nm)].copy()
    r["name"] = r.method.map(nm) + "_" + r.protocol + np.where(r.seed.isna(), "",
                                                               "_s" + r.seed.fillna(0).astype(int).astype(str))
    assert not r.duplicated(["mbid", "name"]).any()
    w = r.pivot(index="mbid", columns="name", values="correct")
    raga = r.groupby("mbid").true.agg(["first", "nunique"])
    assert (raga["nunique"] == 1).all()
    p = pd.read_csv(os.path.join(PITCH, "predictions_recordings.csv"))
    p = p[(p.dataset == ds) & (p.seed == 42)]
    assert not p.duplicated(["mbid", "protocol"]).any()
    pw = p.pivot(index="mbid", columns="protocol", values="correct").add_prefix("pitchrec_").add_suffix("_s42")
    pt = p.groupby("mbid").true_raga.first()
    out = w.join(pw, how="outer")
    assert not out.isna().any().any() and len(out) == len(w) == len(pw)
    out.insert(0, "raga", raga["first"].reindex(out.index))
    assert (pt.reindex(out.index) == out.raga).all()
    clip_rag = clip_table(ds).groupby("mbid").raga.first()
    assert (clip_rag.reindex(out.index) == out.raga).all() and len(clip_rag) == len(out)
    out = out.reset_index()
    for c in out.columns[2:]:
        out[c] = out[c].astype(float)
    _CACHE[key] = out
    return out


# ====================================================================== reported values
def _csv(path):
    if path not in _CACHE:
        _CACHE[path] = pd.read_csv(path)
    return _CACHE[path]


def one(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            m &= (pd.to_numeric(df[k], errors="coerce") == v).values
        else:
            m &= (df[k].astype(str) == str(v)).values
    r = df[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


def rep_seed_acc(ds, method, p, seed=None, col="clip_acc"):
    s = _csv(os.path.join(ROB, "seeds_mean_sd.csv"))
    r = one(s, dataset=ds, method=method, variant="full", protocol=p)
    return float(r[f"{col}_mean"] if seed is None else r[f"{col}_seed{seed}"])


def rep_tdms(ds, variant, p, col="clip_acc"):
    s = _csv(os.path.join(PILOT, "summary.csv"))
    return float(one(s, dataset=ds, method="TDMS 1-NN", variant_or_setting=variant, protocol=p, fold="pooled")[col])


def rep_pitch(ds, p, col):
    s = _csv(os.path.join(PITCH, "summary.csv"))
    return float(one(s, dataset=ds, protocol=p, seed=42, fold="pooled")[col])


# ====================================================================== row helpers
def make_row(section, ds, p, comparison, a, b, seeds, level, res, reported=None, source="", **extra):
    row = {"section": section, "dataset": ds, "protocol": p, "comparison": comparison, "method_a": a,
           "method_b": b, "seeds": seeds, "level": level, "estimate": res["estimate"], "ci_lo": res["ci_lo"],
           "ci_hi": res["ci_hi"], "p_boot": res["p_boot"], "n_recordings": res["n_units"],
           "n_clips": res["n_rows"] if level != "recording" else np.nan,
           "acc_a": res.get("acc_a", res["estimate"] if b in ("", None) else np.nan),
           "acc_b": res.get("acc_b", np.nan), "reported": reported, "reported_source": source}
    row["abs_diff_vs_reported"] = abs(res["estimate"] - reported) if reported is not None else np.nan
    row.update(extra)
    return row


def check_rows(section, rows):
    bad = [r for r in rows if r["reported"] is not None and not np.isnan(r["abs_diff_vs_reported"])
           and r["abs_diff_vs_reported"] > TOL]
    if bad:
        path = os.path.join(OUT, f"MISMATCH_{section}.txt")
        pd.DataFrame(bad).to_csv(path, index=False)
        raise Mismatch(f"{len(bad)} point estimates in section {section} differ from the reported values; "
                       f"see {path}")


def clip_cmp(C, a_cols, b_cols, level="pooled", return_draws=False):
    """Seed-mean correctness of a_cols (and b_cols) on the clips of C; bootstrap of the accuracy or difference."""
    T = pd.DataFrame({"mbid": C.mbid.values, "raga": C.raga.values, "_A": C[list(a_cols)].mean(axis=1).values})
    if b_cols:
        T["_B"] = C[list(b_cols)].mean(axis=1).values
    return bs.bootstrap_accuracy(T, "mbid", "raga", "_A", "_B" if b_cols else None, level=level,
                                 return_draws=return_draws)


def seeds_str(seeds):
    return " ".join(str(s) for s in seeds)


# ====================================================================== sections
def sec_clip():
    """TDMS-CNN and linear vs TDMS MB/MKL; CNN vs linear; CNN (seed 42) vs pitch CNN (seed 42)."""
    rows, per = [], []
    gain = _csv(os.path.join(ROB, "gain_vs_tdms_mean_sd.csv"))
    gps = _csv(os.path.join(ROB, "mcnemar_vs_tdms_per_seed.csv"))
    for ds in DATASETS:
        C = clip_table(ds)
        for p in PROTOCOLS:
            fam = {"TDMS-CNN": [f"cnn_full_{p}_s{s}" for s in SEEDS],
                   "Linear softmax": [f"lin_{p}_s{s}" for s in SEEDS]}
            for m, cols in fam.items():
                for v in ("MB", "MKL"):
                    ref = f"tdms_{v.lower()}_{p}"
                    res = clip_cmp(C, cols, [ref])
                    rep = float(one(gain, dataset=ds, protocol=p, method=m, vs=f"TDMS {v}").gain_mean)
                    rows.append(make_row("clip", ds, p, f"{m} - TDMS 1-NN {v}", m, f"TDMS 1-NN {v}",
                                         seeds_str(SEEDS), "clip", res, rep,
                                         "tdms-cnn-robustness/gain_vs_tdms_mean_sd.csv gain_mean"))
                    for s, col in zip(SEEDS, cols):
                        res = clip_cmp(C, [col], [ref])
                        g = one(gps, dataset=ds, protocol=p, method=m, seed=s, vs=f"TDMS {v}")
                        b, c, pm = bs.mcnemar_exact(C[col], C[ref])
                        per.append(make_row("clip", ds, p, f"{m} - TDMS 1-NN {v}", m, f"TDMS 1-NN {v}", str(s),
                                            "clip", res, float(g.gain_points),
                                            "tdms-cnn-robustness/mcnemar_vs_tdms_per_seed.csv gain_points",
                                            mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
            # CNN vs linear
            res = clip_cmp(C, fam["TDMS-CNN"], fam["Linear softmax"])
            rep = rep_seed_acc(ds, "TDMS-CNN", p) - rep_seed_acc(ds, "Linear softmax", p)
            rows.append(make_row("clip", ds, p, "TDMS-CNN - Linear softmax", "TDMS-CNN", "Linear softmax",
                                 seeds_str(SEEDS), "clip", res, rep,
                                 "tdms-cnn-robustness/seeds_mean_sd.csv clip_acc_mean (difference)"))
            for s in SEEDS:
                a, b_ = f"cnn_full_{p}_s{s}", f"lin_{p}_s{s}"
                res = clip_cmp(C, [a], [b_])
                rep = rep_seed_acc(ds, "TDMS-CNN", p, s) - rep_seed_acc(ds, "Linear softmax", p, s)
                b, c, pm = bs.mcnemar_exact(C[a], C[b_])
                per.append(make_row("clip", ds, p, "TDMS-CNN - Linear softmax", "TDMS-CNN", "Linear softmax",
                                    str(s), "clip", res, rep,
                                    "tdms-cnn-robustness/seeds_mean_sd.csv clip_acc_seed<s> (difference)",
                                    mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
            # CNN vs pitch CNN (both seed 42)
            a, b_ = f"cnn_full_{p}_s42", f"pitch_{p}_s42"
            res = clip_cmp(C, [a], [b_])
            rep = rep_seed_acc(ds, "TDMS-CNN", p, 42) - rep_pitch(ds, p, "chunk_acc")
            b, c, pm = bs.mcnemar_exact(C[a], C[b_])
            rows.append(make_row("clip", ds, p, "TDMS-CNN - pitch CNN", "TDMS-CNN", "pitch CNN", "42", "clip",
                                 res, rep, "seeds_mean_sd.csv clip_acc_seed42 - pitch-cnn-reevaluation/summary.csv "
                                 "chunk_acc (seed 42, pooled)", mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
    return rows, per


def sec_extra():
    """Levels with intervals (clip accuracy, macro-F1, recording-averaged clip accuracy) and differences."""
    rows, per = [], []
    for ds in DATASETS:
        C = clip_table(ds)
        for p in PROTOCOLS:
            cnn = [f"cnn_full_{p}_s{s}" for s in SEEDS]
            lin = [f"lin_{p}_s{s}" for s in SEEDS]
            mb, mkl = f"tdms_mb_{p}", f"tdms_mkl_{p}"
            # clip accuracy levels
            for name, cols, rep, src in (
                    ("TDMS-CNN", cnn, rep_seed_acc(ds, "TDMS-CNN", p), "seeds_mean_sd.csv clip_acc_mean"),
                    ("Linear softmax", lin, rep_seed_acc(ds, "Linear softmax", p), "seeds_mean_sd.csv clip_acc_mean"),
                    ("TDMS 1-NN MB", [mb], rep_tdms(ds, "MB", p), "tdms-cnn-pilot/summary.csv clip_acc"),
                    ("TDMS 1-NN MKL", [mkl], rep_tdms(ds, "MKL", p), "tdms-cnn-pilot/summary.csv clip_acc"),
                    ("pitch CNN", [f"pitch_{p}_s42"], rep_pitch(ds, p, "chunk_acc"),
                     "pitch-cnn-reevaluation/summary.csv chunk_acc")):
                sd = seeds_str(SEEDS) if len(cols) == 3 else ("42" if name == "pitch CNN" else "")
                rows.append(make_row("extra", ds, p, f"{name}: clip accuracy", name, "", sd, "clip",
                                     clip_cmp(C, cols, None), rep, src, metric="clip accuracy"))
            # recording-averaged clip accuracy (no reported counterpart)
            for name, cols in (("TDMS-CNN", cnn), ("TDMS 1-NN MB", [mb]), ("TDMS 1-NN MKL", [mkl])):
                rows.append(make_row("extra", ds, p, f"{name}: recording-averaged clip accuracy", name, "",
                                     seeds_str(SEEDS) if len(cols) == 3 else "", "clip, recording-averaged",
                                     clip_cmp(C, cols, None, level="unit_mean"), None, "",
                                     metric="recording-averaged clip accuracy"))
            for v, ref in (("MB", mb), ("MKL", mkl)):
                rows.append(make_row("extra", ds, p, f"TDMS-CNN - TDMS 1-NN {v}: recording-averaged clip accuracy",
                                     "TDMS-CNN", f"TDMS 1-NN {v}", seeds_str(SEEDS), "clip, recording-averaged",
                                     clip_cmp(C, cnn, [ref], level="unit_mean"), None, "",
                                     metric="recording-averaged clip accuracy"))
                for s, col in zip(SEEDS, cnn):
                    per.append(make_row("extra", ds, p,
                                        f"TDMS-CNN - TDMS 1-NN {v}: recording-averaged clip accuracy", "TDMS-CNN",
                                        f"TDMS 1-NN {v}", str(s), "clip, recording-averaged",
                                        clip_cmp(C, [col], [ref], level="unit_mean"), None, "",
                                        metric="recording-averaged clip accuracy"))
            # macro-F1
            pc = [f"pred_{c}" for c in cnn]
            for name, cols, rep, src in (
                    ("TDMS-CNN", pc, rep_seed_acc(ds, "TDMS-CNN", p, col="macro_f1"), "seeds_mean_sd.csv macro_f1_mean"),
                    ("TDMS 1-NN MB", [f"pred_{mb}"], rep_tdms(ds, "MB", p, "macro_f1"), "tdms-cnn-pilot/summary.csv macro_f1"),
                    ("TDMS 1-NN MKL", [f"pred_{mkl}"], rep_tdms(ds, "MKL", p, "macro_f1"),
                     "tdms-cnn-pilot/summary.csv macro_f1")):
                rows.append(make_row("extra", ds, p, f"{name}: macro-F1", name, "",
                                     seeds_str(SEEDS) if len(cols) == 3 else "", "clip",
                                     bs.bootstrap_macro_f1(C, "mbid", "raga", "raga", cols), rep, src,
                                     metric="macro-F1"))
            for v, ref in (("MB", mb), ("MKL", mkl)):
                rep = rep_seed_acc(ds, "TDMS-CNN", p, col="macro_f1") - rep_tdms(ds, v, p, "macro_f1")
                rows.append(make_row("extra", ds, p, f"TDMS-CNN - TDMS 1-NN {v}: macro-F1", "TDMS-CNN",
                                     f"TDMS 1-NN {v}", seeds_str(SEEDS), "clip",
                                     bs.bootstrap_macro_f1(C, "mbid", "raga", "raga", pc, [f"pred_{ref}"]), rep,
                                     "seeds_mean_sd.csv macro_f1_mean - pilot summary.csv macro_f1",
                                     metric="macro-F1"))
                for s, col in zip(SEEDS, pc):
                    rep = rep_seed_acc(ds, "TDMS-CNN", p, s, "macro_f1") - rep_tdms(ds, v, p, "macro_f1")
                    per.append(make_row("extra", ds, p, f"TDMS-CNN - TDMS 1-NN {v}: macro-F1", "TDMS-CNN",
                                        f"TDMS 1-NN {v}", str(s), "clip",
                                        bs.bootstrap_macro_f1(C, "mbid", "raga", "raga", [col], [f"pred_{ref}"]),
                                        rep, "seeds_mean_sd.csv macro_f1_seed<s> - pilot summary.csv macro_f1",
                                        metric="macro-F1"))
    return rows, per


def sec_ablations():
    rows, per = [], []
    am = _csv(os.path.join(ROB, "ablation_mean_sd.csv"))
    ap = _csv(os.path.join(ROB, "ablation_per_seed.csv"))
    for ds in DATASETS:
        C = clip_table(ds)
        acc = {}
        for v, label in ABLATIONS.items():
            seeds = (42,) if v == "nosqrt" else SEEDS
            vc = [f"cnn_{v}_D_s{s}" for s in seeds]
            fc = [f"cnn_full_D_s{s}" for s in seeds]
            r = one(am, dataset=ds, variant=v)
            acc[v] = (vc, float(r.acc_mean))
            rows.append(make_row("ablations", ds, "D", f"{label} - full TDMS-CNN", label, "full TDMS-CNN",
                                 seeds_str(seeds), "clip", clip_cmp(C, vc, fc), float(r.diff_mean),
                                 "tdms-cnn-robustness/ablation_mean_sd.csv diff_mean"))
            for s in seeds:
                a, b_ = f"cnn_{v}_D_s{s}", f"cnn_full_D_s{s}"
                b, c, pm = bs.mcnemar_exact(C[a], C[b_])
                per.append(make_row("ablations", ds, "D", f"{label} - full TDMS-CNN", label, "full TDMS-CNN",
                                    str(s), "clip", clip_cmp(C, [a], [b_]),
                                    float(one(ap, dataset=ds, variant=v, seed=s).diff_points),
                                    "tdms-cnn-robustness/ablation_per_seed.csv diff_points",
                                    mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
        # differences between ablation variants that are reported (coordinate recovery, grid size)
        for va, vb, what in (("gap", "plain", "coordinate channels with GAP head: (c) - (d)"),
                             ("zpnc", "zpnc48", "grid 120 vs 48: (f) - (f48)")):
            rows.append(make_row("ablations", ds, "D", what, ABLATIONS[va], ABLATIONS[vb], seeds_str(SEEDS), "clip",
                                 clip_cmp(C, acc[va][0], acc[vb][0]), acc[va][1] - acc[vb][1],
                                 "tdms-cnn-robustness/ablation_mean_sd.csv acc_mean (difference)"))
            for s in SEEDS:
                a, b_ = f"cnn_{va}_D_s{s}", f"cnn_{vb}_D_s{s}"
                rep = float(one(ap, dataset=ds, variant=va, seed=s).acc_variant) - \
                    float(one(ap, dataset=ds, variant=vb, seed=s).acc_variant)
                b, c, pm = bs.mcnemar_exact(C[a], C[b_])
                per.append(make_row("ablations", ds, "D", what, ABLATIONS[va], ABLATIONS[vb], str(s), "clip",
                                    clip_cmp(C, [a], [b_]), rep,
                                    "tdms-cnn-robustness/ablation_per_seed.csv acc_variant (difference)",
                                    mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
    return rows, per


def sec_onedim():
    rows, per = [], []
    dm = _csv(os.path.join(CHK, "check1_diff_vs_full_cnn.csv"))
    ms = _csv(os.path.join(CHK, "check1_mean_sd.csv"))
    mc = _csv(os.path.join(CHK, "check1_mcnemar.csv"))
    for ds in DATASETS:
        C = clip_table(ds)
        for p in PROTOCOLS:
            cnn = [f"cnn_full_{p}_s{s}" for s in SEEDS]
            lin2d = [f"lin_{p}_s{s}" for s in SEEDS]
            cnn_acc = float(one(ms, dataset=ds, input="2-D TDMS", method="Full TDMS-CNN", protocol=p).clip_acc_mean)
            for inp, il in ONED_INPUT.items():
                for mod, ml in ONED_MODEL.items():
                    cols = [f"oned_{inp}_{mod}_{p}_s{s}" for s in SEEDS]
                    lab = f"{il}, {ml}"
                    acc = float(one(ms, dataset=ds, input=il, method=ml, protocol=p).clip_acc_mean)
                    rows.append(make_row("onedim", ds, p, f"{lab} - full TDMS-CNN", lab, "full TDMS-CNN",
                                         seeds_str(SEEDS), "clip", clip_cmp(C, cols, cnn),
                                         float(one(dm, dataset=ds, input=il, method=ml, protocol=p).diff_mean),
                                         "tdms-cnn-checks/check1_diff_vs_full_cnn.csv diff_mean"))
                    for v in ("MB", "MKL"):
                        rows.append(make_row("onedim", ds, p, f"{lab} - TDMS 1-NN {v}", lab, f"TDMS 1-NN {v}",
                                             seeds_str(SEEDS), "clip", clip_cmp(C, cols, [f"tdms_{v.lower()}_{p}"]),
                                             acc - rep_tdms(ds, v, p),
                                             "check1_mean_sd.csv clip_acc_mean - tdms-cnn-pilot/summary.csv clip_acc"))
                    if inp == "marg" and mod == "cnn1d":
                        rows.append(make_row("onedim", ds, p, f"{lab} - 2-D linear softmax", lab,
                                             "Linear softmax (2-D)", seeds_str(SEEDS), "clip",
                                             clip_cmp(C, cols, lin2d), acc - rep_seed_acc(ds, "Linear softmax", p),
                                             "check1_mean_sd.csv - seeds_mean_sd.csv clip_acc_mean"))
                    for s, col in zip(SEEDS, cols):
                        for ref, vs in ((f"cnn_full_{p}_s{s}", "Full TDMS-CNN, same seed"),
                                        (f"tdms_mb_{p}", "TDMS 1-NN MB"), (f"tdms_mkl_{p}", "TDMS 1-NN MKL")):
                            g = one(mc, dataset=ds, input=il, method=ml, protocol=p, seed=s, vs=vs)
                            b, c, pm = bs.mcnemar_exact(C[col], C[ref])
                            per.append(make_row("onedim", ds, p, f"{lab} - {vs.replace(', same seed', '')}", lab,
                                                vs, str(s), "clip", clip_cmp(C, [col], [ref]),
                                                float(g.diff_points), "tdms-cnn-checks/check1_mcnemar.csv diff_points",
                                                mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
                # 1-NN on the 1-D distribution
                col = f"nn1d_{inp}_{p}"
                lab = f"{il}, {NN1D_LABEL}"
                nacc = float(one(ms, dataset=ds, input=il, method=NN1D_LABEL, protocol=p).clip_acc_mean)
                rows.append(make_row("onedim", ds, p, f"full TDMS-CNN - {lab}", "full TDMS-CNN", lab,
                                     seeds_str(SEEDS), "clip", clip_cmp(C, cnn, [col]), cnn_acc - nacc,
                                     "tdms-cnn-checks/check1_mean_sd.csv clip_acc_mean (difference)"))
                for v in ("MB", "MKL"):
                    rows.append(make_row("onedim", ds, p, f"{lab} - TDMS 1-NN {v}", lab, f"TDMS 1-NN {v}", "",
                                         "clip", clip_cmp(C, [col], [f"tdms_{v.lower()}_{p}"]),
                                         nacc - rep_tdms(ds, v, p),
                                         "check1_mean_sd.csv clip_acc_mean - tdms-cnn-pilot/summary.csv clip_acc"))
                for s in SEEDS:
                    ref = f"cnn_full_{p}_s{s}"
                    b, c, pm = bs.mcnemar_exact(C[ref], C[col])
                    per.append(make_row("onedim", ds, p, f"full TDMS-CNN - {lab}", "full TDMS-CNN", lab, str(s),
                                        "clip", clip_cmp(C, [ref], [col]),
                                        rep_cnn_seed(ds, p, s) - nacc,
                                        "seeds_mean_sd.csv clip_acc_seed<s> - check1_mean_sd.csv clip_acc_mean",
                                        mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
    return rows, per


def rep_cnn_seed(ds, p, s):
    return rep_seed_acc(ds, "TDMS-CNN", p, s)


def sec_drops():
    """Cross-protocol drops (D - E, D - F), paired by recording; and differences between methods' drops."""
    rows, per = [], []
    dm = _csv(os.path.join(ROB, "drops_mean_sd.csv"))
    dp = _csv(os.path.join(ROB, "drops_per_seed.csv"))
    for ds in DATASETS:
        C = clip_table(ds)
        fam = {"TDMS-CNN": lambda p: [f"cnn_full_{p}_s{s}" for s in SEEDS],
               "Linear softmax": lambda p: [f"lin_{p}_s{s}" for s in SEEDS],
               "TDMS MB": lambda p: [f"tdms_mb_{p}"], "TDMS MKL": lambda p: [f"tdms_mkl_{p}"]}
        drop_draws = {}
        for m, f in fam.items():
            for q in ("E", "F"):
                comp = f"D - {q}"
                res = clip_cmp(C, f("D"), f(q), return_draws=True)
                drop_draws[(m, q)] = (res.pop("draws"), res["estimate"])
                rep = float(one(dm, dataset=ds, method=m, comparison=comp).drop_mean)
                rows.append(make_row("drops", ds, comp, f"{m}: drop {comp}", f"{m}, D", f"{m}, {q}",
                                     seeds_str(SEEDS) if len(f("D")) == 3 else "", "clip", res, rep,
                                     "tdms-cnn-robustness/drops_mean_sd.csv drop_mean"))
                if len(f("D")) == 3:
                    for i, s in enumerate(SEEDS):
                        a, b_ = f("D")[i], f(q)[i]
                        b, c, pm = bs.mcnemar_exact(C[a], C[b_])
                        per.append(make_row("drops", ds, comp, f"{m}: drop {comp}", f"{m}, D", f"{m}, {q}", str(s),
                                            "clip", bs.bootstrap_accuracy(C, "mbid", "raga", a, b_),
                                            float(one(dp, dataset=ds, method=m, seed=s, comparison=comp).drop_points),
                                            "tdms-cnn-robustness/drops_per_seed.csv drop_points",
                                            mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
        for q in ("E", "F"):
            comp = f"D - {q}"
            for m_a, m_b in (("TDMS-CNN", "TDMS MB"), ("TDMS-CNN", "TDMS MKL"), ("Linear softmax", "TDMS MB")):
                da, ea = drop_draws[(m_a, q)]
                db, eb = drop_draws[(m_b, q)]
                res = bs.summarise(ea - eb, da - db)
                res.update(n_units=C.mbid.nunique(), n_rows=len(C), acc_a=ea, acc_b=eb)
                rep = float(one(dm, dataset=ds, method=m_a, comparison=comp).drop_mean) - \
                    float(one(dm, dataset=ds, method=m_b, comparison=comp).drop_mean)
                rows.append(make_row("drops", ds, comp, f"drop {comp}: {m_a} - {m_b}", m_a, m_b,
                                     seeds_str(SEEDS), "clip", res, rep,
                                     "tdms-cnn-robustness/drops_mean_sd.csv drop_mean (difference)"))
    return rows, per


def sec_recording():
    """Whole-recording comparisons: bootstrap over recordings on recording accuracy, exact McNemar per seed."""
    rows, per = [], []
    rm = _csv(os.path.join(ROB, "recording_mcnemar.csv"))
    ra = _csv(os.path.join(ROB, "recording_accuracy.csv"))
    rc = _csv(os.path.join(ROB, "recording_cnn_mean_sd.csv"))
    agg = {"vote": "TDMS-CNN, clip majority vote", "prob": "TDMS-CNN, mean clip probability"}
    for ds in DATASETS:
        R = recording_table(ds)
        for p in PROTOCOLS:
            for v in ("MKL", "MB"):
                ref = f"tdmsrec_{v.lower()}_{p}"
                refname = f"TDMS 1-NN whole recording, {v}"
                racc = float(one(ra, dataset=ds, protocol=p, method=refname).accuracy)
                for a, an in agg.items():
                    cols = [f"{a}_{p}_s{s}" for s in SEEDS]
                    res = bs.bootstrap_accuracy(R.assign(_A=R[cols].mean(axis=1)), "mbid", "raga", "_A", ref)
                    rep = float(one(rc, dataset=ds, protocol=p, method=an).accuracy_mean) - racc
                    rows.append(make_row("recording", ds, p, f"{an} - {refname}", an, refname, seeds_str(SEEDS),
                                         "recording", res, rep,
                                         "recording_cnn_mean_sd.csv accuracy_mean - recording_accuracy.csv accuracy"))
                    for s, col in zip(SEEDS, cols):
                        g = one(rm, dataset=ds, protocol=p, method=an, seed=s, vs=refname)
                        b, c, pm = bs.mcnemar_exact(R[col], R[ref])
                        assert (b, c) == (int(g.b_method_only), int(g.c_ref_only)) and abs(pm - g.p) < 1e-12
                        per.append(make_row("recording", ds, p, f"{an} - {refname}", an, refname, str(s),
                                            "recording", bs.bootstrap_accuracy(R, "mbid", "raga", col, ref),
                                            float(g.diff_points), "tdms-cnn-robustness/recording_mcnemar.csv diff_points",
                                            mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
            # CNN (vote, seed 42) vs pitch CNN (seed 42)
            a, b_ = f"vote_{p}_s42", f"pitchrec_{p}_s42"
            b, c, pm = bs.mcnemar_exact(R[a], R[b_])
            rep = float(one(ra, dataset=ds, protocol=p, method=agg["vote"], seed=42).accuracy) - \
                rep_pitch(ds, p, "rec_acc")
            res = bs.bootstrap_accuracy(R, "mbid", "raga", a, b_)
            rows.append(make_row("recording", ds, p, "TDMS-CNN, clip majority vote - pitch CNN", agg["vote"],
                                 "pitch CNN", "42", "recording", res, rep,
                                 "recording_accuracy.csv (seed 42) - pitch-cnn-reevaluation/summary.csv rec_acc",
                                 mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
    return rows, per


def sec_tonic():
    """Check 2: retrained seed-42 CNN vs original; accuracy change under shifts +-1, +-3, +-5 against s = 0."""
    rows, per = [], []
    q = pd.read_csv(os.path.join(CHK, "check2_predictions_clips.csv.gz"), dtype={"shift": str})
    curves = pd.read_csv(os.path.join(CHK, "check2_shift_curves.csv"), dtype={"shift": str})
    rt = _csv(os.path.join(CHK, "check2_retrain_vs_original.csv"))
    for ds in DATASETS:
        C = clip_table(ds)
        d = q[q.dataset == ds]
        key = ["mbid", "chunk_index"]
        w = d.assign(name=d.method + "|" + d["shift"]).set_index(key + ["name"]).correct.unstack("name")
        w = w.reindex(pd.MultiIndex.from_frame(C[key]))
        assert not w.isna().any().any()
        W = C[key + ["raga"]].copy()
        for c in w.columns:
            W[c] = w[c].values.astype(float)
        W["orig"] = C["cnn_full_D_s42"].values
        b, c, pm = bs.mcnemar_exact(W["TDMS-CNN|0"], W["orig"])
        rows.append(make_row("tonic", ds, "D", "retrained TDMS-CNN (seed 42) - original seed-42 run",
                             "TDMS-CNN retrained", "TDMS-CNN original", "42", "clip",
                             bs.bootstrap_accuracy(W, "mbid", "raga", "TDMS-CNN|0", "orig"),
                             float(one(rt, dataset=ds, fold="pooled").diff_points),
                             "tdms-cnn-checks/check2_retrain_vs_original.csv diff_points",
                             mcnemar_b=b, mcnemar_c=c, p_mcnemar=pm))
        for m in ("TDMS-CNN", "TDMS 1-NN MB", "TDMS 1-NN MKL"):
            for s in ("1", "-1", "3", "-3", "5", "-5"):
                a, b_ = f"{m}|{s}", f"{m}|0"
                bb, cc, pm = bs.mcnemar_exact(W[a], W[b_])
                rows.append(make_row("tonic", ds, "D", f"{m}: shift {s} bins - shift 0", f"{m}, shift {s}",
                                     f"{m}, shift 0", "42" if m == "TDMS-CNN" else "", "clip",
                                     bs.bootstrap_accuracy(W, "mbid", "raga", a, b_),
                                     float(one(curves, dataset=ds, method=m, shift=s).clip_acc_minus_s0),
                                     "tdms-cnn-checks/check2_shift_curves.csv clip_acc_minus_s0",
                                     mcnemar_b=bb, mcnemar_c=cc, p_mcnemar=pm))
    return rows, per


# ====================================================================== TRF
def trf_data():
    if "trf" in _CACHE:
        return _CACHE["trf"]
    idx = pd.read_csv(os.path.join(TRFPC, "clips_index.csv"))
    key = ["song_id", "clip_id"]
    m = _rc(os.path.join(TRF, "predictions_models.csv"))
    tp = _rc(os.path.join(TRFPC, "predictions_clips.csv"), dtype={"fold": str})
    tp = tp[tp.protocol == "S"]
    mj = _rc(os.path.join(MAJ, "predictions_clips.csv"), dtype={"fold": str})
    mj = mj[mj.protocol == "S4"].rename(columns={"model": "task"})
    tables = {}
    for task in ("thaat", "raga"):
        sel = (lambda t: t == "thaat") if task == "thaat" else (lambda t: t.str.startswith("raga:"))
        base = idx[key + ["raga", "thaat", "song_index"]].copy()
        cols = {}

        def add(df, name):
            df = df[sel(df.task)]
            assert not df.duplicated(key).any() and len(df) == len(base), name
            j = base[key].merge(df[key + ["correct", "true"]], on=key, how="left")
            assert not j.correct.isna().any()
            truth = base.thaat if task == "thaat" else base.raga
            assert (j.true.values == truth.values).all(), name
            cols[name] = j.correct.astype(float).values

        for meth in ("cnn", "linear"):
            for s in SEEDS:
                add(m[(m.method == meth) & (m.seed == s)], f"{meth}_s{s}")
        add(tp[tp.variant == "MB"], "tdms_mb")
        add(tp[tp.variant == "MKL"], "tdms_mkl")
        add(mj, "majumder")
        tables[task] = pd.concat([base, pd.DataFrame(cols)], axis=1)
    # song-level thaat votes
    tables["song"] = trf_song_table(idx)
    _CACHE["trf"] = tables
    return tables


def trf_song_votes(idx, method, seed):
    """Majority vote over a song's clips with a prediction; ties -> highest mean probability over the voting
    clips (the TRF run's rule). Probabilities read from the stored fold outputs."""
    setting = {"cnn": "cnn_wd1e-4_do0.3", "linear": "lin_wd1e-1"}[method]
    base = os.path.join(TRF, "thaat_fold_probabilities", setting, f"seed{seed}")
    out = []
    for k in range(5):
        z = np.load(os.path.join(base, f"fold{k}.npz"))
        met = json.load(open(os.path.join(base, f"fold{k}_metrics.json")))
        info = met["models"][0]
        assert info["model"] == "thaat"
        labels = np.array(info["labels"])
        ti, tpb = z["thaat|test_idx"], z["thaat|test_prob"]
        songs = idx.song_id.values[ti]
        test_songs = idx[idx.song_index == k].song_id.unique()
        for sid in test_songs:
            m = songs == sid
            true = idx[idx.song_id == sid].thaat.iloc[0]
            if not m.any():
                out.append({"song_id": sid, "pred": "NA", "true": true})
                continue
            P = tpb[m]
            votes = pd.Series(labels[P.argmax(1)]).value_counts()
            tied = votes.index[votes == votes.max()].tolist()
            if len(tied) > 1:
                means = {r: P[:, list(labels).index(r)].mean() for r in tied}
                pred = max(tied, key=lambda r: means[r])
            else:
                pred = tied[0]
            out.append({"song_id": sid, "pred": pred, "true": true})
    d = pd.DataFrame(out)
    d["correct"] = (d.pred == d.true).astype(int)
    return d


def trf_song_table(idx):
    songs = idx.drop_duplicates("song_id")[["song_id", "raga", "thaat", "song_index"]].reset_index(drop=True)
    cols = {}
    summ = pd.read_csv(os.path.join(TRF, "summary.csv"))
    for meth in ("cnn", "linear"):
        for s in SEEDS:
            d = trf_song_votes(idx, meth, s)
            j = songs.merge(d, on="song_id", how="left")
            assert not j.correct.isna().any() and (j.true == j.thaat).all()
            rep = float(one(summ, method=meth, seed=s, task="thaat", fold="pooled").song_acc)
            assert abs(100 * j.correct.mean() - rep) < TOL, (meth, s, 100 * j.correct.mean(), rep)
            cols[f"{meth}_s{s}"] = j.correct.astype(float).values
    ts = pd.read_csv(os.path.join(TRFPC, "predictions_songs.csv"))
    ts = ts[(ts.protocol == "S") & (ts.task == "thaat")]
    ms = pd.read_csv(os.path.join(MAJ, "predictions_songs.csv"))
    ms = ms[(ms.protocol == "S4") & (ms.model == "thaat")]
    for name, d in (("tdms_mb", ts[ts.variant == "MB"]), ("tdms_mkl", ts[ts.variant == "MKL"]),
                    ("majumder", ms)):
        assert not d.duplicated("song_id").any() and len(d) == len(songs), name
        j = songs.merge(d[["song_id", "true", "correct"]], on="song_id", how="left")
        assert (j.true == j.thaat).all()
        cols[name] = j.correct.astype(float).values
    return pd.concat([songs, pd.DataFrame(cols)], axis=1)


def trf_mean_over_thaats(T, a_col, b_col):
    """Rāga within thaat, mean over thaats: per (fold, thaat) cell clip accuracy, mean over the thaats per fold
    (cells empty in a draw are skipped), then mean over the 5 folds. Difference a - b with bootstrap draws."""
    units = bs.unit_frame(T, "song_id", "raga")
    W = bs.cached_counts(units[["song_id", "raga"]])
    T = T.assign(cell=T.song_index.astype(str) + "|" + T.thaat)
    cells = sorted(T.cell.unique())
    folds = np.array([int(c.split("|")[0]) for c in cells])
    uix = {u: i for i, u in enumerate(units.song_id)}
    cix = {c: i for i, c in enumerate(cells)}
    ui, ci = T.song_id.map(uix).values, T.cell.map(cix).values

    def stat(col):
        S, N = np.zeros((len(units), len(cells))), np.zeros((len(units), len(cells)))
        np.add.at(S, (ui, ci), T[col].values)
        np.add.at(N, (ui, ci), 1.0)

        def red(s, n):
            with np.errstate(invalid="ignore", divide="ignore"):
                acc = np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)
            per_fold = np.stack([np.nanmean(acc[..., folds == k], axis=-1) for k in range(5)], axis=-1)
            return 100 * per_fold.mean(axis=-1)

        return float(red(S.sum(0), N.sum(0))), red(W @ S, W @ N)

    ea, da = stat(a_col)
    if b_col is None:
        out = bs.summarise(ea, da)
        out["p_boot"] = np.nan
    else:
        eb, db = stat(b_col)
        out = bs.summarise(ea - eb, da - db)
        out.update(acc_a=ea, acc_b=eb)
    out.update(n_units=len(units), n_rows=len(T))
    return out


def trf_rep(sm, m, s, task, fold, col):
    """per-seed value from tdms-cnn-trf/summary.csv (reference methods have no seed)."""
    if m in ("cnn", "linear"):
        return float(one(sm, method=m, seed=s, task=task, fold=fold)[col])
    return float(one(sm[sm.seed.isna()], method=m, task=task, fold=fold)[col])


def sec_trf():
    rows, per = [], []
    D = trf_data()
    ss = _csv(os.path.join(TRF, "summary_seeds.csv"))
    sm = _csv(os.path.join(TRF, "summary.csv"))
    mc = _csv(os.path.join(TRF, "mcnemar.csv"))
    names = {"cnn": "TDMS-CNN", "linear": "Linear softmax", "tdms_mb": "TDMS 1-NN MB", "tdms_mkl": "TDMS 1-NN MKL",
             "majumder": "Majumder S4"}
    pairs = [("cnn", "tdms_mb"), ("cnn", "tdms_mkl"), ("cnn", "majumder"), ("cnn", "linear"),
             ("linear", "tdms_mb"), ("linear", "tdms_mkl")]
    measures = [  # (label, table, kind, summary_seeds task, column, summary.csv task, fold, column, mcnemar task)
        ("thaat, clip accuracy", "thaat", "pooled", "thaat", "clip_acc_pooled_mean", "thaat", "pooled", "clip_acc",
         "thaat"),
        ("thaat, song accuracy", "song", "pooled", "thaat", "song_acc_pooled_mean", "thaat", "pooled", "song_acc",
         None),
        ("raga within thaat, clips pooled over thaats", "raga", "pooled", "raga:pooled", "clip_acc_pooled_mean",
         "raga:pooled", "pooled", "clip_acc", "raga (pooled over thaats)"),
        ("raga within thaat, mean over thaats", "raga", "thaatmean", "raga:mean_over_thaats",
         "clip_acc_foldmean_mean", "raga:mean_over_thaats", "mean", "clip_acc", None)]

    def cols_of(m):
        return [f"{m}_s{s}" for s in SEEDS] if m in ("cnn", "linear") else [m]

    def rep_val(m, task, col):
        return float(one(ss, method=m, task=task)[col])

    def run(T, kind, a, b):
        T = T.assign(_A=T[a].mean(axis=1), **({"_B": T[b].mean(axis=1)} if b else {}))
        if kind == "pooled":
            return bs.bootstrap_accuracy(T, "song_id", "raga", "_A", "_B" if b else None)
        return trf_mean_over_thaats(T, "_A", "_B" if b else None)

    for label, tab, kind, st, scol, mt, mfold, mcol, mctask in measures:
        T = D[tab]
        lvl = "song" if tab == "song" else "clip"
        for m in names:
            res = run(T, kind, cols_of(m), None)
            rows.append(make_row("trf", "trf", "S4 song-disjoint", f"{names[m]}: {label}", names[m], "",
                                 seeds_str(SEEDS) if m in ("cnn", "linear") else "", lvl, res,
                                 rep_val(m, st, scol), f"tdms-cnn-trf/summary_seeds.csv {st} {scol}", metric=label))
        for a, b in pairs:
            res = run(T, kind, cols_of(a), cols_of(b))
            rep = rep_val(a, st, scol) - rep_val(b, st, scol)
            rows.append(make_row("trf", "trf", "S4 song-disjoint", f"{names[a]} - {names[b]}: {label}", names[a],
                                 names[b], seeds_str(SEEDS), lvl, res, rep,
                                 f"tdms-cnn-trf/summary_seeds.csv {st} {scol} (difference)", metric=label))
            for i, s in enumerate(SEEDS):
                ca = cols_of(a)[i]
                cb = cols_of(b)[i] if b in ("cnn", "linear") else cols_of(b)[0]
                res = run(T, kind, [ca], [cb])
                ra_ = trf_rep(sm, a, s, mt, mfold, mcol)
                rb_ = trf_rep(sm, b, s, mt, mfold, mcol)
                extra = {}
                if kind == "pooled":
                    bb, cc, pm = bs.mcnemar_exact(T[ca], T[cb])
                    extra = dict(mcnemar_b=bb, mcnemar_c=cc, p_mcnemar=pm)
                    if mctask is not None:
                        g = one(mc, method=a, seed=s, vs=b, task=mctask)
                        assert (bb, cc) == (int(g.b_method_only), int(g.c_vs_only)) and abs(pm - g.p_value) < 1e-12
                per.append(make_row("trf", "trf", "S4 song-disjoint", f"{names[a]} - {names[b]}: {label}", names[a],
                                    names[b], str(s), lvl, res, ra_ - rb_,
                                    f"tdms-cnn-trf/summary.csv {mt} {mfold} {mcol} (difference)", metric=label,
                                    **extra))
    return rows, per


SECTIONS = {"clip_comparisons": sec_clip, "extra_metrics": sec_extra, "ablations": sec_ablations,
            "onedim": sec_onedim, "drops": sec_drops, "recording_level": sec_recording, "tonic_checks": sec_tonic,
            "trf": sec_trf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sections", nargs="*", default=list(SECTIONS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.sections:
        f_main, f_seed = os.path.join(OUT, f"{name}.csv"), os.path.join(OUT, f"{name}_per_seed.csv")
        if not args.force and os.path.exists(f_main) and os.path.exists(f_seed):
            print(f"[skip] {name}: outputs exist")
            continue
        print(f"[run] {name}", flush=True)
        rows, per = SECTIONS[name]()
        check_rows(name, rows)
        check_rows(name + "_per_seed", per)
        mm = os.path.join(OUT, f"MISMATCH_{name}.txt")
        if os.path.exists(mm):
            os.remove(mm)
        pd.DataFrame(per, columns=None if per else pd.DataFrame(rows).columns).to_csv(f_seed + ".tmp", index=False)
        pd.DataFrame(rows).to_csv(f_main + ".tmp", index=False)
        os.replace(f_seed + ".tmp", f_seed)
        os.replace(f_main + ".tmp", f_main)
        print(f"[done] {name}: {len(rows)} rows, {len(per)} per-seed rows", flush=True)


if __name__ == "__main__":
    main()
