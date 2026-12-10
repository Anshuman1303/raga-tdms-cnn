"""Shared paths, data loading and metrics for the TDMS-CNN follow-up checks
(check 1: 1-D pitch-distribution inputs; check 2: robustness to tonic errors).

Inputs (read-only):
  ../tdms-cnn-pilot/work/x_<ds>.npy                   network inputs (N x 120 x 120 float32, sqrt(14400 x) of the
                                                       torus-folded clip TDMS), rows in clip_folds_<ds>.csv order
  ../tdms-cnn-robustness/work/runs/<ds>/<p>/cnn_wd1e-4_do0.3/seed<s>/   full TDMS-CNN runs, seeds 42 (pilot's run,
                                                       copied there), 142, 242
  ../clip-leakage-compmusic/work/tdms_<ds>.npy        per-clip TDMS (N x 121 x 121 float64, NaN rows = no TDMS)
  ../clip-leakage-compmusic/work/ok_index_<ds>.npy, dist_<ds>_<v>.npy
  ../clip-leakage-compmusic/results/clip_folds_<ds>.csv, tdms_clip_info.csv, distance_check.csv
  ../tdms-cnn-pilot/results/predictions_tdms.csv, summary.csv
  <repo>/folds/folds_<ds>.csv
  $COMPMUSIC_HOME/RagaDataset/{Hindustani,Carnatic}  pitch and tonic files (check 1 pitch histograms only)
"""
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))   # experiments/tdms-cnn-checks
WORK = os.path.join(PKG, "work")
EXP = os.path.abspath(os.path.join(PKG, ".."))          # experiments/
REPO = os.path.abspath(os.path.join(EXP, ".."))         # repository root
PILOT_WORK = os.path.join(EXP, "tdms-cnn-pilot", "work")
PILOT_RES = os.path.join(EXP, "tdms-cnn-pilot", "results")
ROB_WORK = os.path.join(EXP, "tdms-cnn-robustness", "work")
ROB_RES = os.path.join(EXP, "tdms-cnn-robustness", "results")
CL = os.path.join(EXP, "clip-leakage-compmusic")
CL_WORK = os.path.join(CL, "work")
CL_RES = os.path.join(CL, "results")
REF_FOLDS = os.path.join(REPO, "folds")
OUT = os.path.join(PKG, "results")
LOCK = os.path.join(EXP, "gpu.lock")
TDMS_CODE = {"hmd": os.path.join(EXP, "tdms2016-reevaluation", "results", "code"),
             "cmd": os.path.join(EXP, "tdms2016-carnatic-reevaluation", "results", "code")}
DATA_HOME = os.environ.get("COMPMUSIC_HOME", os.path.expanduser(os.path.join("~", "mir_datasets", "compmusic_raga")))
DATA_ROOT = {"hmd": os.path.join(DATA_HOME, "RagaDataset", "Hindustani"),
             "cmd": os.path.join(DATA_HOME, "RagaDataset", "Carnatic")}

DATASETS = ("hmd", "cmd")
PROTOCOLS = ("D", "E", "F")
PROTOCOL_COL = {"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}
SEEDS = (42, 142, 242)
CNN2D = "cnn_wd1e-4_do0.3"  # selected TDMS-CNN setting (pilot)
N_BINS = 120


def tdms_module(ds):
    """reference TDMS functions of the clip-leakage run (imported unchanged)."""
    p = os.path.join(TDMS_CODE[ds], "tdms_common.py")
    spec = importlib.util.spec_from_file_location(f"tdms_common_{ds}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clip_table(ds):
    """One row per clip, in x_<ds>.npy row order, with all fold columns and tdms_ok."""
    cf = pd.read_csv(os.path.join(CL_RES, f"clip_folds_{ds}.csv"))
    rf = pd.read_csv(os.path.join(REF_FOLDS, f"folds_{ds}.csv"))
    info = pd.read_csv(os.path.join(CL_RES, "tdms_clip_info.csv"))
    info = info[info.dataset == ds].reset_index(drop=True)
    assert list(zip(cf.mbid, cf.chunk_index)) == list(zip(info.mbid, info.chunk_index))
    m = cf.merge(rf[["mbid", "fold_recording", "fold_album", "fold_artist"]], on="mbid", how="left",
                 suffixes=("", "_ref"), validate="many_to_one")
    assert len(m) == len(cf) and list(m.mbid) == list(cf.mbid)
    assert (m.fold_recording == m.fold_recording_ref).all()
    m = m.drop(columns="fold_recording_ref")
    m["tdms_ok"] = info.tdms_ok.values
    ok = np.load(os.path.join(CL_WORK, f"ok_index_{ds}.npy"))
    assert np.array_equal(ok, np.flatnonzero(m.tdms_ok.values == 1))
    return m, ok


def label_map(ct):
    ragas = sorted(ct.raga_id.unique())
    return {r: i for i, r in enumerate(ragas)}, ragas


def split(ct, protocol, k):
    """test fold k, validation fold (k + 1) % 5, training = the other three; clips with a TDMS only.
    Asserted: no recording (and, for E / F, no album / artist) in more than one of the three parts."""
    fold = ct[PROTOCOL_COL[protocol]].values
    okm = ct.tdms_ok.values == 1
    kv = (k + 1) % 5
    tr = np.flatnonzero(okm & (fold != k) & (fold != kv))
    va = np.flatnonzero(okm & (fold == kv))
    te = np.flatnonzero(okm & (fold == k))
    group = {"D": "mbid", "E": "album_id", "F": "artist_id"}[protocol]
    for col in sorted({"mbid", group}):
        g = [set(ct[col].values[v]) for v in (tr, va, te)]
        assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2]), f"{col} shared between splits"
    return tr, va, te, kv


def macro_f1(true, pred):
    """sklearn macro-F1 over the ragas present in the test clips (as in the clip-leakage run)."""
    return 100 * f1_score(true, pred, average="macro", labels=np.unique(true), zero_division=0)


def mcnemar(x, y):
    """exact binomial McNemar, two-sided; b = x correct only, c = y correct only."""
    x, y = np.asarray(x), np.asarray(y)
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c else 1.0
    return b, c, float(p)


def model_votes(df, scores, lab):
    """Classifier majority vote over each recording's clips with a prediction; ties -> the tied raga with the
    highest mean probability over the recording's voting clips (pilot / robustness rule)."""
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


def nn_votes(df, dist_col):
    """1-NN majority vote; ties -> the tied raga with the smallest mean nearest-neighbour distance over the
    clips that predict it (pilot rule)."""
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
            pred = gv[gv.pred.isin(tied)].groupby("pred")[dist_col].mean().idxmin()
        else:
            pred = tied[0]
        out.append((mbid, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["mbid", "true", "pred", "correct"])


def msd(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else float("nan"))


def fmt_p(p):
    if p == 0:
        return "< 1e-300"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"
