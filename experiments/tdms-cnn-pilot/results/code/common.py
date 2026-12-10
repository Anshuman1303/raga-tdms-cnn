"""Shared paths, data loading and metrics for the TDMS-CNN pilot.

Inputs (read-only):
  ../clip-leakage-compmusic/work/tdms_<ds>.npy       per-clip TDMS (N x 121 x 121 float64, NaN rows = no TDMS),
                                                      rows in clip_folds_<ds>.csv order (sorted by mbid, chunk_index)
  ../clip-leakage-compmusic/work/ok_index_<ds>.npy    row numbers of the clips with a TDMS (M of N)
  ../clip-leakage-compmusic/work/dist_<ds>_<v>.npy    M x M distance matrices (MKL, MB), rows/cols = ok_index order,
                                                      diagonal +inf
  ../clip-leakage-compmusic/results/clip_folds_<ds>.csv, tdms_clip_info.csv, predictions_tdms.csv
  <repo>/folds/folds_<ds>.csv                          (fold_album, fold_artist per recording)
  (paths relative to experiments/tdms-cnn-pilot/; work/ folders are written by the scripts, not stored)
"""
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))   # experiments/tdms-cnn-pilot
WORK = os.path.join(PKG, "work")
EXP = os.path.abspath(os.path.join(PKG, ".."))          # experiments/
REPO = os.path.abspath(os.path.join(EXP, ".."))         # repository root
CL = os.path.join(EXP, "clip-leakage-compmusic")
CL_WORK = os.path.join(CL, "work")
CL_RES = os.path.join(CL, "results")
REF_FOLDS = os.path.join(REPO, "folds")
OUT = os.path.join(PKG, "results")
TDMS_CODE = {"hmd": os.path.join(EXP, "tdms2016-reevaluation", "results", "code"),
             "cmd": os.path.join(EXP, "tdms2016-carnatic-reevaluation", "results", "code")}

DATASETS = ("hmd", "cmd")
PROTOCOL_COL = {"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}
KEY = ["mbid", "chunk_index"]


def tdms_module(ds):
    """reference TDMS functions (imported unchanged)."""
    p = os.path.join(TDMS_CODE[ds], "tdms_common.py")
    spec = importlib.util.spec_from_file_location(f"tdms_common_{ds}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clip_table(ds):
    """One row per clip, in tdms_<ds>.npy row order, with all fold columns and tdms_ok."""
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


def vote(df, score_col=None, tie="score"):
    """TDMS majority vote over each recording's clips that have a prediction (pred != '<none>').

    tie-break (tie='min'): the tied raga with the smallest mean of score_col (nearest-neighbour distance)
    over the clips that predict it, as in the clip-leakage run. A recording with no voting clip counts as
    incorrect. (Classifier votes: s04_stats.model_votes.)"""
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
            if tie == "min":
                pred = gv[gv.pred.isin(tied)].groupby("pred")[score_col].mean().idxmin()
            else:  # mean probability of each tied raga over all voting clips of the recording
                means = {r: np.mean([p[r] for p in gv[score_col]]) for r in tied}
                pred = max(tied, key=lambda r: means[r])
        else:
            pred = tied[0]
        out.append((mbid, true, pred, int(pred == true)))
    return pd.DataFrame(out, columns=["mbid", "true", "pred", "correct"])
