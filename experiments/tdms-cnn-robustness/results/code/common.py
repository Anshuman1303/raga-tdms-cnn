"""Shared paths, data loading and metrics for the TDMS-CNN robustness runs (seeds, ablations, recording level).

Inputs (read-only):
  ../tdms-cnn-pilot/work/x_<ds>.npy                  network inputs (N x 120 x 120 float32, sqrt(14400 x) of the
                                                      torus-folded clip TDMS), rows in clip_folds_<ds>.csv order
  ../tdms-cnn-pilot/work/runs/<ds>/<p>/<setting>/seed42/   seed-42 runs of the selected settings (copied by
                                                      s01_copy_seed42.py)
  ../tdms-cnn-pilot/results/predictions_tdms.csv      clip-level TDMS 1-NN predictions (protocols D, E, F)
  ../clip-leakage-compmusic/results/clip_folds_<ds>.csv, tdms_clip_info.csv
  ../clip-leakage-compmusic/work/ok_index_<ds>.npy, <repo>/folds/folds_<ds>.csv
  ../tdms2016-reevaluation/results/predictions.csv, ../tdms2016-carnatic-reevaluation/results/predictions.csv
                                                      whole-recording TDMS 1-NN predictions
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))   # experiments/tdms-cnn-robustness
WORK = os.path.join(PKG, "work")
EXP = os.path.abspath(os.path.join(PKG, ".."))          # experiments/
REPO = os.path.abspath(os.path.join(EXP, ".."))         # repository root
PILOT_WORK = os.path.join(EXP, "tdms-cnn-pilot", "work")
PILOT_RES = os.path.join(EXP, "tdms-cnn-pilot", "results")
CL = os.path.join(EXP, "clip-leakage-compmusic")
CL_WORK = os.path.join(CL, "work")
CL_RES = os.path.join(CL, "results")
REF_FOLDS = os.path.join(REPO, "folds")
TDMS_REC = {"hmd": os.path.join(EXP, "tdms2016-reevaluation", "results", "predictions.csv"),
            "cmd": os.path.join(EXP, "tdms2016-carnatic-reevaluation", "results", "predictions.csv")}
OUT = os.path.join(PKG, "results")
LOCK = os.path.join(EXP, "gpu.lock")

DATASETS = ("hmd", "cmd")
PROTOCOLS = ("D", "E", "F")
PROTOCOL_COL = {"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}
SEEDS = (42, 142, 242)
SEL = {"cnn": "cnn_wd1e-4_do0.3", "linear": "lin_wd1e-1"}  # selected in the pilot (tdms-cnn-pilot/results/selection.csv)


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


def run_dir(ds, p, setting, seed):
    return os.path.join(WORK, "runs", ds, p, setting, f"seed{seed}")


def fmt_p(p):
    if p == 0:
        return "< 1e-300"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"
