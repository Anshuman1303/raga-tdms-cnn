"""Shared paths, data loading, splits and metrics: TDMS-CNN and linear softmax on the TRF clips (S4 song folds).

Inputs (read-only):
  ../trf-pitch-control/results/clips_index.csv            1488 clips (song_id, clip_id, thaat, raga, song_index,
                                                          tdms_ok), the row order used everywhere below
  ../trf-pitch-control/results/tdms_clips.npz             per-clip TDMS, key "<song_id>__clip<clip_id>",
                                                          121 x 121 float64, post-processed (alpha 0.75,
                                                          Gaussian sigma 2 bins, L1); the 3 clips without a
                                                          TDMS have no key
  ../trf-pitch-control/results/predictions_clips.csv  TDMS 1-NN predictions (protocol S = S4 song folds)
  ../majumder2025-reevaluation/results/predictions_clips.csv   Majumder S4 predictions
  ../trf-pitch-control/cache/dist_<MKL|MB>.npy         1488 x 1488 distances
  ../tdms2016-reevaluation/results/code/tdms_common.py  (tdms_clips.npz and cache/ are written by the TRF
                                                          pitch-control code and are not stored here)
"""
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))   # experiments/tdms-cnn-trf
WORK = os.path.join(PKG, "work")
EXP = os.path.abspath(os.path.join(PKG, ".."))          # experiments/
REPO = os.path.abspath(os.path.join(EXP, ".."))         # repository root
TRF_PKG = os.path.join(EXP, "trf-pitch-control")
TRF_RES = os.path.join(TRF_PKG, "results")
TRF_CACHE = os.path.join(TRF_PKG, "cache")
# the TRF pitch control imports the Hindustani TDMS code (its reference_code/tdms/ is a copy of this folder)
TRF_REF_TDMS = os.path.join(EXP, "tdms2016-reevaluation", "results", "code", "tdms_common.py")
MAJ_RES = os.path.join(EXP, "majumder2025-reevaluation", "results")
OUT = os.path.join(PKG, "results")
LOCK = os.path.join(EXP, "gpu.lock")

NA = "NA"
N_FOLDS = 5
VAL_SEED = 2026  # validation-song draw: np.random.default_rng(VAL_SEED + fold), the same for every model and seed


def tdms_module():
    spec = importlib.util.spec_from_file_location("tdms_common_trf", TRF_REF_TDMS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clip_index():
    idx = pd.read_csv(os.path.join(TRF_RES, "clips_index.csv"))
    idx["key"] = [f"{s}__clip{c}" for s, c in zip(idx.song_id, idx.clip_id)]
    return idx


def thaats(idx):
    return sorted(idx.thaat.unique())


def splits(idx):
    """S4 song folds: test = songs with song_index == k. Validation = one training song per raga, drawn with
    default_rng(VAL_SEED + k) from the raga's training songs that have at least one clip (rows ordered by
    raga, then song_id). Training = the remaining training songs. Returns a per-clip array of roles per fold."""
    songs = idx.drop_duplicates("song_id")[["song_id", "raga", "song_index"]].sort_values(["raga", "song_id"])
    roles = {}
    for k in range(N_FOLDS):
        rng = np.random.default_rng(VAL_SEED + k)
        val = set()
        for raga, g in songs.groupby("raga", sort=True):
            cand = g[g.song_index != k].song_id.tolist()
            assert 2 <= len(cand) <= 4, raga  # songs without a full 30 s clip are not in clips_index
            val.add(cand[int(rng.integers(len(cand)))])
        r = np.where(idx.song_index.values == k, "test", np.where(idx.song_id.isin(val), "val", "train"))
        roles[k] = r
    return roles


def macro_f1_es(true, pred):
    """early-stopping metric (as the CompMusic recipe): macro-F1 over the classes present in true."""
    return 100 * f1_score(true, pred, average="macro", labels=np.unique(true), zero_division=0)


def metrics(yt, yp):
    """as the TRF pitch control: accuracy over all clips (NA = wrong); macro-F1 over the classes in
    y_true and y_pred, excluding the NA placeholder."""
    yt, yp = np.asarray(yt, dtype=object), np.asarray(yp, dtype=object)
    labs = sorted(set(yt) | (set(yp) - {NA}))
    return {"clip_acc": 100 * float(np.mean(yt == yp)),
            "macro_f1": 100 * float(f1_score(yt, yp, labels=labs, average="macro", zero_division=0))}


def mcnemar(x, y):
    """exact binomial McNemar, two-sided; b = x correct only, c = y correct only."""
    x, y = np.asarray(x), np.asarray(y)
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c else 1.0
    return b, c, float(p)
