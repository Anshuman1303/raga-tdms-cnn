"""Shared paths, settings and data loading for the TDMS nearest-neighbour baselines.

Inputs (read-only; paths relative to the repository root):
  experiments/tdms2016-reevaluation/results/code/tdms_common.py (HMD), experiments/tdms2016-carnatic-reevaluation/
      results/code/tdms_common.py (CMD)                                         ported TDMS functions
  experiments/clip-leakage-compmusic/work/tdms_<ds>.npy, ok_index_<ds>.npy     stored clip surfaces (not included;
                                                                               written by s02_tdms_clips.py there)
  folds/folds_<ds>.csv                                                         recording folds (D, E, F)
  experiments/clip-leakage-compmusic/results/clip_folds_<ds>.csv, tdms_clip_info.csv   clip table
  experiments/tdms2016-reevaluation/results/tdms_features.npz (HMD), experiments/tdms2016-carnatic-reevaluation/
      results/tdms_features.npz (CMD)                                          stored whole-recording surfaces (not
                                                                               included; written by 02_compute_tdms.py)
  experiments/tdms-cnn-pilot/results/predictions_tdms.csv, summary.csv         existing clip 1-NN results
  experiments/tdms-cnn-robustness/results/predictions_clips.csv.gz             TDMS-CNN clip predictions
  $COMPMUSIC_HOME/RagaDataset/<Hindustani|Carnatic>/                           pitch and tonic files
Large intermediate files (raw counts, neighbour lists) are written to experiments/tdms-cnn-nn-baselines/work/.
"""
import os

# BLAS threads: leave at least 4 of the 24 logical cores free. Must be set before numpy is imported.
N_THREADS = 16
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(N_THREADS))

import importlib.util  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))   # experiments/tdms-cnn-nn-baselines
WORK = os.path.join(PKG, "work")
EXP = os.path.abspath(os.path.join(PKG, ".."))          # experiments/
REPO = os.path.abspath(os.path.join(EXP, ".."))         # repository root
CL = os.path.join(EXP, "clip-leakage-compmusic")
CL_WORK = os.path.join(CL, "work")
CL_RES = os.path.join(CL, "results")
REF_FOLDS = os.path.join(REPO, "folds")
PILOT_RES = os.path.join(EXP, "tdms-cnn-pilot", "results")
ROB_RES = os.path.join(EXP, "tdms-cnn-robustness", "results")
REC_RES = {"hmd": os.path.join(EXP, "tdms2016-reevaluation", "results"),
           "cmd": os.path.join(EXP, "tdms2016-carnatic-reevaluation", "results")}
TDMS_CODE = {ds: os.path.join(REC_RES[ds], "code") for ds in REC_RES}
OUT = os.path.join(PKG, "results")

DATA_HOME = os.environ.get("COMPMUSIC_HOME", os.path.expanduser(os.path.join("~", "mir_datasets", "compmusic_raga")))
DATA_ROOT = {"hmd": os.path.join(DATA_HOME, "RagaDataset", "Hindustani"),
             "cmd": os.path.join(DATA_HOME, "RagaDataset", "Carnatic")}
CHUNK_SEC = 30
N_WORKERS = 16

DATASETS = ("hmd", "cmd")
PROTOCOLS = ("D", "E", "F")
PROTOCOL_COL = {"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}
DISTANCES = ("MKL", "MB")
REFSETS = ("test", "val")      # test: the four non-test folds; val: the three training folds of the
                               # test fold (v - 1) % 5 when the clip's fold v is its validation fold
K_GRID = (1, 3, 5, 7, 9, 15, 25)        # the specified grid
K_GRID_EXT = K_GRID + (35, 50, 75, 100)  # extended grid (the specified grid's best k was often 25, its edge)
K_MAX = max(K_GRID_EXT)
ALPHAS = (0.5, 0.75, 1.0)
SIGMAS = (1, 2, 3)
DEFAULT = (0.75, 2)
N_BOOT = 10000
BIG = np.finfo(np.float64).max  # an infinite MB distance kept as the largest finite distance


def setting_tag(alpha, sigma):
    return f"a{alpha:g}_s{sigma:g}"


def tdms_module(ds):
    """Reference TDMS functions, imported unchanged."""
    p = os.path.join(TDMS_CODE[ds], "tdms_common.py")
    spec = importlib.util.spec_from_file_location(f"tdms_common_{ds}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clip_table(ds):
    """One row per clip, in the stored surface row order (sorted by mbid, chunk_index),
    with the three protocol fold columns and tdms_ok."""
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


def rec_table(ds):
    """One row per recording, sorted by mbid, with the three protocol fold columns."""
    rf = pd.read_csv(os.path.join(REF_FOLDS, f"folds_{ds}.csv"))
    return rf.sort_values("mbid").reset_index(drop=True)


def label_map(ct):
    ragas = sorted(ct.raga_id.unique())
    return {r: i for i, r in enumerate(ragas)}, ragas
