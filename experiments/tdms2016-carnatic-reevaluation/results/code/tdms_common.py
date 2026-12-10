"""Shared helpers for the TDMS (Gulati et al., ISMIR 2016) re-evaluation.

The TDMS functions below are a line-by-line Python 3 port of the authors' released code:
  https://github.com/sankalpg/Library_PythonNew  commit 076b521c020c7d0afe7239f457dc9d67074b256d
  file melodyProcessing/phaseSpaceEmbedding.py
    getDelayCoordinates, getCentBinMapp, get2DRagaRepresentation, getPhaseSpaceEmbPitchSignal,
    BatchProcessGetPhaseSpaceEmbPitchSignal (feature parameters), ragaRecognitionPhaseSpaceKNN_V1
    (post-processing), KLD_symm, Bhattacharya.
Each ported function names its original. Loops are vectorised only where the result is
bit-identical (integer histogram counts); the arithmetic order of floating-point steps is kept.

Carnatic (CMD) run: copied from the team's Hindustani run (reference_code/). Only the dataset
layout code changed (load_index, locate_feature_files); the TDMS section below is unchanged.
"""
import json
import os

import numpy as np
import pandas as pd
import scipy.ndimage as ndimage

# ---------------------------------------------------------------- paths
LONG_PATH_PREFIX = "\\\\?\\"  # some feature paths exceed Windows MAX_PATH (260)

PKG_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RESULTS_DIR = os.path.join(PKG_DIR, "results")
CACHE_DIR = os.path.join(PKG_DIR, "cache")

PITCH_EXT = ".pitchSilIntrpPP"  # decided 2026-12-02 (authors' scripts use it; see DEVIATIONS.md)
TONIC_EXT = ".tonicFine"        # decided 2026-12-02

# ---------------------------------------------------------------- parameters
# Paper Table 1 "educated guess" config = authors' grid configs 940 (KLD_symm) and 943 (Bhattacharya)
# (experiments repo, MotifDiscovery/RagaRecognition/ISMIR_2016/ISMIR_2016_Table_Results/BestConfigs).
DELAY_TAP_S = 0.3     # tau, seconds; '.phasespace_300'
MIN_PITCH_HZ = 60     # getPhaseSpaceEmbPitchSignal(min_pitch=60) as called by the batch function
RESOLUTION = 10       # cents per bin (batch function: resolution=10)
RANGE_CENTS = (0, 1200)  # batch function: range_cents=(0, 1200)
OCT_FOLD = 1          # required: oct_fold=0 with range (0,1200) raises KeyError for c<0 or c>1200
COMPRESSION = 0.75    # alpha
SMOOTH_SIGMA = 2      # sigma, bins; scipy.ndimage.gaussian_filter defaults (mode='reflect', truncate=4.0)
NORMALIZE = 2         # 2 = divide by sum (L1)
EPS = 1e-15           # np.finfo(np.float).resolution, added in KLD_symm
SEED = 42


def long_path(p):
    p = os.path.abspath(p)
    if os.name == "nt" and not p.startswith(LONG_PATH_PREFIX):
        return LONG_PATH_PREFIX + p
    return p


def strip_long_path(p):
    return p[len(LONG_PATH_PREFIX):] if p.startswith(LONG_PATH_PREFIX) else p


# ---------------------------------------------------------------- dataset index
def load_index(data_root):
    """Read _info_/path_mbid_ragaid.json and the raga-name mapping; derive album and artist IDs.

    Index path layout (CMD): RagaDataset/Carnatic/audio/<raga_id>/<artist>/<album>/<recording>/<recording>
    (HMD had one component fewer: .../<album>/<recording>_<mbid>).
      artist_id = path component 4 (artist folder)
      album_id  = '<artist>/<album>' (components 4 and 5; album folder names alone are not unique
                  across artists). Same rule as the Hindustani run.
    """
    info = os.path.join(data_root, "_info_")
    idx = json.load(open(os.path.join(info, "path_mbid_ragaid.json"), encoding="utf-8"))
    names = json.load(open(os.path.join(info, "ragaId_to_ragaName_mapping.json"), encoding="utf-8"))
    rows = []
    for key, v in idx.items():
        parts = v["path"].split("/")
        assert len(parts) == 8 and parts[2] == "audio", v["path"]
        assert key == v["mbid"] and parts[3] == v["ragaid"] and parts[6] == parts[7], v["path"]
        rows.append({
            "mbid": v["mbid"],
            "raga_id": v["ragaid"],
            "raga_name": names[v["ragaid"]],
            "album_id": parts[4] + "/" + parts[5],
            "artist_id": parts[4],
            "index_path": v["path"],
        })
    return pd.DataFrame(rows).sort_values("mbid").reset_index(drop=True)


def locate_feature_files(data_root, mbids, exts):
    """Map each MBID to its feature files.

    CMD feature file names do not contain the MBID (HMD's did, so the Hindustani run matched the
    MBID suffix of the basename). Here each file is located from the MBID's index path:
      features/<raga_id>/<artist>/<album>/<recording>/<recording><ext>
    Asserted: for every extension, the set of <ext> files under features/ equals the set of
    index-derived paths (one file per index entry, none left over), and each requested file exists."""
    info = os.path.join(data_root, "_info_")
    idx = json.load(open(os.path.join(info, "path_mbid_ragaid.json"), encoding="utf-8"))
    feat = os.path.abspath(os.path.join(data_root, "features"))
    base = {m: os.path.join(feat, *v["path"].split("/")[3:]) for m, v in idx.items()}
    assert len(set(base.values())) == len(base)
    on_disk = {e: set() for e in exts}
    for dp, _, fns in os.walk(long_path(feat)):
        for fn in fns:
            for e in exts:
                if fn.endswith(e):
                    on_disk[e].add(os.path.join(strip_long_path(dp), fn[: -len(e)]))
    out = {}
    for e in exts:
        assert on_disk[e] == set(base.values()), (e, len(on_disk[e]), len(base))
        for m in mbids:
            f = base[m] + e
            assert os.path.isfile(long_path(f)), (m, e, f)
            out.setdefault(m, {})[e] = f
    return out


# ---------------------------------------------------------------- TDMS (ported)
def read_pitch(path):
    """Equivalent of np.loadtxt(pitch_file) (2 tab-separated float columns), faster.
    float_precision='round_trip' gives correctly rounded doubles, as np.loadtxt does."""
    return pd.read_csv(long_path(path), sep="\t", header=None, dtype=np.float64,
                       float_precision="round_trip").values


def get_delay_coordinates(inp, m, t):
    """Port of getDelayCoordinates(inp, m, t)."""
    assert isinstance(t, int)
    t_delay = (m - 1) * t
    n = len(inp)
    out = np.zeros((n - t_delay, m))
    for ii in range(m):
        out[:, ii] = inp[t_delay - (ii * t): n - (ii * t)]
    return out


def get_cent_bin_mapp(range_cents=(-1200, 3600), resolution=10, oct_fold=0):
    """Port of getCentBinMapp. Returns (dict cents->bin, unique bins)."""
    mapp = {}
    bins = []
    if oct_fold == 1:
        range_cents = (0, 1199)
    for r in range(range_cents[0], range_cents[1] + 1):
        b = int(-1 * range_cents[0] / float(resolution)) + int(np.round(r / float(resolution)))
        mapp[r] = b
        bins.append(b)
    return mapp, np.unique(np.array(bins))


def get_2d_raga_representation(delay_coord, tonic, resolution=10, range_cents=(-1200, 3600), oct_fold=0):
    """Port of get2DRagaRepresentation (oct_fold=1 branch), vectorised.

    Original per row d:  x = int(1200*np.log2(d[0]/tonic)) % 1200 ; mtx[mapp[x], mapp[y]] += 1
    int() truncates toward zero; Python % with a positive modulus is non-negative, as np.mod is.
    """
    assert oct_fold == 1
    mapp, bins = get_cent_bin_mapp(range_cents, resolution, oct_fold)
    lut = np.array([mapp[r] for r in range(0, 1200)], dtype=np.int64)
    cx = np.trunc(1200 * np.log2(delay_coord[:, 0] / tonic)).astype(np.int64) % 1200
    cy = np.trunc(1200 * np.log2(delay_coord[:, 1] / tonic)).astype(np.int64) % 1200
    nb = len(bins)
    flat = lut[cx] * nb + lut[cy]
    mtx = np.bincount(flat, minlength=nb * nb).reshape(nb, nb).astype(np.float64)
    return mtx


def phase_space_emb_pitch_signal(time_pitch, tonic, delay_tap=DELAY_TAP_S, min_pitch=MIN_PITCH_HZ,
                                 resolution=RESOLUTION, range_cents=RANGE_CENTS, oct_fold=OCT_FOLD):
    """Port of getPhaseSpaceEmbPitchSignal (without file I/O). Returns (raw surface, info)."""
    hop_size = time_pitch[1, 0] - time_pitch[0, 0]
    delay_frames = int(np.round(delay_tap / hop_size))
    delay_coord = get_delay_coordinates(time_pitch[:, 1], 2, delay_frames)
    ind_sil1 = np.where(delay_coord[:, 0] < min_pitch)[0]
    ind_sil2 = np.where(delay_coord[:, 1] < min_pitch)[0]
    ind_sil = np.unique(np.append(ind_sil1, ind_sil2))
    n_pairs_total = delay_coord.shape[0]
    delay_coord = np.delete(delay_coord, ind_sil, axis=0)
    mtx = get_2d_raga_representation(delay_coord, tonic, resolution=resolution,
                                     range_cents=range_cents, oct_fold=oct_fold)
    info = {"hop_s": float(hop_size), "tau_frames": delay_frames, "n_frames": int(time_pitch.shape[0]),
            "n_pairs_total": int(n_pairs_total), "n_pairs_kept": int(delay_coord.shape[0])}
    return mtx, info


def post_process(mtx, compression=COMPRESSION, smooth_gauss_sigma=SMOOTH_SIGMA, normalize=NORMALIZE):
    """Port of the pre-processing block of ragaRecognitionPhaseSpaceKNN_V1."""
    if compression > 0:
        mtx = np.power(mtx, compression)
    if smooth_gauss_sigma > 0:
        mtx = ndimage.gaussian_filter(mtx, smooth_gauss_sigma)
    if normalize > 0:
        if normalize == 1:
            mtx = mtx / float(np.max(mtx))
        elif normalize == 2:
            mtx = mtx / np.sum(mtx)
        else:
            raise ValueError("normalize")
    return mtx


def kld_symm(mtx1, mtx2):
    """Port of KLD_symm (note: mean over cells, and eps always added)."""
    mtx1 = mtx1 + EPS
    mtx2 = mtx2 + EPS
    out = mtx1 * np.log(mtx1 / mtx2) + mtx2 * np.log(mtx2 / mtx1)
    return np.mean(out)


def bhattacharya(mtx1, mtx2):
    """Port of Bhattacharya."""
    mtx1 = mtx1 / np.sum(mtx1)
    mtx2 = mtx2 / np.sum(mtx2)
    return -np.log(np.sum(np.sqrt(mtx1 * mtx2)))


DISTANCES = {"MKL": kld_symm, "MB": bhattacharya}
