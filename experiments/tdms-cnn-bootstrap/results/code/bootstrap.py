"""Recording-clustered (cluster) bootstrap for accuracy differences, with rāga-stratified resampling.

Method (fixed, so that other analyses can reproduce it exactly):
  * Unit of resampling: the recording (the song for TRF). All clips of a unit stay together.
  * Units are sorted by (stratum, unit id). Strata are taken in sorted order. For each of the n_boot draws and
    each stratum with n_s units, n_s units are drawn with replacement from that stratum
    (rng.integers(0, n_s, size=(n_boot, n_s)), one call per stratum, in stratum order), with
    rng = numpy.random.default_rng(seed), seed 0, restarted for every call of draw_counts. Every comparison
    on the same set of units therefore uses the same draws.
  * Statistic on a draw: pooled accuracy over all clips of the drawn units (each unit counted as often as it
    was drawn; clip-weighted), or the unit-averaged accuracy (mean over drawn units of each unit's own
    accuracy). For a difference, both accuracies are computed on the same draw.
  * Interval: 95% percentile interval of the draws (numpy.percentile, linear interpolation).
  * Two-sided bootstrap p = min(1, 2 * min(share of draws <= 0, share of draws >= 0)).
    p == 0 means that no draw reached zero (reported as p < 1e-4 for 10,000 draws).

Correctness columns may be 0/1 or a seed mean (share of seeds correct, in [0, 1]); the pooled accuracy of
the seed-mean column equals the mean over seeds of the per-seed pooled accuracies when every seed is scored on
the same clips.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

N_BOOT = 10_000
SEED = 0


# ------------------------------------------------------------------ units and draws
def unit_frame(df, unit, stratum):
    """One row per unit, sorted by (stratum, unit). Checks that every unit has a single stratum."""
    u = df.groupby(unit, sort=False)[stratum].agg(["first", "nunique"])
    if (u["nunique"] != 1).any():
        raise ValueError(f"some units have more than one {stratum!r}")
    u = u.rename(columns={"first": stratum}).drop(columns="nunique").reset_index()
    return u.sort_values([stratum, unit], kind="mergesort").reset_index(drop=True)


def draw_counts(strata, n_boot=N_BOOT, seed=SEED):
    """Multiplicity matrix W (n_boot x n_units, float64): W[b, i] = times unit i is drawn in draw b.
    `strata` is the per-unit stratum label in unit order (units sorted by stratum, then id)."""
    strata = np.asarray(strata)
    n = len(strata)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, n), dtype=np.float64)
    rows = np.arange(n_boot)[:, None]
    for s in sorted(pd.unique(strata)):
        members = np.flatnonzero(strata == s)
        pick = rng.integers(0, len(members), size=(n_boot, len(members)))
        np.add.at(W, (np.broadcast_to(rows, pick.shape), members[pick]), 1.0)
    return W


_W_CACHE = {}


def cached_counts(units, n_boot=N_BOOT, seed=SEED):
    """draw_counts for a unit_frame, cached on (unit ids, strata, n_boot, seed)."""
    key = (tuple(units.iloc[:, 0]), tuple(units.iloc[:, 1]), n_boot, seed)
    if key not in _W_CACHE:
        _W_CACHE[key] = draw_counts(units.iloc[:, 1].values, n_boot, seed)
    return _W_CACHE[key]


# ------------------------------------------------------------------ summaries
def summarise(estimate, draws, ci=95.0):
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.percentile(draws, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    p = min(1.0, 2.0 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0))))
    return {"estimate": float(estimate), "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": p}


def fmt_p_boot(p, n_boot=N_BOOT):
    if p == 0:
        return f"< {1 / n_boot:.0e}".replace("e-0", "e-")
    return f"{p:.4f}" if p >= 1e-3 else f"{p:.1e}"


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test on paired 0/1 vectors: b = a only correct, c = b only correct."""
    a, b = np.asarray(a).astype(int), np.asarray(b).astype(int)
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return n01, n10, p


# ------------------------------------------------------------------ main entry point
def bootstrap_accuracy(df, unit, stratum, col_a, col_b=None, level="pooled", n_boot=N_BOOT, seed=SEED,
                       return_draws=False):
    """Cluster bootstrap of an accuracy (col_b None) or of the difference acc(col_a) - acc(col_b), in points.

    df       one row per clip (or one row per recording for recording-level accuracy), with columns
             `unit` (recording id), `stratum` (rāga) and the correctness columns (0/1 or seed means).
    level    'pooled'    : clip-weighted accuracy over all rows of the drawn units (the reported clip accuracy);
             'unit_mean' : mean over drawn units of each unit's own accuracy (recording-averaged accuracy).
    Returns dict: estimate, ci_lo, ci_hi, p_boot (for a single accuracy p_boot is not meaningful and set to NaN),
    n_units, n_rows; with return_draws also 'draws'.
    """
    cols = [col_a] + ([col_b] if col_b is not None else [])
    if df[cols].isna().any().any():
        raise ValueError("missing correctness values")
    units = unit_frame(df, unit, stratum)
    W = cached_counts(units[[unit, stratum]], n_boot, seed)
    g = df.groupby(unit, sort=False)[cols].agg(["sum", "count"])
    g = g.reindex(units[unit].values)

    def acc_of(col):
        s = g[(col, "sum")].values.astype(float)
        n = g[(col, "count")].values.astype(float)
        if level == "pooled":
            return 100 * s.sum() / n.sum(), 100 * (W @ s) / (W @ n)
        if level == "unit_mean":
            r = s / n
            return 100 * r.mean(), 100 * (W @ r) / W.sum(axis=1)
        raise ValueError(level)

    est_a, d_a = acc_of(col_a)
    if col_b is None:
        out = summarise(est_a, d_a)
        out["p_boot"] = np.nan
        draws = d_a
    else:
        est_b, d_b = acc_of(col_b)
        draws = d_a - d_b
        out = summarise(est_a - est_b, draws)
        out["acc_a"], out["acc_b"] = float(est_a), float(est_b)
    out["n_units"], out["n_rows"] = len(units), len(df)
    if return_draws:
        out["draws"] = draws
    return out


# ------------------------------------------------------------------ macro-F1
def macro_f1_unit_counts(df, unit, units, true_col, pred_col, labels):
    """Per-unit class counts for macro-F1 over `labels` (the rāgas present in the test clips; a prediction
    outside `labels`, such as '<none>' for a clip without input, counts only as a miss).
    Returns arrays (n_units x C): true positives, predicted counts, true counts."""
    lab_index = {l: i for i, l in enumerate(labels)}
    u_index = {u: i for i, u in enumerate(units[unit].values)}
    ui = df[unit].map(u_index).values
    ti = df[true_col].map(lab_index).values
    pi = df[pred_col].map(lab_index).values  # NaN where outside labels
    n, C = len(units), len(labels)
    tp, pc, tc = np.zeros((n, C)), np.zeros((n, C)), np.zeros((n, C))
    np.add.at(tc, (ui, ti.astype(int)), 1.0)
    ok = ~pd.isna(pi)
    np.add.at(pc, (ui[ok], pi[ok].astype(int)), 1.0)
    hit = ok & (pi == ti)
    np.add.at(tp, (ui[hit], ti[hit].astype(int)), 1.0)
    return tp, pc, tc


def macro_f1_from_counts(tp, pc, tc):
    """macro-F1 (points) from summed counts; works on (C,) or (n_boot, C) arrays. zero_division -> 0."""
    den = pc + tc
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return 100 * f1.mean(axis=-1)


def bootstrap_macro_f1(df, unit, stratum, true_col, preds_a, preds_b=None, n_boot=N_BOOT, seed=SEED):
    """Cluster bootstrap of macro-F1 (mean over the prediction columns in preds_a, e.g. seeds) or of the
    difference to the mean over preds_b. Labels = rāgas present in df[true_col]."""
    units = unit_frame(df, unit, stratum)
    W = cached_counts(units[[unit, stratum]], n_boot, seed)
    labels = sorted(df[true_col].unique())

    def f1_of(cols):
        est, draws = [], []
        for c in cols:
            tp, pc, tc = macro_f1_unit_counts(df, unit, units, true_col, c, labels)
            est.append(macro_f1_from_counts(tp.sum(0), pc.sum(0), tc.sum(0)))
            draws.append(macro_f1_from_counts(W @ tp, W @ pc, W @ tc))
        return float(np.mean(est)), np.mean(draws, axis=0)

    ea, da = f1_of(preds_a)
    if preds_b is None:
        out = summarise(ea, da)
        out["p_boot"] = np.nan
    else:
        eb, db = f1_of(preds_b)
        out = summarise(ea - eb, da - db)
        out["acc_a"], out["acc_b"] = ea, eb
    out["n_units"], out["n_rows"] = len(units), len(df)
    return out
