"""Step 3: 1-NN evaluation under protocols A-F.

Usage:
  python 03_evaluate.py gate   # protocol A only, writes gate_A.json (run A first)
  python 03_evaluate.py all    # protocols A-F; refuses to run unless gate_A.json says pass
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

import tdms_common as T

stage = sys.argv[1]
assert stage in ("gate", "all")
GATE_THRESHOLD = 84.0  # CMD gate: continue if MKL or MB reaches 84.0%
PAPER_LOO = 86.7       # paper's reported CMD LOO value (Table 1, MKL and MB)

folds = pd.read_csv(os.path.join(T.RESULTS_DIR, "folds_cmd.csv"))
mbids = folds.mbid.tolist()
n = len(mbids)
feats = np.load(os.path.join(T.RESULTS_DIR, "tdms_features.npz"))
S = [feats[m] for m in mbids]
raga = folds.raga_id.values
album = folds.album_id.values
artist = folds.artist_id.values


# ------------------------------------------------ distance matrices (as ragaRecognitionPhaseSpaceKNN_V1)
def distance_matrix(variant):
    path = os.path.join(T.CACHE_DIR, f"dist_{variant}.npy")
    if os.path.exists(path):
        D = np.load(path)
        if D.shape == (n, n):
            return D
    f = T.DISTANCES[variant]
    D = np.full((n, n), np.inf)
    for ii in range(n):
        for jj in range(ii + 1, n):
            D[ii, jj] = f(S[ii], S[jj])
            D[jj, ii] = D[ii, jj]
    np.save(path, D)
    return D


t0 = time.time()
DIST = {v: distance_matrix(v) for v in ("MKL", "MB")}
for v, D in DIST.items():
    off = D[~np.eye(n, dtype=bool)]
    assert np.all(np.isfinite(off)), f"non-finite {v} distances"
print(f"distance matrices ready in {time.time() - t0:.1f}s")


# ------------------------------------------------ protocols: reference mask and fold label per test item
def protocol_masks(p):
    """Yield (test index, fold label, boolean reference mask)."""
    idx = np.arange(n)
    for i in range(n):
        if p == "A":
            yield i, mbids[i], idx != i
        elif p == "B":
            yield i, album[i], album != album[i]
        elif p == "C":
            yield i, artist[i], artist != artist[i]
        else:
            col = {"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}[p]
            f = folds[col].values
            yield i, int(f[i]), f != f[i]


def run_protocol(p, variant):
    D = DIST[variant]
    rng = np.random.default_rng(T.SEED)
    rows = []
    for i, fold, ref in protocol_masks(p):
        assert not ref[i]
        ref_idx = np.flatnonzero(ref)
        d = D[i, ref_idx]
        best = d.min()
        cands = ref_idx[d == best]
        j = int(cands[0]) if len(cands) == 1 else int(rng.choice(cands))  # the evaluation protocol tie rule
        rows.append({
            "mbid": mbids[i], "true_raga": raga[i], "protocol": p, "variant": variant, "fold": fold,
            "predicted_raga": raga[j], "nn_mbid": mbids[j], "nn_distance": float(D[i, j]),
            "correct": int(raga[j] == raga[i]),
            "raga_in_reference": int(np.any(raga[ref_idx] == raga[i])),
            "n_reference": int(len(ref_idx)), "n_tied_at_min": int(len(cands)),
        })
    return pd.DataFrame(rows)


def acc(df):
    return 100.0 * df.correct.mean()


def macro_f1(df):
    return 100.0 * f1_score(df.true_raga, df.predicted_raga, average="macro", zero_division=0)


protocols = ["A"] if stage == "gate" else ["A", "B", "C", "D", "E", "F"]
if stage == "all":
    gate = json.load(open(os.path.join(T.RESULTS_DIR, "gate_A.json")))
    if not gate["pass"]:
        sys.exit("Gate (protocol A) failed: stop and check the reproduction.")

preds = pd.concat([run_protocol(p, v) for p in protocols for v in ("MKL", "MB")], ignore_index=True)

if stage == "gate":
    a = {v: acc(preds[(preds.protocol == "A") & (preds.variant == v)]) for v in ("MKL", "MB")}
    gate = {"protocol": "A (leave-one-out)", "accuracy_MKL": a["MKL"], "accuracy_MB": a["MB"],
            "paper_value": PAPER_LOO, "threshold": GATE_THRESHOLD,
            "pass": bool(max(a.values()) >= GATE_THRESHOLD),
            "n_correct_MKL": int(preds[(preds.variant == "MKL")].correct.sum()),
            "n_correct_MB": int(preds[(preds.variant == "MB")].correct.sum()),
            "n_test": n, "n_tied_predictions": int((preds.n_tied_at_min > 1).sum())}
    json.dump(gate, open(os.path.join(T.RESULTS_DIR, "gate_A.json"), "w"), indent=2)
    preds.to_csv(os.path.join(T.CACHE_DIR, "predictions_A_gate.csv"), index=False)
    print(json.dumps(gate, indent=2))
    sys.exit(0)

# A must reproduce the gate run exactly
gate_preds = pd.read_csv(os.path.join(T.CACHE_DIR, "predictions_A_gate.csv"))
a_now = preds[preds.protocol == "A"].reset_index(drop=True)
assert (a_now.nn_mbid.values == gate_preds.nn_mbid.values).all(), "protocol A differs from gate run"

preds.to_csv(os.path.join(T.RESULTS_DIR, "predictions.csv"), index=False)

# ------------------------------------------------ summary (pooled + per fold for D-F)
summ = []
for p in protocols:
    for v in ("MKL", "MB"):
        df = preds[(preds.protocol == p) & (preds.variant == v)]
        seen = df[df.raga_in_reference == 1]
        row = {"protocol": p, "variant": v, "fold": "pooled", "accuracy": acc(df), "macro_f1": macro_f1(df),
               "n_test": len(df), "n_correct": int(df.correct.sum()),
               "fold_mean": np.nan, "fold_sd": np.nan,
               "n_unseen_raga": int((df.raga_in_reference == 0).sum()),
               "accuracy_seen_raga": acc(seen), "n_test_seen_raga": len(seen),
               "n_tied_predictions": int((df.n_tied_at_min > 1).sum())}
        if p in ("D", "E", "F"):
            fa = []
            for k in range(5):
                dk = df[df.fold == k]
                sk = dk[dk.raga_in_reference == 1]
                fa.append(acc(dk))
                summ.append({"protocol": p, "variant": v, "fold": str(k), "accuracy": acc(dk),
                             "macro_f1": macro_f1(dk), "n_test": len(dk), "n_correct": int(dk.correct.sum()),
                             "fold_mean": np.nan, "fold_sd": np.nan,
                             "n_unseen_raga": int((dk.raga_in_reference == 0).sum()),
                             "accuracy_seen_raga": acc(sk), "n_test_seen_raga": len(sk),
                             "n_tied_predictions": int((dk.n_tied_at_min > 1).sum())})
            row["fold_mean"] = float(np.mean(fa))
            row["fold_sd"] = float(np.std(fa, ddof=1))
        summ.append(row)
summary = pd.DataFrame(summ)
summary.to_csv(os.path.join(T.RESULTS_DIR, "summary.csv"), index=False)

# ------------------------------------------------ unseen-raga counts (variant independent), C and F
uns = []
base = preds[preds.variant == "MKL"]
for p in ("C", "F"):
    df = base[base.protocol == p]
    g = df.groupby("fold").agg(n_test=("mbid", "size"),
                               n_unseen_raga=("raga_in_reference", lambda s: int((s == 0).sum())))
    for fold, r in g.iterrows():
        if p == "F" or r.n_unseen_raga > 0:
            uns.append({"protocol": p, "fold": fold, "n_test": int(r.n_test), "n_unseen_raga": int(r.n_unseen_raga)})
    uns.append({"protocol": p, "fold": "total", "n_test": len(df),
                "n_unseen_raga": int((df.raga_in_reference == 0).sum())})
pd.DataFrame(uns).to_csv(os.path.join(T.RESULTS_DIR, "unseen_raga.csv"), index=False)

# ------------------------------------------------ contamination (variant independent)
cont = []
for p in ["A", "B", "C", "D", "E", "F"]:
    recs = []
    for i, fold, ref in protocol_masks(p):
        recs.append({"fold": fold, "same_album": bool(np.any(album[ref] == album[i])),
                     "same_artist": bool(np.any(artist[ref] == artist[i]))})
    r = pd.DataFrame(recs)
    groups = [("pooled", r)]
    if p in ("D", "E", "F"):
        groups = [(str(k), r[r.fold == k]) for k in range(5)] + groups
    for fold, g in groups:
        cont.append({"protocol": p, "fold": fold, "n_test": len(g),
                     "n_same_album": int(g.same_album.sum()), "pct_same_album": 100.0 * g.same_album.mean(),
                     "n_same_artist": int(g.same_artist.sum()), "pct_same_artist": 100.0 * g.same_artist.mean()})
pd.DataFrame(cont).to_csv(os.path.join(T.RESULTS_DIR, "contamination.csv"), index=False)

# ------------------------------------------------ McNemar (exact binomial, two-sided)
mc = []
for v in ("MKL", "MB"):
    for p1, p2 in (("A", "B"), ("A", "C"), ("D", "E"), ("D", "F")):
        x = preds[(preds.protocol == p1) & (preds.variant == v)].set_index("mbid").correct
        y = preds[(preds.protocol == p2) & (preds.variant == v)].set_index("mbid").correct.reindex(x.index)
        b = int(((x == 1) & (y == 0)).sum())
        c = int(((x == 0) & (y == 1)).sum())
        pval = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c > 0 else 1.0
        mc.append({"variant": v, "comparison": f"{p1} vs {p2}", "n": len(x),
                   "n_both_correct": int(((x == 1) & (y == 1)).sum()), "n_both_wrong": int(((x == 0) & (y == 0)).sum()),
                   "b_first_correct_second_wrong": b, "c_first_wrong_second_correct": c,
                   "p_value": float(pval), "test": "exact binomial, two-sided (scipy.stats.binomtest, p=0.5)"})
pd.DataFrame(mc).to_csv(os.path.join(T.RESULTS_DIR, "mcnemar.csv"), index=False)

print(summary[summary.fold == "pooled"].to_string(index=False))
print(f"done in {time.time() - t0:.1f}s")
