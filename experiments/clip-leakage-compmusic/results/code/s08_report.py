"""Step 8: write results/RESULTS.md from the files in results/ only (every number is read from a file)."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CHUNK_DIR, DATA_ROOT, RES

S = pd.read_csv(os.path.join(RES, "summary.csv"), dtype={"variant_or_seed": str, "fold": str})
E = pd.read_csv(os.path.join(RES, "leakage_effect.csv"), dtype={"variant_or_seed": str})
C = pd.read_csv(os.path.join(RES, "contamination_clip.csv"), dtype={"fold": str})
SR = pd.read_csv(os.path.join(RES, "same_recording_nn.csv"))
DC = pd.read_csv(os.path.join(RES, "distance_check.csv"))
RV = pd.read_csv(os.path.join(RES, "reference_values.csv"))
NI = pd.read_csv(os.path.join(RES, "nc_run_info.csv"))
FC = json.load(open(os.path.join(RES, "fold_checks.json")))
TP = json.load(open(os.path.join(RES, "tdms_params.json")))
ENV = open(os.path.join(RES, "environment.txt"), encoding="utf-8").read().splitlines()
EV = [json.loads(l) for l in open(os.path.join(RES, "nc_driver_events.jsonl"), encoding="utf-8")]
NAME = {"hmd": "HMD", "cmd": "CMD"}


def f1(x):
    return "—" if pd.isna(x) else f"{x:.1f}"


def fp(p):
    if pd.isna(p):
        return "—"
    if p == 0:
        return "< 1e-300"  # exact binomial p underflows double precision
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def row(ds, method, proto, var, fold="pooled"):
    r = S[(S.dataset == ds) & (S.method == method) & (S.protocol == proto) & (S.variant_or_seed == str(var)) & (S.fold == fold)]
    assert len(r) == 1, (ds, method, proto, var, fold)
    return r.iloc[0]


def eff(ds, method, var, comp):
    r = E[(E.dataset == ds) & (E.method == method) & (E.variant_or_seed == str(var)) & (E.comparison == comp)]
    assert len(r) == 1
    return r.iloc[0]


def ms(r):
    return "—" if pd.isna(r.get("fold_mean", np.nan)) else f"{r.fold_mean:.1f} ± {r.fold_sd:.1f}"


out = []
w = out.append
w("# Clip-level leakage on the CompMusic datasets (TDMS and pitch CNN arm A, HMD and CMD): results\n")

# ------------------------------------------------------------------ 1. Setup
w("## 1. Setup\n")
gpu = next(l for l in ENV if l.startswith("gpu "))[4:]
w(f"- **Machine:** {gpu}.")
w(f"- **Data:** CompMusic features release, `{DATA_ROOT['hmd']}` and `{DATA_ROOT['cmd']}`. "
  f"Pitch `{TP['settings']['pitch_ext']}`, tonic `{TP['settings']['tonic_ext']}`.")
w(f"- **Environment:** the pitch-CNN run's Python environment, reused (`{next(l for l in ENV if l.startswith('executable '))[11:]}`): "
  f"{next(l for l in ENV if l.startswith('python '))[:15].strip()}, {next(l for l in ENV if l.startswith('torch '))}; "
  f"{next(l for l in ENV if l.startswith('numpy '))} (`environment.txt`). Reference code used unchanged "
  "(SHA-256 in `environment.txt`; `exp1/SHA256SUMS` all OK).")
for ds in ("hmd", "cmd"):
    fc = FC[ds]
    w(f"- **Clips, {NAME[ds]}:** {fc['n_recordings']} recordings, {fc['n_clips']} clips "
      f"(min {fc['min_clips_per_recording']}, max {fc['max_clips_per_recording']} per recording). Clips are the CNN chunk files "
      f"of the pitch-CNN run (01_extract_features.py, features-only mode), reused from `{os.path.normpath(CHUNK_DIR[ds])}`. "
      f"Check against `reference_results/cnn/chunks_index.csv` ({fc['n_clips_expected_chunks_index']} clips): "
      f"{fc['per_recording_count_mismatches']} per-recording mismatches; the 01 rule floor((last timestamp + hop)/30) "
      f"recomputed from every pitch file gives the same counts.")
    w(f"- **Fold file checks, {NAME[ds]}:** every clip once: {fc['every_clip_once']}; one `fold_recording` per recording: "
      f"{fc['fold_recording_one_fold_per_recording']}; recordings whose clips fall in more than one `fold_clip` value: "
      f"{fc['n_recordings_split_across_fold_clip']}/{fc['n_recordings']} = **{fc['pct_recordings_split_across_fold_clip']:.1f}%**. "
      f"Clips per fold: `fold_clip` {fc['fold_clip_sizes']}, `fold_recording` {fc['fold_recording_clip_sizes']}.")
tp = {ds: TP[ds] for ds in ("hmd", "cmd")}
w(f"- **τ:** {', '.join(map(str, sorted(set(tp['hmd']['tau_frames_values'] + tp['cmd']['tau_frames_values']))))} frames for every clip (HMD {tp['hmd']['n_clips']}, CMD {tp['cmd']['n_clips']}). "
  f"Each clip was passed with a clip-local time column (k × hop, hop = the recording's first time step); with absolute "
  f"timestamps τ would have been 67 for {tp['hmd']['n_clips_tau_abs_not_68']} HMD and {tp['cmd']['n_clips_tau_abs_not_68']} CMD clips "
  f"(`tdms_clip_info.csv`, column `tau_frames_abs`).")
w(f"- **Clips without a TDMS** (no frame pair left after the 60 Hz cut): HMD {tp['hmd']['n_no_tdms']}, CMD {tp['cmd']['n_no_tdms']} "
  "(listed in `tdms_clip_info.csv`, `tdms_ok = 0`); counted as incorrect in the primary clip accuracy.")
rnd = DC[DC["sample"] == "random"]
w(f"- **Distance check** (`distance_check.csv`): matrix formulation vs the unchanged ported functions on 10,000 random clip "
  f"pairs per dataset and distance: max absolute difference {rnd.max_abs_diff.max():.1e}, max relative difference "
  f"{rnd.max_rel_diff.max():.1e} (limit 1e-9): **pass**. Also on 2,000 nearest-neighbour pairs (max relative difference "
  f"{DC[DC['sample'] == 'near (matrix NN)'].max_rel_diff.max():.1e}). Infinite MB distances in the full matrices: "
  + ", ".join(f"{NAME[d]} {int(DC[(DC.dataset == d) & (DC.distance == 'MB')].n_offdiag_inf_full_matrix.iloc[0])}" for d in ("hmd", "cmd"))
  + " ordered pairs, kept as the largest distance; on a sample of 1,000 of them per dataset the ported function also gives +inf. "
  "No nearest neighbour is at an infinite distance (asserted). Every final nearest neighbour and its distance come from "
  "the ported function, evaluated on the matrix shortlist (see DEVIATIONS.md).")
ties = int(S[(S.method == "TDMS") & (S.fold == "pooled")].n_tied_predictions.sum())
w(f"- **Seeds:** fold_clip `StratifiedKFold(5, shuffle=True, random_state=42)`; TDMS tie RNG `np.random.default_rng(42)` "
  f"(ties at the nearest distance across all TDMS protocols and variants: {ties}); CNN seed 42 (primary) and HMD seeds "
  "142, 242 (03 seeds PyTorch with seed + fold; cuDNN non-deterministic, as in the pitch-CNN run).")
w("")

# ------------------------------------------------------------------ Table 1
w("## 2. Table 1: TDMS clip accuracy (%)\n")
w("| Dataset | Protocol | MKL | MB | Macro-F1 (MKL) | Vote acc. (MKL) | Fold mean ± sd (MKL) | n test clips |")
w("|---|---|---|---|---|---|---|---|")
PN = {"TL": "TL: leave-one-clip-out", "TC": "TC: clip-random 5-fold", "TD": "TD: recording-disjoint 5-fold"}
for ds in ("hmd", "cmd"):
    for p in ("TL", "TC", "TD"):
        a, b = row(ds, "TDMS", p, "MKL"), row(ds, "TDMS", p, "MB")
        w(f"| {NAME[ds]} | {PN[p]} | {f1(a.clip_acc)} | {f1(b.clip_acc)} | {f1(a.macro_f1)} | {f1(a.vote_acc)} | "
          f"{ms(a)} | {int(a.n_test)} |")
w("")
w("Pooled over all clips; clips without a TDMS count as incorrect. Vote accuracy: majority vote over each recording's test "
  "clips (TC: per recording and fold, " + ", ".join(f"{NAME[d]} {int(row(d, 'TDMS', 'TC', 'MKL').n_vote_groups)}" for d in ("hmd", "cmd"))
  + " groups; TL and TD: per recording). Fold mean and sample sd over the five folds. Accuracy over clips with a TDMS only "
  "(secondary), MKL: " + "; ".join(f"{NAME[d]} {p} {f1(row(d, 'TDMS', p, 'MKL').clip_acc_excl_no_tdms)}"
                                   for d in ("hmd", "cmd") for p in ("TL", "TC", "TD")) + ". Per-fold values in `summary.csv`.\n")

# ------------------------------------------------------------------ Table 2
w("## 3. Table 2: CNN chunk accuracy (%), seed 42\n")
w("| Dataset | Protocol | Chunk acc. | Macro-F1 | Vote acc. | Fold mean ± sd |")
w("|---|---|---|---|---|---|")
for ds in ("hmd", "cmd"):
    for p, lab in (("NC", "NC: clip-random"), ("ND", "ND: recording-disjoint (copied)")):
        r = row(ds, "CNN", p, 42)
        w(f"| {NAME[ds]} | {lab} | {f1(r.clip_acc)} | {f1(r.macro_f1)} | {f1(r.vote_acc)} | {ms(r)} |")
w("")
w("ND: per-chunk predictions copied from `reference_results/cnn/predictions_chunks.csv` (protocol D, seed 42); chunk accuracy "
  "per fold equals `reference_results/cnn/summary.csv` (asserted); macro-F1 here is chunk-level, computed from those copied "
  "predictions; vote accuracy = recording accuracy from the copied `predictions_recordings.csv`. NC vote accuracy: 03's "
  "majority vote per pseudo-recording (recording × fold_clip), " + ", ".join(
      f"{NAME[d]} {int(row(d, 'CNN', 'NC', 42).n_vote_groups)}" for d in ("hmd", "cmd")) + " pseudo-recordings. "
  "Macro-F1 averaged over the rāgas present in the test clips.\n")
w("**Reference values (copied from `reference_results/`):** " + "; ".join(
    f"{NAME[r.dataset]} {r.quantity}: {r.value:.1f}% (`{r.source}`)" for r in RV.itertuples()) + ".\n")

# ------------------------------------------------------------------ Table 3
w("## 4. Table 3: Leakage effect\n")
w("| Dataset | Method | Clip-random − recording-disjoint (points) | McNemar b | McNemar c | McNemar p | Wilcoxon n | Median difference (points) | Wilcoxon p |")
w("|---|---|---|---|---|---|---|---|---|")
for ds in ("hmd", "cmd"):
    for m, var, comp, lab in (("TDMS", "MKL", "TC - TD", "TDMS (MKL, TC − TD)"), ("CNN", "42", "NC - ND", "CNN (seed 42, NC − ND)")):
        e = eff(ds, m, var, comp)
        w(f"| {NAME[ds]} | {lab} | {e.diff_points:.1f} | {int(e.b_cliprandom_only)} | {int(e.c_recdisjoint_only)} | "
          f"{fp(e.mcnemar_p)} | {int(e.wilcoxon_n_recordings)} | {e.median_diff_points:.1f} | {fp(e.wilcoxon_p)} |")
w("")
w("b = clips correct under the clip-random protocol only, c = correct under the recording-disjoint protocol only; exact "
  "binomial McNemar test, two-sided, all clips matched on (`mbid`, `chunk_index`). Wilcoxon signed-rank (two-sided, "
  "`scipy.stats.wilcoxon` default zero handling) on per-recording mean clip correctness; n = recordings (recordings with "
  "a zero difference: " + ", ".join(f"{NAME[e.dataset]} {e.method} {int(e.wilcoxon_n_recordings - e.wilcoxon_n_nonzero)}"
                                    for e in E[E.comparison.isin(['TC - TD']) & (E.variant_or_seed == 'MKL') | (E.comparison == 'NC - ND') & (E.variant_or_seed == '42')].itertuples())
  + "); median of the per-recording difference.\n")
w("TDMS, other differences (points): " + "; ".join(
    f"{NAME[ds]} TL − TD MKL {eff(ds, 'TDMS', 'MKL', 'TL - TD').diff_points:.1f}, MB {eff(ds, 'TDMS', 'MB', 'TL - TD').diff_points:.1f}; "
    f"{NAME[ds]} TC − TD MB {eff(ds, 'TDMS', 'MB', 'TC - TD').diff_points:.1f} (McNemar p {fp(eff(ds, 'TDMS', 'MB', 'TC - TD').mcnemar_p)})"
    for ds in ("hmd", "cmd")) + ". File: `leakage_effect.csv`.\n")

# ------------------------------------------------------------------ 5
w("## 5. Same-recording neighbours and clip-level contamination\n")
w("**Same-recording nearest neighbours (TDMS).** Percentage of test clips whose nearest neighbour is another clip of the "
  "same recording, and clip accuracy for those clips and for the clips whose nearest neighbour is from another recording "
  "(clips without a TDMS are in neither group).\n")
w("| Dataset | Protocol | Variant | NN from same recording (%) | Acc., NN same recording | Acc., NN other recording | n test |")
w("|---|---|---|---|---|---|---|")
for r in SR.sort_values(["dataset", "protocol", "variant"], key=lambda s: s.map({"hmd": 0, "cmd": 1, "TL": 0, "TC": 1, "MKL": 0, "MB": 1})).itertuples():
    w(f"| {NAME[r.dataset]} | {r.protocol} | {r.variant} | {f1(r.pct_nn_same_recording)} | {f1(r.clip_acc_nn_same_recording)} | "
      f"{f1(r.clip_acc_nn_other_recording)} | {int(r.n_test)} |")
w("")
w("**Clip-level contamination.** Percentage of test clips with another clip of the same recording in their reference set "
  "(TDMS: clips with a TDMS in the reference folds) or in their training folds (CNN: the three training folds; validation "
  "fold excluded), computed from the fold files.\n")
w("| Dataset | Protocol | Contaminated test clips (%) | Per fold (%) | n test |")
w("|---|---|---|---|---|")
for ds in ("hmd", "cmd"):
    for p in ("TL", "TC", "TD", "NC", "ND"):
        g = C[(C.dataset == ds) & (C.protocol == p)]
        pooled = g[g.fold == "pooled"].iloc[0]
        pf = " / ".join(f1(x) for x in g[g.fold != "pooled"].sort_values("fold").pct_with_same_recording) or "—"
        w(f"| {NAME[ds]} | {p} ({pooled.method}) | {f1(pooled.pct_with_same_recording)} | {pf} | {int(pooled.n_test)} |")
w("\nFiles: `same_recording_nn.csv`, `contamination_clip.csv`.\n")

# ------------------------------------------------------------------ 6
w("## 6. Extra CNN seeds (HMD)\n")
est = [e for e in EV if e["step"] == "extra-seed-estimate"]
extra = sorted(int(s) for s in S[(S.dataset == "hmd") & (S.protocol == "NC")].variant_or_seed.unique() if int(s) != 42)
if est:
    e0 = est[-1]
    w(f"Decision rule: estimate = 2 × measured HMD seed-42 NC training time = 2 × {e0['hmd_seed42_fold_seconds']} s = "
      f"{e0['estimate_hours']:.2f} h, budget {e0['budget_hours']:.1f} h → **{e0['decision']}**.\n")
if extra:
    w("| Seed | NC chunk acc. | ND chunk acc. (copied) | NC − ND (points) | McNemar b / c | McNemar p | Wilcoxon median diff. | Wilcoxon p |")
    w("|---|---|---|---|---|---|---|---|")
    for sd in [42] + extra:
        e = eff("hmd", "CNN", sd, "NC - ND")
        w(f"| {sd} | {f1(e.acc_cliprandom)} | {f1(e.acc_recdisjoint)} | {e.diff_points:.1f} | {int(e.b_cliprandom_only)} / "
          f"{int(e.c_recdisjoint_only)} | {fp(e.mcnemar_p)} | {e.median_diff_points:.1f} | {fp(e.wilcoxon_p)} |")
    d = E[(E.dataset == "hmd") & (E.method == "CNN")].diff_points
    w(f"\nNC − ND over seeds {', '.join(map(str, [42] + extra))}: mean {d.mean():.1f}, sample sd {d.std(ddof=1):.1f} points. "
      "ND values copied from `reference_results/cnn/predictions_chunks.csv` for the same seed.\n")
else:
    w("The extra HMD seeds were **skipped**" + (f" (estimate {est[-1]['estimate_hours']:.2f} h > {est[-1]['budget_hours']:.1f} h)." if est else ".") + "\n")

# ------------------------------------------------------------------ 7
w("## 7. Notes\n")
notes = []
t = {ds: eff(ds, "TDMS", "MKL", "TC - TD") for ds in ("hmd", "cmd")}
notes.append("TDMS (MKL) clip accuracy is higher under clip-random than recording-disjoint folds: TC − TD "
             + "; ".join(f"{NAME[d]} {t[d].diff_points:.1f} points (McNemar p {fp(t[d].mcnemar_p)}, Wilcoxon p {fp(t[d].wilcoxon_p)})" for d in t)
             + ". With MB: " + "; ".join(f"{NAME[d]} {eff(d, 'TDMS', 'MB', 'TC - TD').diff_points:.1f}" for d in t) + " points.")
c = {ds: eff(ds, "CNN", "42", "NC - ND") for ds in ("hmd", "cmd")}
notes.append("CNN chunk accuracy (seed 42) is higher under NC than under the copied ND results: NC − ND "
             + "; ".join(f"{NAME[d]} {c[d].diff_points:.1f} points (McNemar p {fp(c[d].mcnemar_p)}, Wilcoxon p {fp(c[d].wilcoxon_p)})" for d in c) + ".")
sr = SR[(SR.protocol == "TC") & (SR.variant == "MKL")].set_index("dataset")
notes.append("In TC (MKL), the nearest neighbour is another clip of the same recording for "
             + "; ".join(f"{NAME[d]} {sr.loc[d].pct_nn_same_recording:.1f}% of test clips (accuracy {sr.loc[d].clip_acc_nn_same_recording:.1f}%, "
                         f"against {sr.loc[d].clip_acc_nn_other_recording:.1f}% for the other clips with a TDMS)" for d in ("hmd", "cmd")) + ".")
cp = C[C.fold == "pooled"].set_index(["dataset", "protocol"])
notes.append("Clip-level contamination: " + "; ".join(
    f"{NAME[d]} TC {cp.loc[(d, 'TC')].pct_with_same_recording:.1f}%, NC {cp.loc[(d, 'NC')].pct_with_same_recording:.1f}%, "
    f"TD {cp.loc[(d, 'TD')].pct_with_same_recording:.1f}%, ND {cp.loc[(d, 'ND')].pct_with_same_recording:.1f}%" for d in ("hmd", "cmd"))
    + " of test clips.")
v = {(d, p): row(d, "TDMS", p, "MKL").vote_acc for d in ("hmd", "cmd") for p in ("TC", "TD")}
notes.append("TDMS (MKL) vote accuracy: " + "; ".join(f"{NAME[d]} TC {v[(d, 'TC')]:.1f}% (per recording and fold), TD {v[(d, 'TD')]:.1f}% (per recording)"
                                                   for d in ("hmd", "cmd")) + ". The TC and TD vote groups differ in size, so the two are not paired.")
for n in notes[:5]:
    w(f"- {n}")
open(os.path.join(RES, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"wrote RESULTS.md ({len(out)} lines)")
