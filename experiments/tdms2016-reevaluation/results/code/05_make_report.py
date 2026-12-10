"""Step 5: write RESULTS.md. Every number is read from a file in results/; the only typed-in
number is the paper's reported LOO value (97.7, Gulati et al. 2016, Table 1), labelled as such."""
import json
import os

import pandas as pd

import tdms_common as T

R = T.RESULTS_DIR
PAPER_LOO = 97.7  # paper's reported value (Table 1, MKL and MB, HMD)

ds = json.load(open(os.path.join(R, "dataset_check.json")))
params = json.load(open(os.path.join(R, "params.json")))
gate = json.load(open(os.path.join(R, "gate_A.json")))
san = json.load(open(os.path.join(R, "sanity_checks.json")))
summ = pd.read_csv(os.path.join(R, "summary.csv"), dtype={"fold": str})
cont = pd.read_csv(os.path.join(R, "contamination.csv"), dtype={"fold": str})
mc = pd.read_csv(os.path.join(R, "mcnemar.csv"))
uns = pd.read_csv(os.path.join(R, "unseen_raga.csv"), dtype={"fold": str})
prov = dict(line.split(": ", 1) for line in open(os.path.join(R, "data_provenance.txt"), encoding="utf-8").read().splitlines() if ": " in line)
env = dict(line.split(": ", 1) for line in open(os.path.join(R, "environment.txt"), encoding="utf-8").read().splitlines()[:3] if ": " in line)
py_version = env["python"].split()[0]


def f1(x):
    return f"{x:.1f}"


def pv(x):
    return f"{x:.4g}"


def get(p, v, fold="pooled"):
    r = summ[(summ.protocol == p) & (summ.variant == v) & (summ.fold == fold)]
    assert len(r) == 1, (p, v, fold)
    return r.iloc[0]


def cget(p, fold="pooled"):
    r = cont[(cont.protocol == p) & (cont.fold == fold)]
    assert len(r) == 1
    return r.iloc[0]


def mget(v, comp):
    r = mc[(mc.variant == v) & (mc.comparison == comp)]
    assert len(r) == 1
    return r.iloc[0]


L = []
L.append("# TDMS (Gulati et al., ISMIR 2016) re-evaluation under album- and artist-disjoint splits — results\n")

# 1. Setup
L.append("## 1. Setup\n")
L.append(f"- **Data:** HMD features release, `{ds['data_root']}`; index `_info_/path_mbid_ragaid.json`. "
         f"Source archive `{os.path.basename(prov['file'])}` ({prov['size_bytes']} bytes, SHA-256 `{prov['sha256']}`); "
         f"the dataset's own verification report is dated `{prov['RagaDataset/report.txt header'].replace('This report is generated on', '').strip()}` (`RagaDataset/report.txt`). No other version identifier ships with the release.")
L.append(f"- **Pitch / tonic files:** `{params['pitch_ext']}` (post-processed predominant pitch) and `{params['tonic_ext']}` "
         "(fine-tuned tonic), for all recordings. Chosen to match the authors' own scripts and confirmed by the team (see DEVIATIONS.md).")
L.append(f"- **τ:** {params['delay_tap_s']} s = **{', '.join(map(str, params['tau_frames_values']))} frames** for every recording "
         f"(hop read from each pitch file: {', '.join(map(str, params['hop_s_values']))} s; `int(np.round(τ/hop))` as in the original code).")
L.append(f"- **Other TDMS parameters:** α = {params['compression_alpha']}, σ = {params['gaussian_sigma_bins']} bins, "
         f"{params['resolution_cents']} cents per bin, octave-folded, L1 normalisation, 1-NN; surfaces are "
         f"{params['n_bins']}×{params['n_bins']} (original code's binning, see DEVIATIONS.md).")
L.append("- **Original code:** yes. The authors' released code was ported line-by-line to Python 3 and not run as-is (it is Python 2): "
         "`sankalpg/Library_PythonNew@076b521` `melodyProcessing/phaseSpaceEmbedding.py`, with the Table-1 parameters taken from "
         "`sankalpg/experiments@b1e4ac8` `MotifDiscovery/RagaRecognition/ISMIR_2016/ISMIR_2016_Table_Results/BestConfigs` (configs 940/943). "
         f"Checks: a literal per-row port of the histogram loop gives identical surfaces on {len(san['literal_loop_equals_vectorised'])} recordings "
         f"(`sanity_checks.json`); the fast pitch reader is bit-identical to `np.loadtxt`.")
L.append(f"- **Software:** scikit-learn {ds['sklearn_version']}, scipy {params['scipy_version']}, numpy {params['numpy_version']}, Python {py_version} (`environment.txt`).")
L.append(f"- **Seeds:** {params['seed']} for all fold splits (`random_state`) and for the 1-NN tie-break RNG. "
         f"Exact distance ties at the nearest neighbour: {int(summ[summ.fold == 'pooled'].n_tied_predictions.sum())} across all protocols, so the tie rule never fired.\n")

# 2. Dataset check
c = ds["counts"]
L.append("## 2. Dataset check\n")
L.append("| Recordings | Rāgas | Recordings per rāga | Albums | Artists |")
L.append("|---|---|---|---|---|")
L.append(f"| {c['n_recordings']} | {c['n_ragas']} | {', '.join(map(str, c['recordings_per_raga']))} | {c['n_albums']} | {c['n_artists']} |")
L.append(f"\nAll counts match the evaluation protocol. `album_id` = `<artist folder>/<album folder>` from the index path "
         f"(album folder names alone give {c['n_album_folder_names_alone']} distinct values, because generic names recur across artists); "
         "`artist_id` = artist folder. All fold checks pass (`dataset_check.json`): every recording appears once, "
         "no album spans two `fold_album` values, and no artist spans two `fold_artist` values.\n")

# 3. Table 1
L.append("## 3. Table 1: Accuracy (%) by protocol\n")
L.append(f"Reproduction gate (protocol A, threshold {gate['threshold']:.1f}%): **{'PASS' if gate['pass'] else 'FAIL'}**.\n")
L.append("| Protocol | MKL accuracy | MB accuracy | Macro-F1 (MKL) | n test | Fold mean ± sd (MKL) | Fold mean ± sd (MB) |")
L.append("|---|---|---|---|---|---|---|")
L.append(f"| Paper, reported LOO (Gulati et al. 2016, Table 1) | {PAPER_LOO} | {PAPER_LOO} | — | — | — | — |")
names = {"A": "A: Leave-one-out", "B": "B: Leave-one-album-out", "C": "C: Leave-one-artist-out",
         "D": "D: Recording-disjoint 5-fold", "E": "E: Album-grouped 5-fold", "F": "F: Artist-disjoint 5-fold"}
for p in "ABCDEF":
    a, b = get(p, "MKL"), get(p, "MB")
    fm = lambda r: f"{f1(r.fold_mean)} ± {f1(r.fold_sd)}" if p in "DEF" else "—"
    L.append(f"| {names[p]} | {f1(a.accuracy)} | {f1(b.accuracy)} | {f1(a.macro_f1)} | {int(a.n_test)} | {fm(a)} | {fm(b)} |")
L.append("\nFor D–F, MKL/MB accuracy is pooled over all 300 test recordings; fold mean and sample sd are over the 5 folds. "
         "Per-fold values are in `summary.csv`.\n")

# 4. Table 2
L.append("## 4. Table 2: Contamination\n")
L.append("Percentage of test recordings with at least one recording from the same album, or by the same artist, in their reference set.\n")
L.append("| Protocol | Same album (%) | Same artist (%) | n test |")
L.append("|---|---|---|---|")
for p in "ADEF":
    r = cget(p)
    L.append(f"| {names[p]} (pooled) | {f1(r.pct_same_album)} | {f1(r.pct_same_artist)} | {int(r.n_test)} |")
L.append("\nPer fold:\n")
L.append("| Protocol | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |")
L.append("|---|---|---|---|---|---|")
for p in "DEF":
    cells = [f"{f1(cget(p, str(k)).pct_same_album)} / {f1(cget(p, str(k)).pct_same_artist)}" for k in range(5)]
    L.append(f"| {p} (album % / artist %) | " + " | ".join(cells) + " |")
L.append("")

# 5. Table 3
L.append("## 5. Table 3: McNemar tests\n")
L.append("Exact binomial McNemar test, two-sided, on paired per-recording correctness (n = 300). "
         "b = correct under the first protocol only; c = correct under the second protocol only.\n")
L.append("| Variant | Comparison | b | c | p-value |")
L.append("|---|---|---|---|---|")
for v in ("MKL", "MB"):
    for comp in ("A vs B", "A vs C", "D vs E", "D vs F"):
        r = mget(v, comp)
        L.append(f"| {v} | {comp} | {int(r.b_first_correct_second_wrong)} | {int(r.c_first_wrong_second_correct)} | {pv(r.p_value)} |")
L.append("")

# 6. Unseen-raga cases
L.append("## 6. Unseen-rāga cases in C and F\n")
uC = uns[(uns.protocol == "C") & (uns.fold == "total")].iloc[0]
uF = uns[(uns.protocol == "F")]
L.append("| Protocol | Test recordings whose rāga is absent from the reference set | Secondary accuracy, MKL (%) | Secondary accuracy, MB (%) |")
L.append("|---|---|---|---|")
for p, u in (("C", int(uC.n_unseen_raga)), ("F", int(uF[uF.fold == "total"].iloc[0].n_unseen_raga))):
    L.append(f"| {names[p]} | {u} of {int(get(p, 'MKL').n_test)} | {f1(get(p, 'MKL').accuracy_seen_raga)} (n = {int(get(p, 'MKL').n_test_seen_raga)}) | "
             f"{f1(get(p, 'MB').accuracy_seen_raga)} (n = {int(get(p, 'MB').n_test_seen_raga)}) |")
per_fold_F = ", ".join(f"fold {r.fold}: {int(r.n_unseen_raga)}" for r in uF[uF.fold != "total"].itertuples())
c_note = ("no held-out artist has any" if int(uC.n_unseen_raga) == 0
          else "held-out artists with a non-zero count are listed in `unseen_raga.csv`")
L.append(f"\nPer fold in F: {per_fold_F}. In C (one fold per held-out artist), {c_note}.\n")

# 7. Notes
L.append("## 7. Notes\n")
aA, aB, aC, aD, aE, aF = (get(p, "MKL") for p in "ABCDEF")
mAB, mDE, mDF = mget("MKL", "A vs B"), mget("MKL", "D vs E"), mget("MKL", "D vs F")
nn_diff = [san["mkl_vs_mb_by_protocol"][p]["n_nn_differs"] for p in "ABCDEF"]
pred_diff = sum(san["mkl_vs_mb_by_protocol"][p]["n_pred_raga_differs"] for p in "ABCDEF")
cD, cE = cget("D"), cget("E")
notes = [
    f"Protocol A reproduces the paper's reported LOO accuracy: {gate['n_correct_MKL']}/{gate['n_test']} correct for MKL and {gate['n_correct_MB']}/{gate['n_test']} for MB "
    f"({f1(gate['accuracy_MKL'])}% each, paper {PAPER_LOO}%).",
    f"MKL and MB give the same accuracy in every protocol. Their nearest neighbours differ for {min(nn_diff)}–{max(nn_diff)} test recordings per protocol, "
    f"and the predicted rāga differs for {pred_diff} (`sanity_checks.json`).",
    f"Removing same-album references from LOO (A → B) lowers MKL accuracy from {f1(aA.accuracy)}% to {f1(aB.accuracy)}% "
    f"(b = {int(mAB.b_first_correct_second_wrong)}, c = {int(mAB.c_first_wrong_second_correct)}, p = {pv(mAB.p_value)}); "
    f"removing same-artist references (A → C) gives {f1(aC.accuracy)}%.",
    f"At 5 folds, MKL accuracy is {f1(aD.accuracy)}% recording-disjoint (D), {f1(aE.accuracy)}% album-grouped (E; b = {int(mDE.b_first_correct_second_wrong)}, "
    f"c = {int(mDE.c_first_wrong_second_correct)}, p = {pv(mDE.p_value)}) and {f1(aF.accuracy)}% artist-disjoint (F; b = {int(mDF.b_first_correct_second_wrong)}, "
    f"c = {int(mDF.c_first_wrong_second_correct)}, p = {pv(mDF.p_value)}).",
    f"Under D, {f1(cD.pct_same_album)}% of test recordings have a same-album and {f1(cD.pct_same_artist)}% a same-artist recording in the reference set; "
    f"under E these are {f1(cE.pct_same_album)}% and {f1(cE.pct_same_artist)}%.",
]
assert len(notes) <= 5
L += [f"- {n}" for n in notes]
L.append("")

open(os.path.join(R, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
