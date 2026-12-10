"""Single source for every number in the paper.

Reads the result files in ../experiments/*/results/ and writes, next to this script:
  numbers.tex   LaTeX macros (\\newcommand), \\input by the paper's main.tex
  numbers.md    ledger: macro, value, source, how it was obtained

Values reported by other authors (literature) and fixed method settings are
also macros; their source is the publication or code file named in the ledger.
Run from the repository root:
  python tools/paper_numbers.py                      # write tools/numbers.tex and tools/numbers.md
  python tools/paper_numbers.py --compare FILE.tex   # also compare the macros with another numbers.tex
"""
import json, math, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "experiments")
P = lambda exp, *a: os.path.join(R, exp, "results", *a)
rel = lambda p: os.path.relpath(p, os.path.join(HERE, "..")).replace(os.sep, "/")

LEDGER = []  # (macro, text, source, how)


def fmt(x, nd=1):
    t = f"{x:.{nd}f}"
    if t.startswith("-"):
        t = t[1:] if float(t) == 0 else r"\ensuremath{-}" + t[1:]
    return t


def ifmt(n):
    return f"{int(n):,}".replace(",", "{,}")


def pfmt(p):
    if p < 1e-300:
        # reported only as a bound: main.tex writes p < (macro), never p <= or p =
        return r"\ensuremath{10^{-300}}"
    if p >= 0.001:
        return f"{p:.3f}"
    e = math.floor(math.log10(p))
    m = round(p / 10 ** e, 1)
    if m >= 10:
        m, e = 1.0, e + 1
    return rf"\ensuremath{{{m:.1f}\times10^{{{e}}}}}"


def N(name, text, source, how):
    assert name.isalpha(), name
    assert name not in [l[0] for l in LEDGER], name
    LEDGER.append((name, str(text), source, how))


csv = lambda *a: pd.read_csv(P(*a))
DS = {"hmd": "Hmd", "cmd": "Cmd"}
PR = ["D", "E", "F"]

# ------------------------------------------------------------------ datasets
for ds, tag, folder in [("hmd", "Hmd", "tdms2016-reevaluation"), ("cmd", "Cmd", "tdms2016-carnatic-reevaluation")]:
    j = json.load(open(P(folder, "dataset_check.json")))["counts"]
    s = rel(P(folder, "dataset_check.json"))
    N(f"n{tag}Rec", ifmt(j["n_recordings"]), s, "counts.n_recordings")
    N(f"n{tag}Raga", ifmt(j["n_ragas"]), s, "counts.n_ragas")
    N(f"n{tag}PerRaga", ifmt(j["recordings_per_raga"][0]), s, "counts.recordings_per_raga")
    N(f"n{tag}Alb", ifmt(j["n_albums"]), s, "counts.n_albums")
    N(f"n{tag}Art", ifmt(j["n_artists"]), s, "counts.n_artists")
tp = json.load(open(P("clip-leakage-compmusic", "tdms_params.json")))
s = rel(P("clip-leakage-compmusic", "tdms_params.json"))
for ds, tag in DS.items():
    N(f"n{tag}Clips", ifmt(tp[ds]["n_clips"]), s, f"{ds}.n_clips")
    N(f"n{tag}NoTdms", ifmt(tp[ds]["n_no_tdms"]), s, f"{ds}.n_no_tdms")
st = tp["settings"]
N("tdmsTau", f"{st['delay_tap_s']}", s, "settings.delay_tap_s (s)")
N("tdmsTauFrames", ifmt(tp["hmd"]["tau_frames_values"][0]), s, "hmd.tau_frames_values")
N("tdmsHop", fmt(1000 * tp["hmd"]["hop_s_values"][1], 2), s, "hmd.hop_s_values (ms)")
N("tdmsAlpha", f"{st['compression_alpha']}", s, "settings.compression_alpha")
N("tdmsSigma", ifmt(st["gaussian_sigma_bins"]), s, "settings.gaussian_sigma_bins")
N("tdmsRes", ifmt(st["resolution_cents"]), s, "settings.resolution_cents")
N("tdmsMinPitch", ifmt(st["min_pitch_hz"]), s, "settings.min_pitch_hz")
N("tdmsOct", ifmt(st["range_cents"][1]), s, "settings.range_cents upper (cents per octave)")
N("tdmsBinsRaw", "121", "experiments/tdms-cnn-trf/results/RESULTS.md (121 x 121 stored surfaces)", "stored surface size")
N("tdmsBins", "120", "experiments/tdms-cnn-robustness/results/code/train_fold.py (N_BINS)", "folded torus size")
N("tdmsCells", ifmt(120 * 120), "derived", "120 x 120")
N("semitoneBins", "10", "derived: 100 cents / 10 cents per bin", "")

lab = csv("trf-pitch-control", "label_inventory.csv")
ti = json.load(open(P("tdms-cnn-trf", "inputs_info.json")))
s = rel(P("trf-pitch-control", "label_inventory.csv"))
N("nTrfThaat", ifmt(lab.thaat.nunique()), s, "unique thaat")
N("nTrfRaga", ifmt(lab.raga.nunique()), s, "unique raga")
N("nTrfSongs", ifmt(lab.n_sampled.sum()), s, "sum n_sampled")
N("nTrfPerRaga", ifmt(lab.n_sampled.iloc[0]), s, "n_sampled per raga")
N("nTrfClips", ifmt(ti["n_clips"]), rel(P("tdms-cnn-trf", "inputs_info.json")), "n_clips")
N("nTrfNoTdms", ifmt(ti["n_no_tdms"]), rel(P("tdms-cnn-trf", "inputs_info.json")), "n_no_tdms")

# ------------------------------------------------------------------ model / training settings
CODE = "experiments/tdms-cnn-robustness/results/code/train_fold.py"
for k, v, how in [("setLr", r"10^{-3}", "Adam lr 1e-3"), ("setWd", r"10^{-4}", "CNN weight decay 1e-4"),
                  ("setWdLin", r"10^{-1}", "linear weight decay 1e-1"), ("setDrop", "0.3", "dropout"),
                  ("setBatch", "128", "BATCH"), ("setPatience", "10", "early-stopping patience"),
                  ("setEpochs", "100", "epoch cap"), ("setPlateau", "5", "ReduceLROnPlateau patience"),
                  ("setFactor", "0.5", "ReduceLROnPlateau factor"), ("setCoord", "4", "coordinate channels"),
                  ("setChA", "32", "block 1 channels"), ("setChB", "64", "block 2 channels"),
                  ("setChC", "128", "blocks 3-4 channels"), ("setHead", "32", "1x1 conv width"),
                  ("setFlat", "800", "flatten 32 x 5 x 5"), ("setHidden", "128", "hidden units"),
                  ("setPoolLast", "3", "last pool size"), ("setPool", "2", "first three pool sizes"),
                  ("setMap", "5", "last feature map size"), ("setKernel", "3", "conv kernel size"),
                  ("setFolds", "5", "folds per protocol"), ("setGridSmall", "48", "zpnc48 grid size"),
                  ("setBoot", "10{,}000", "bootstrap resamples (s03_recording_level.py)")]:
    N(k, v, CODE, how)
for k, v in [("seedA", "42"), ("seedB", "142"), ("seedC", "242")]:
    N(k, v, CODE, "seed")
N("sigLevel", "0.05", "make_figures.py (SIG); per-seed p in ../results/tdms-cnn-robustness/ablation_per_seed.csv",
  "two-sided significance level for filled markers in the ablation figure (convention)")
N("foldSeed", "42", "experiments/tdms2016-reevaluation/results/code/tdms_common.py (SEED), used by 01_build_folds.py",
  "random_state of StratifiedKFold / StratifiedGroupKFold (shuffle=True) that built folds_hmd.csv and folds_cmd.csv")
ri = csv("tdms-cnn-robustness", "run_info.csv")
s = rel(P("tdms-cnn-robustness", "run_info.csv"))
for ds, tag in DS.items():
    g = ri[(ri.dataset == ds) & (ri.model == "cnn")]
    N(f"nPar{tag}", ifmt(g[g.variant == "full"].n_params.iloc[0]), s, f"{ds} full cnn n_params")
    N(f"nParPlain{tag}", ifmt(g[g.variant == "plain"].n_params.iloc[0]), s, f"{ds} plain cnn n_params")
N("nRuns", ifmt(len(ri)), s, "fold processes (rows)")
N("gpuHours", fmt(ri.train_seconds.sum() / 3600), s, "sum train_seconds / 3600")

# ------------------------------------------------------------------ clip level: baselines and model
pil = csv("tdms-cnn-pilot", "summary.csv")
pil = pil[pil.fold == "pooled"]
S_PIL = rel(P("tdms-cnn-pilot", "summary.csv"))
for ds, tag in DS.items():
    for p in PR:
        for var in ["MKL", "MB"]:
            r = pil[(pil.dataset == ds) & (pil.method == "TDMS 1-NN") & (pil.variant_or_setting == var) & (pil.protocol == p)].iloc[0]
            N(f"clip{tag}{p}Tdms{var.title()}", fmt(r.clip_acc), S_PIL, f"{ds} TDMS {var} {p} clip_acc")
sd = csv("tdms-cnn-robustness", "seeds_mean_sd.csv")
sd = sd[sd.variant == "full"]
S_SD = rel(P("tdms-cnn-robustness", "seeds_mean_sd.csv"))
for ds, tag in DS.items():
    for p in PR:
        for meth, mt in [("TDMS-CNN", "Cnn"), ("Linear softmax", "Lin")]:
            r = sd[(sd.dataset == ds) & (sd.method == meth) & (sd.protocol == p)].iloc[0]
            N(f"clip{tag}{p}{mt}", fmt(r.clip_acc_mean), S_SD, f"{ds} {meth} {p} clip_acc_mean")
            N(f"clip{tag}{p}{mt}Sd", fmt(r.clip_acc_sd), S_SD, f"{ds} {meth} {p} clip_acc_sd")
            N(f"vote{tag}{p}{mt}", fmt(r.vote_acc_mean), S_SD, f"{ds} {meth} {p} vote_acc_mean")
            N(f"vote{tag}{p}{mt}Sd", fmt(r.vote_acc_sd), S_SD, f"{ds} {meth} {p} vote_acc_sd")
        r = sd[(sd.dataset == ds) & (sd.method == "TDMS-CNN") & (sd.protocol == p)].iloc[0]
        N(f"f{tag}{p}Cnn", fmt(r.macro_f1_mean), S_SD, f"{ds} TDMS-CNN {p} macro_f1_mean")
# largest seed-to-seed sd of the full model
N("cnnMaxSd", fmt(sd[sd.method == "TDMS-CNN"].clip_acc_sd.max()), S_SD, "max clip_acc_sd, TDMS-CNN, all ds/protocols")

gain = csv("tdms-cnn-robustness", "gain_vs_tdms_mean_sd.csv")
S_G = rel(P("tdms-cnn-robustness", "gain_vs_tdms_mean_sd.csv"))
for ds, tag in DS.items():
    for p in PR:
        r = gain[(gain.dataset == ds) & (gain.protocol == p) & (gain.method == "TDMS-CNN") & (gain.vs == "TDMS MB")].iloc[0]
        N(f"gain{tag}{p}", fmt(r.gain_mean), S_G, f"{ds} {p} TDMS-CNN vs TDMS MB gain_mean")
g = gain[(gain.method == "TDMS-CNN") & (gain.vs == "TDMS MB")]
N("gainMin", fmt(g.gain_mean.min()), S_G, "min gain_mean TDMS-CNN vs MB")
N("gainMax", fmt(g.gain_mean.max()), S_G, "max gain_mean TDMS-CNN vs MB")
N("gainMaxP", pfmt(g.max_p.max()), S_G, "largest per-seed p, TDMS-CNN vs MB, all")
g = gain[(gain.method == "TDMS-CNN") & (gain.vs == "Linear softmax")] if "Linear softmax" in set(gain.vs) else None

# pitch CNN (arm A), seed 42
pc = csv("pitch-cnn-reevaluation", "summary.csv")
pc = pc[(pc.seed == 42) & (pc.fold.astype(str) == "pooled")]
S_PC = rel(P("pitch-cnn-reevaluation", "summary.csv"))
for ds, tag in DS.items():
    for p in PR:
        r = pc[(pc.dataset == ds) & (pc.protocol == p)].iloc[0]
        N(f"clip{tag}{p}Pitch", fmt(r.chunk_acc), S_PC, f"{ds} {p} seed 42 pooled chunk_acc")
        N(f"rec{tag}{p}Pitch", fmt(r.rec_acc), S_PC, f"{ds} {p} seed 42 pooled rec_acc")

# ------------------------------------------------------------------ drops (unseen albums / artists)
dr = csv("tdms-cnn-robustness", "drops_mean_sd.csv")
S_DR = rel(P("tdms-cnn-robustness", "drops_mean_sd.csv"))
for ds, tag in DS.items():
    for meth, mt in [("TDMS-CNN", "Cnn"), ("TDMS MB", "Mb"), ("Linear softmax", "Lin")]:
        for cmp_, ct in [("D - E", "E"), ("D - F", "F")]:
            r = dr[(dr.dataset == ds) & (dr.method == meth) & (dr.comparison == cmp_)].iloc[0]
            N(f"drop{tag}{ct}{mt}", fmt(r.drop_mean), S_DR, f"{ds} {meth} {cmp_} drop_mean")
            if r.n_seeds > 1:
                N(f"drop{tag}{ct}{mt}Sd", fmt(r.drop_sd), S_DR, f"{ds} {meth} {cmp_} drop_sd")

# ------------------------------------------------------------------ recording level
ra = csv("tdms-cnn-robustness", "recording_accuracy.csv")
ra = ra[ra.seed.isna()]
S_RA = rel(P("tdms-cnn-robustness", "recording_accuracy.csv"))
for ds, tag in DS.items():
    for p in PR:
        for var in ["MKL", "MB"]:
            r = ra[(ra.dataset == ds) & (ra.protocol == p) & (ra.method == f"TDMS 1-NN whole recording, {var}")].iloc[0]
            N(f"rec{tag}{p}Tdms{var.title()}", fmt(r.accuracy), S_RA, f"{ds} {p} whole-recording {var}")
rc = csv("tdms-cnn-robustness", "recording_cnn_mean_sd.csv")
S_RC = rel(P("tdms-cnn-robustness", "recording_cnn_mean_sd.csv"))
for ds, tag in DS.items():
    for p in PR:
        for meth, mt in [("TDMS-CNN, clip majority vote", "Vote"), ("TDMS-CNN, mean clip probability", "Prob")]:
            r = rc[(rc.dataset == ds) & (rc.protocol == p) & (rc.method == meth)].iloc[0]
            N(f"rec{tag}{p}{mt}", fmt(r.accuracy_mean), S_RC, f"{ds} {p} {meth} mean")
            N(f"rec{tag}{p}{mt}Sd", fmt(r.accuracy_sd), S_RC, f"{ds} {p} {meth} sd")
rm = csv("tdms-cnn-robustness", "recording_mcnemar.csv")
rm = rm[rm.vs.str.contains("whole")]
S_RM = rel(P("tdms-cnn-robustness", "recording_mcnemar.csv"))
c = rm[rm.dataset == "cmd"]
N("recCmdDiffMin", fmt(c.diff_points.min()), S_RM, "cmd min diff_points vs whole-recording TDMS (all)")
N("recCmdDiffMax", fmt(c.diff_points.max()), S_RM, "cmd max diff_points")
N("recCmdMaxP", pfmt(c.p.max()), S_RM, "cmd largest p")
h = rm[rm.dataset == "hmd"]
N("recHmdMinP", pfmt(h.p.min()), S_RM, "hmd smallest p")
N("nRecTests", ifmt(len(c)), S_RM, "cmd comparisons (3 protocols x 3 seeds x 2 aggregations x 2 TDMS variants)")

# ------------------------------------------------------------------ ablations (protocol D)
ab = csv("tdms-cnn-robustness", "ablation_mean_sd.csv")
S_AB = rel(P("tdms-cnn-robustness", "ablation_mean_sd.csv"))
VT = {"zeropad": "Zero", "nocoord": "Nocoord", "gap": "Gap", "plain": "Plain", "nosqrt": "Nosqrt", "zpnc": "Zpnc", "zpnc": "Zpnc", "zpnc48": "Small"}
for ds, tag in DS.items():
    for v, vt in VT.items():
        r = ab[(ab.dataset == ds) & (ab.variant == v)].iloc[0]
        N(f"ab{tag}{vt}", fmt(r.acc_mean), S_AB, f"{ds} {v} acc_mean")
        N(f"ab{tag}{vt}Diff", fmt(r.diff_mean), S_AB, f"{ds} {v} diff_mean vs full (same seeds)")
        ps = [float(x) for x in str(r.p_values).split()]
        N(f"ab{tag}{vt}Pmax", pfmt(max(ps)), S_AB, f"{ds} {v} largest per-seed McNemar p")
        N(f"ab{tag}{vt}Pmin", pfmt(min(ps)), S_AB, f"{ds} {v} smallest per-seed McNemar p")
    N(f"ab{tag}Full", fmt(ab[ab.dataset == ds].full_acc_mean_same_seeds.iloc[0]), S_AB, f"{ds} full_acc_mean_same_seeds")
# plain vs gap (how much the coordinate channels recover under a GAP head)
for ds, tag in DS.items():
    a = ab[ab.dataset == ds].set_index("variant")
    N(f"ab{tag}CoordRecover", fmt(a.loc["gap", "acc_mean"] - a.loc["plain", "acc_mean"]), S_AB, f"{ds} gap acc_mean - plain acc_mean")

# ------------------------------------------------------------------ check 1: 1-D vs 2-D
c1 = csv("tdms-cnn-checks", "check1_mean_sd.csv")
S_C1 = rel(P("tdms-cnn-checks", "check1_mean_sd.csv"))
M1 = {"h1 linear softmax": "Lin", "h2 MLP": "Mlp", "h3 1-D CNN": "Cnn", "1-NN, Bhattacharyya (MB)": "Nn"}
IN = {"TDMS marginal": "Marg", "pitch histogram": "Hist"}
for ds, tag in DS.items():
    for inp, it in IN.items():
        for meth, mt in M1.items():
            for p in PR:
                r = c1[(c1.dataset == ds) & (c1.input == inp) & (c1.method == meth) & (c1.protocol == p)].iloc[0]
                N(f"one{tag}{it}{mt}{p}", fmt(r.clip_acc_mean), S_C1, f"{ds} {inp} {meth} {p} clip_acc_mean")
                if r.n_seeds > 1:
                    N(f"one{tag}{it}{mt}{p}Sd", fmt(r.clip_acc_sd), S_C1, f"{ds} {inp} {meth} {p} clip_acc_sd")
d1 = csv("tdms-cnn-checks", "check1_diff_vs_full_cnn.csv")
S_D1 = rel(P("tdms-cnn-checks", "check1_diff_vs_full_cnn.csv"))
N("oneMaxP", pfmt(d1.max_p.max()), S_D1, "largest p over all 1-D models, protocols, seeds")
for ds, tag in DS.items():
    for p in PR:
        r = d1[(d1.dataset == ds) & (d1.input == "TDMS marginal") & (d1.method == "h3 1-D CNN") & (d1.protocol == p)].iloc[0]
        N(f"oneGap{tag}{p}", fmt(r.diff_mean), S_D1, f"{ds} h3 marginal {p} diff_mean vs full CNN")
    # share of the gain over TDMS MB already reached by the best 1-D model (protocol D)
    mb = float(pil[(pil.dataset == ds) & (pil.method == "TDMS 1-NN") & (pil.variant_or_setting == "MB") & (pil.protocol == "D")].clip_acc.iloc[0])
    h3 = float(c1[(c1.dataset == ds) & (c1.input == "TDMS marginal") & (c1.method == "h3 1-D CNN") & (c1.protocol == "D")].clip_acc_mean.iloc[0])
    N(f"oneGain{tag}", fmt(h3 - mb), f"{S_C1}; {S_PIL}", f"{ds} D h3 marginal mean - TDMS MB")

# ------------------------------------------------------------------ check 2: tonic shift (seed 42 retrained, protocol D)
rt = csv("tdms-cnn-checks", "check2_retrain_vs_original.csv")
S_RT = rel(P("tdms-cnn-checks", "check2_retrain_vs_original.csv"))
for ds, tag in DS.items():
    r = rt[(rt.dataset == ds) & (rt.fold.astype(str) == "pooled")].iloc[0]
    N(f"retrain{tag}", fmt(r.retrained_clip_acc), S_RT, f"{ds} pooled retrained_clip_acc")
    N(f"retrain{tag}Diff", fmt(r.diff_points, 2), S_RT, f"{ds} pooled diff_points")
    N(f"retrain{tag}P", pfmt(r.mcnemar_p), S_RT, f"{ds} pooled mcnemar_p")
sh = csv("tdms-cnn-checks", "check2_shift_curves.csv")
S_SH = rel(P("tdms-cnn-checks", "check2_shift_curves.csv"))
MT = {"TDMS-CNN": "Cnn", "TDMS 1-NN MB": "Mb", "TDMS 1-NN MKL": "Mkl"}
for ds, tag in DS.items():
    for meth, mt in MT.items():
        for s_, stag in [("1", "P"), ("-1", "M"), ("3", "PIII"), ("-3", "MIII"), ("5", "PV"), ("-5", "MV")]:
            r = sh[(sh.dataset == ds) & (sh.method == meth) & (sh["shift"].astype(str) == s_)].iloc[0]
            N(f"sh{tag}{mt}{stag}", fmt(r.clip_acc_minus_s0), S_SH, f"{ds} {meth} shift {s_} clip_acc_minus_s0")
        r = sh[(sh.dataset == ds) & (sh.method == meth) & (sh["shift"].astype(str) == "5")].iloc[0]
        N(f"sh{tag}{mt}AccV", fmt(r.clip_acc), S_SH, f"{ds} {meth} shift +5 clip_acc")
        r = sh[(sh.dataset == ds) & (sh.method == meth) & (sh["shift"].astype(str) == "5")].iloc[0]
        N(f"sh{tag}{mt}RelV", fmt(r.clip_acc_rel_s0_pct), S_SH, f"{ds} {meth} shift +5 clip_acc_rel_s0_pct")
big = sh[sh["shift"].astype(str).isin(["10", "-10", "20", "-20", "50", "70"])]
N("shBigMax", fmt(big.clip_acc.max()), S_SH, "max clip_acc for |s| >= 10 and s = 50, 70 (all methods, datasets)")
N("shBigVoteMax", fmt(big.vote_acc.max()), S_SH, "max vote_acc, same shifts")

# ------------------------------------------------------------------ TRF
ts = csv("tdms-cnn-trf", "summary_seeds.csv")
S_TS = rel(P("tdms-cnn-trf", "summary_seeds.csv"))
for meth, mt in [("cnn", "Cnn"), ("linear", "Lin"), ("tdms_mkl", "Mkl"), ("tdms_mb", "Mb"), ("majumder", "Maj")]:
    r = ts[(ts.method == meth) & (ts.task == "thaat")].iloc[0]
    N(f"trfThaat{mt}", fmt(r.clip_acc_pooled_mean), S_TS, f"{meth} thaat clip_acc_pooled_mean")
    N(f"trfSong{mt}", fmt(r.song_acc_pooled_mean), S_TS, f"{meth} thaat song_acc_pooled_mean")
    if meth in ("cnn", "linear"):
        N(f"trfThaat{mt}Sd", fmt(r.clip_acc_pooled_seedsd), S_TS, f"{meth} thaat clip_acc_pooled_seedsd")
        N(f"trfSong{mt}Sd", fmt(r.song_acc_pooled_seedsd), S_TS, f"{meth} thaat song_acc_pooled_seedsd")
    r = ts[(ts.method == meth) & (ts.task == "raga:mean_over_thaats")].iloc[0]
    N(f"trfRaga{mt}", fmt(r.clip_acc_foldmean_mean), S_TS, f"{meth} raga mean over thaats clip_acc_foldmean_mean")
    if meth in ("cnn", "linear"):
        N(f"trfRaga{mt}Sd", fmt(r.clip_acc_foldmean_seedsd), S_TS, f"{meth} raga mean over thaats seed sd")
bl = csv("tdms-cnn-trf", "baselines.csv")
S_BL = rel(P("tdms-cnn-trf", "baselines.csv"))
N("trfChance", fmt(bl[bl.task == "thaat"].chance.iloc[0]), S_BL, "thaat chance")
N("trfMajority", fmt(bl[bl.task == "thaat"].majority_mean.iloc[0]), S_BL, "thaat majority_mean")
N("trfRagaChance", fmt(bl[bl.task == "raga:mean_over_thaats"].chance.iloc[0]), S_BL, "raga chance mean over thaats")
tm = csv("tdms-cnn-trf", "mcnemar.csv")
S_TM = rel(P("tdms-cnn-trf", "mcnemar.csv"))
c = tm[(tm.method == "cnn")]
N("trfThaatMbMaxP", pfmt(c[(c.vs == "tdms_mb") & (c.task == "thaat")].p_value.max()), S_TM, "cnn vs tdms_mb thaat largest p")
N("trfThaatMajMaxP", pfmt(c[(c.vs == "majumder") & (c.task == "thaat")].p_value.max()), S_TM, "cnn vs majumder thaat largest p")
N("trfRagaMbMaxP", pfmt(c[(c.vs == "tdms_mb") & (c.task != "thaat")].p_value.max()), S_TM, "cnn vs tdms_mb raga largest p")
N("trfRagaMbDiff", fmt(c[(c.vs == "tdms_mb") & (c.task != "thaat")]["diff"].mean()), S_TM, "cnn vs tdms_mb raga mean diff over seeds")
N("trfTrainSongs", "3", "experiments/tdms-cnn-trf/results/DEVIATIONS.md", "about 3 training songs per raga (one of 4 held out for validation)")
N("trfRefSongs", "4", "experiments/tdms-cnn-trf/results/DEVIATIONS.md", "TDMS reference uses all 4 training songs per raga")
N("trfRagaClipsMin", "59", "experiments/tdms-cnn-trf/results/RESULTS.md", "smallest per-thaat training set (clips)")
N("trfRagaClipsMax", "149", "experiments/tdms-cnn-trf/results/RESULTS.md", "largest per-thaat training set (clips)")

# ------------------------------------------------------------------ literature (values reported by the authors)
for k, v, src in [
    ("litTdmsHmd", "97.7", "Gulati et al. 2016, Table 1"), ("litTdmsCmd", "86.7", "Gulati et al. 2016"),
    ("litEpcdHmd", "91.7", "EPCD as re-run by Gulati et al. 2016"), ("litEpcdCmd", "73.1", "Gulati et al. 2016"),
    ("litEvsmHmd", "83.0", "EVSM as re-run by Gulati et al. 2016"), ("litEvsmCmd", "68.1", "Gulati et al. 2016"),
    ("litSrgmSingle", "84.6", "DeepSRGM single model"), ("litSrgmEns", "88.1", "DeepSRGM 4-model ensemble"),
    ("litSrgmTen", "97.1", "DeepSRGM 10 ragas"),
    ("litSpdHmd", "99", "Narasinh & G 2023 abstract and Table 1 (verified from arXiv 2308.16421 text)"),
    ("litSpdCmd", "88.13", "Narasinh & G 2023"),
    ("litPeriCmd", "90.3", "Peri 2020 thesis"), ("litPeriHmd", "95.6", "Peri 2020 thesis"),
    ("litRajHmd", "93.7", "Rajadnya & Joshi 2021 abstract"),
    ("litPhonoSong", "98.9", "PhonoNet abstract (full songs)"), ("litPhonoChunk", "78.9", "PhonoNet abstract (chunks)"),
    ("litShah", "99.51", "Shah 2021"), ("litNatesan", "95.31", "Natesan 2024 (validation)"),
    ("litMaj", "98.85", "Majumder 2025"), ("litBhagya", "75.83", "Bhagyalakshmi & Anandaraju 2025 abstract"),
    ("litSwaraCmd", "79.9", "Singh & Biswas 2021 abstract"), ("litSwaraHmd", "90.4", "Singh & Biswas 2021 abstract"),
    ("litChordiaCv", "99.0", "Chordia & Rae 2007 (10-fold CV over segments)"),
    ("litChordiaUnseen", "75", "Chordia & Rae 2007 (unseen performances)"),
    ("litKapoorPapers", "294", "Kapoor & Narayanan 2023"),
    ("litKapoorFields", "17", "Kapoor & Narayanan 2023"),
    ("litChordiaRagas", "31", "Chordia & Rae 2007 (31 rags)"),
    ("litClaytonSingers", "3", "Clayton et al. 2022 (3 singers)"),
    ("litRoySingers", "11", "Roychowdhury & Rao 2025 (11 singers)"),
    ("litNatesanRagas", "172", "Natesan 2024 ragas"),
]:
    N(k, v, src, "reported by the authors")
maj = csv("majumder2025-reevaluation", "summary.csv")
o = maj[(maj.protocol == "O") & (maj.model == "thaat")].iloc[0]
N("repMaj", fmt(100 * o.test_clip_acc), rel(P("majumder2025-reevaluation", "summary.csv")), "O thaat test_clip_acc (re-run, original split)")

# ------------------------------------------------------------------ clip length, environment, misc
N("clipSec", fmt(tp["hmd"]["n_frames_min"] * tp["hmd"]["hop_s_values"][1], 0), rel(P("clip-leakage-compmusic", "tdms_params.json")),
  "n_frames_min x hop (6750 x 4.444 ms)")
env = open(P("tdms-cnn-checks", "environment.txt"), encoding="utf-8").read()
import re as _re
S_ENV = rel(P("tdms-cnn-checks", "environment.txt"))
N("pyVer", _re.search(r"python (\d+\.\d+\.\d+)", env).group(1), S_ENV, "python")
N("torchVer", _re.search(r"torch (\d+\.\d+\.\d+)", env).group(1), S_ENV, "torch")
N("cudaVer", _re.search(r"cuda (\d+\.\d+)", env).group(1), S_ENV, "cuda")
N("npVer", _re.search(r"numpy (\d+\.\d+\.\d+)", env).group(1), S_ENV, "numpy")
N("spVer", _re.search(r"scipy (\d+\.\d+\.\d+)", env).group(1), S_ENV, "scipy")
N("sklVer", _re.search(r"scikit-learn (\d+\.\d+\.\d+)", env).group(1), S_ENV, "scikit-learn")
N("pdVer", _re.search(r"pandas (\d+\.\d+\.\d+)", env).group(1), S_ENV, "pandas")
N("osVer", _re.search(r"Windows-(\d+)", env).group(1), S_ENV, "os")
N("cpuNum", _re.search(r"Ultra (\d+)", env).group(1), S_ENV, "cpu")
N("cpuModel", _re.search(r"Ultra \d+ (\d+)HX", env).group(1), S_ENV, "cpu")
N("gpuModel", _re.search(r"RTX (\d+)", env).group(1), S_ENV, "gpu")
for k, v in [("shiftA", "1"), ("shiftB", "3"), ("shiftC", "5")]:
    N(k, v, rel(P("tdms-cnn-checks", "check2_shift_curves.csv")), "shift value (bins) shown in Table VII")
N("ramGb", "24", "installed memory (24 GB; experiments/tdms-cnn-checks/results/environment.txt shows 23.4 GB usable)", "RAM")
N("litHigh", "95", "reported accuracies of Shah et al. 2021 (99.51), Natesan 2024 (95.31) and Majumder & Bhattacharya 2025 (98.85) are all above 95", "threshold")
for ds, tag in DS.items():
    a = ab[ab.dataset == ds].set_index("variant")
    N(f"ab{tag}GridGain", fmt(a.loc["zpnc", "acc_mean"] - a.loc["zpnc48", "acc_mean"]), S_AB, f"{ds} zpnc acc_mean - zpnc48 acc_mean")

# ------------------------------------------------------------------ magnitudes of negative differences ("costs X points")
for name, text, src, how in list(LEDGER):
    if name.endswith("Diff") or name.startswith("oneGap") or name.startswith("sh") and name[-1] in "PMVI" and not name.endswith(("AccV", "RelV")):
        if text.startswith(r"\ensuremath{-}"):
            N(name + "Loss" if not name.endswith("Diff") else name[:-4] + "Loss", text[len(r"\ensuremath{-}"):], src, how + " (magnitude)")

# ------------------------------------------------------------------ write
with open(os.path.join(HERE, "numbers.tex"), "w", encoding="utf-8") as fh:
    fh.write("%% Generated by tools/paper_numbers.py from experiments/*/results/. Do not edit.\n")
    for name, text, _, _ in LEDGER:
        fh.write(f"\\newcommand{{\\{name}}}{{{text}}}\n")
with open(os.path.join(HERE, "numbers.md"), "w", encoding="utf-8") as fh:
    fh.write("# Number ledger (generated by tools/paper_numbers.py; do not edit)\n\n"
             "p-values below 1e-300 are written as the bound 10^{-300} and used in main.tex only after '<'.\n\n"
             "| Macro | Value | Source | How |\n|---|---|---|---|\n")
    for name, text, src, how in LEDGER:
        fh.write(f"| `\\{name}` | {text} | `{src}` | {how} |\n")
if __name__ == "__main__":
    import sys
    print(f"{len(LEDGER)} macros written to tools/numbers.tex and tools/numbers.md")
    if "--compare" in sys.argv:
        other = sys.argv[sys.argv.index("--compare") + 1]
        macros = lambda path: [l.rstrip("\n") for l in open(path, encoding="utf-8") if not l.startswith("%")]
        a, b = macros(os.path.join(HERE, "numbers.tex")), macros(other)
        if a == b:
            print(f"identical: all {len(a)} macro lines match {other}")
        else:
            import difflib
            print("".join(difflib.unified_diff([x + "\n" for x in b], [x + "\n" for x in a], other, "tools/numbers.tex")))
            sys.exit(1)
