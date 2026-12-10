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
import json, math, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "experiments")
P = lambda exp, *a: os.path.join(R, exp, "results", *a)
rel = lambda p: os.path.relpath(p, os.path.join(HERE, "..")).replace(os.sep, "/")

LEDGER = []  # (macro, text, source, how)



def ifmt(n):
    return f"{int(n):,}".replace(",", "{,}")


def _rnd(x, nd, how):
    """Round x to nd decimals: 'near' (nearest), 'up' (ceiling) or 'down' (floor).
    Values printed as an upper bound (p <=, 'at most', 'at or below') use 'up'; lower bounds use 'down'."""
    k = 10 ** nd
    if how == "up":
        return math.ceil(x * k - 1e-9) / k
    if how == "down":
        return math.floor(x * k + 1e-9) / k
    return round(x, nd)


def fmt(x, nd=1, how="near"):
    t = f"{(x if how == 'near' else _rnd(x, nd, how)):.{nd}f}"
    if t.startswith("-"):
        t = t[1:] if float(t) == 0 else r"\ensuremath{-}" + t[1:]
    return t


def pfmt(p, how="near"):
    if p < 1e-10:
        # such p-values come only from clip-level tests that treat clips of one recording as independent
        raise ValueError(f"p = {p}: clip-level p-values are not used; give a recording-clustered bootstrap interval")
    if p >= 0.001:
        return f"{_rnd(p, 3, how):.3f}"
    e = math.floor(math.log10(p))
    m = _rnd(p / 10 ** e, 1, how)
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
N("semitoneBinsTwo", "20", "derived: 200 cents / 10 cents per bin (shifts +-20 in experiments/tdms-cnn-checks/results/check2_shift_curves.csv)", "")

lab = csv("trf-pitch-control", "label_inventory.csv")
ti = json.load(open(P("tdms-cnn-trf", "inputs_info.json")))
s = rel(P("trf-pitch-control", "label_inventory.csv"))
N("nTrfThaat", ifmt(lab.thaat.nunique()), s, "unique thaat")
N("nTrfRaga", ifmt(lab.raga.nunique()), s, "unique raga")
N("nTrfSongs", ifmt(lab.n_sampled.sum()), s, "sum n_sampled")
N("nTrfPerRaga", ifmt(lab.n_sampled.iloc[0]), s, "n_sampled per raga")
N("nTrfClips", ifmt(ti["n_clips"]), rel(P("tdms-cnn-trf", "inputs_info.json")), "n_clips")
N("nTrfNoTdms", ifmt(ti["n_no_tdms"]), rel(P("tdms-cnn-trf", "inputs_info.json")), "n_no_tdms")

# ------------------------------------------------------------------ data distribution (clips per class, clips per recording)
nfmt = lambda x: ifmt(x) if float(x) == int(x) else fmt(x)
for ds, tag in DS.items():
    cf = csv("clip-leakage-compmusic", f"clip_folds_{ds}.csv")
    s = rel(P("clip-leakage-compmusic", f"clip_folds_{ds}.csv"))
    pr, rc = cf.groupby("raga_id").size(), cf.groupby("mbid").size()
    N(f"n{tag}ClipRagaMin", nfmt(pr.min()), s, "min clips per raga (rows grouped by raga_id)")
    N(f"n{tag}ClipRagaMed", nfmt(pr.median()), s, "median clips per raga")
    N(f"n{tag}ClipRagaMax", nfmt(pr.max()), s, "max clips per raga")
    N(f"n{tag}ClipRecMin", nfmt(rc.min()), s, "min clips per recording (rows grouped by mbid)")
    N(f"n{tag}ClipRecMax", nfmt(rc.max()), s, "max clips per recording")
ci = csv("trf-pitch-control", "clips_index.csv")
s = rel(P("trf-pitch-control", "clips_index.csv"))
pt = ci.groupby("thaat").size()
N("nTrfClipThaatMin", nfmt(pt.min()), s, "min clips per thaat")
N("nTrfClipThaatMed", nfmt(pt.median()), s, "median clips per thaat")
N("nTrfClipThaatMax", nfmt(pt.max()), s, "max clips per thaat")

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
                  ("setFolds", "5", "folds per protocol"), ("setGridSmall", "48", "zpnc48 grid size")]:
    N(k, v, CODE, how)
for k, v in [("seedA", "42"), ("seedB", "142"), ("seedC", "242")]:
    N(k, v, CODE, "seed")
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
N("cnnMaxSd", fmt(sd[sd.method == "TDMS-CNN"].clip_acc_sd.max(), how="up"), S_SD, "max clip_acc_sd, TDMS-CNN, all ds/protocols (upper bound, rounded up)")

gain = csv("tdms-cnn-robustness", "gain_vs_tdms_mean_sd.csv")
S_G = rel(P("tdms-cnn-robustness", "gain_vs_tdms_mean_sd.csv"))
for ds, tag in DS.items():
    for p in PR:
        r = gain[(gain.dataset == ds) & (gain.protocol == p) & (gain.method == "TDMS-CNN") & (gain.vs == "TDMS MB")].iloc[0]
        N(f"gain{tag}{p}", fmt(r.gain_mean), S_G, f"{ds} {p} TDMS-CNN vs TDMS MB gain_mean")
g = gain[(gain.method == "TDMS-CNN") & (gain.vs == "TDMS MB")]
N("gainMin", fmt(g.gain_mean.min()), S_G, "min gain_mean TDMS-CNN vs MB")
N("gainMax", fmt(g.gain_mean.max()), S_G, "max gain_mean TDMS-CNN vs MB")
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
N("recCmdMaxP", pfmt(c.p.max(), "up"), S_RM, "cmd largest p (upper bound, rounded up)")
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
N("shBigMax", fmt(big.clip_acc.max(), how="up"), S_SH, "max clip_acc for |s| >= 10 and s = 50, 70 (all methods, datasets)")
N("shBigVoteMax", fmt(big.vote_acc.max(), how="up"), S_SH, "max vote_acc, same shifts")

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
    ("litChordiaPerformers", "19", "Chordia & Rae 2007, abstract ('31 different raags by 19 different performers'), ISMIR 2007 proceedings PDF"),
    ("litClaytonSingers", "3", "Clayton et al. 2022 (3 singers)"),
    ("litRoySingers", "11", "Roychowdhury & Rao 2025 (11 singers)"),
    ("litNatesanRagas", "172", "Natesan 2024 ragas"),
]:
    N(k, v, src, "reported by the authors")
# publication years for the comparison table, read from references.bib
_bib = open(os.path.join(HERE, "references.bib"), encoding="utf-8").read()
for tag, key in [("Evsm", "gulati2016vsm"), ("Epcd", "chordia2013joint"), ("Raj", "rajadnya2021cooccurrence"),
                 ("Tdms", "gulati2016tdms"), ("Srgm", "madhusudhan2019deepsrgm"), ("Peri", "peri2020raga"),
                 ("Spd", "narasinh2023spd"), ("Shah", "shah2021raga"), ("Maj", "majumder2025thaat")]:
    _m = re.search(r"@\w+\{" + key + r",.*?year\s*=\s*\{(\d{4})\}", _bib, flags=re.S)
    assert _m, key
    N(f"yr{tag}", _m.group(1), f"references.bib ({key})", "year field")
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
N("cpuCores", _re.search(r"(\d+) cores", env).group(1), S_ENV, "cpu cores")
_envt = open(P("tdms-cnn-trf", "environment.txt"), encoding="utf-8").read()
N("trfThreads", _re.search(r"per training process: (\d+)", _envt).group(1), rel(P("tdms-cnn-trf", "environment.txt")),
  "torch threads per TRF training process (device: cpu)")
N("centsSemitone", "100", "Koduri et al. 2011, sec. 6 ('100 cents = 1 semitone'); DeepSRGM 2019, sec. 3.1.3", "cents per semitone (definition)")
for k, v in [("shiftA", "1"), ("shiftB", "3"), ("shiftC", "5")]:
    N(k, v, rel(P("tdms-cnn-checks", "check2_shift_curves.csv")), "shift value (bins) shown in Table VII")
N("ramGb", "24", "installed memory (24 GB; experiments/tdms-cnn-checks/results/environment.txt shows 23.4 GB usable)", "RAM")
N("litHigh", "95", "reported accuracies of Shah et al. 2021 (99.51), Natesan 2024 (95.31) and Majumder & Bhattacharya 2025 (98.85) are all above 95", "threshold")
for ds, tag in DS.items():
    a = ab[ab.dataset == ds].set_index("variant")
    N(f"ab{tag}GridGain", fmt(a.loc["zpnc", "acc_mean"] - a.loc["zpnc48", "acc_mean"]), S_AB, f"{ds} zpnc acc_mean - zpnc48 acc_mean")


# ------------------------------------------------------------------ added in the revision of 10 Dec 2026
# chance level (balanced classes)
for ds, tag in DS.items():
    j = json.load(open(P("tdms2016-reevaluation" if ds == "hmd" else "tdms2016-carnatic-reevaluation", "dataset_check.json")))["counts"]
    N(f"chance{tag}", fmt(100 / j["n_ragas"]), "derived: 100 / n_ragas (dataset_check.json; balanced classes)", "chance level (%)")
# learned linear classifier vs 1-NN, and TDMS-CNN vs linear (protocol D, clip accuracy, means over seeds)
for ds, tag in DS.items():
    r = gain[(gain.dataset == ds) & (gain.protocol == "D") & (gain.method == "Linear softmax") & (gain.vs == "TDMS MB")].iloc[0]
    N(f"linGain{tag}", fmt(r.gain_mean), S_G, f"{ds} D Linear softmax vs TDMS MB gain_mean")
    a = sd[(sd.dataset == ds) & (sd.protocol == "D")].set_index("method")
    N(f"cnnOverLin{tag}", fmt(a.loc["TDMS-CNN", "clip_acc_mean"] - a.loc["Linear softmax", "clip_acc_mean"]), S_SD,
      f"{ds} D TDMS-CNN clip_acc_mean - Linear softmax clip_acc_mean (difference before rounding)")
# parameter counts of the GAP variants: (c) and (d) differ only by the coordinate-channel weights
for ds, tag in DS.items():
    g_ = ri[(ri.dataset == ds) & (ri.model == "cnn")]
    npg, npp = int(g_[g_.variant == "gap"].n_params.iloc[0]), int(g_[g_.variant == "plain"].n_params.iloc[0])
    N(f"nParGap{tag}", ifmt(npg), s, f"{ds} gap cnn n_params")
    N(f"nParCoordDiff{tag}", ifmt(npg - npp), s, f"{ds} gap n_params - plain n_params")
# TRF: songs with at least one full 30 s clip (song accuracy is over these)
N("nTrfSongsClip", ifmt(ci.song_id.nunique()), rel(P("trf-pitch-control", "clips_index.csv")),
  "unique song_id with at least one clip (trf-pitch-control DEVIATIONS.md item 14)")
# TRF raga within thaat: the same aggregation as Table V (mean over thaats)
_rc = ts[(ts.method == "cnn") & (ts.task == "raga:mean_over_thaats")].clip_acc_foldmean_mean.iloc[0]
_rb = ts[(ts.method == "tdms_mb") & (ts.task == "raga:mean_over_thaats")].clip_acc_foldmean_mean.iloc[0]
N("trfRagaMeanGap", fmt(_rb - _rc), S_TS, "tdms_mb minus cnn, raga mean over thaats (clip_acc_foldmean_mean)")
# pitch CNN baseline (arm A) architecture and recipe, from its RESULTS.md
_pr = open(P("pitch-cnn-reevaluation", "RESULTS.md"), encoding="utf-8").read()
S_PR = rel(P("pitch-cnn-reevaluation", "RESULTS.md"))
_m = re.search(r"chunks of (\d+) × (\d+)", _pr)
N("pitchH", _m.group(1), S_PR, "chunk height (pitch bins)")
N("pitchW", _m.group(2), S_PR, "chunk width (time steps)")
N("nParPitchHmd", ifmt(int(re.search(r"Parameters: ([\d,]+) \(HMD", _pr).group(1).replace(",", ""))), S_PR, "arm A parameters, HMD")
N("pitchEpochs", re.search(r"epochs cap (\d+)", _pr).group(1), S_PR, "epoch cap")
# 48 x 48 grid: bin width
N("setGridCents", ifmt(1200 / 48), "derived: 1200 cents / 48 bins (train_fold.py zpnc48)", "bin width of the 48 x 48 grid")


# ------------------------------------------------------------------ revision of 10 Dec 2026 (second round)
def ci(lo, hi, nd=1):
    """95% interval as printed: '[lo, hi]', rounded outward (lower end down, upper end up)."""
    return f"[{fmt(lo, nd, 'down')}, {fmt(hi, nd, 'up')}]"


def excl(r):
    return r.ci_lo > 0 or r.ci_hi < 0


# recording-clustered bootstrap (experiments/tdms-cnn-bootstrap/results/)
BT = "tdms-cnn-bootstrap"
N("setBoot", "10{,}000", rel(P(BT, "RESULTS.md")), "bootstrap draws (Method section)")
N("ciLevel", "95", rel(P(BT, "RESULTS.md")), "percentile interval level (Method section)")
bcc = csv(BT, "clip_comparisons.csv")
S_BCC = rel(P(BT, "clip_comparisons.csv"))
for cmp_ in ["TDMS-CNN - TDMS 1-NN MB", "Linear softmax - TDMS 1-NN MB", "TDMS-CNN - Linear softmax"]:
    assert (bcc[bcc.comparison == cmp_].ci_lo > 0).all(), cmp_  # claim: every interval excludes zero
x = bcc[bcc.comparison == "TDMS-CNN - TDMS 1-NN MB"]
N("gainLoMin", fmt(x.ci_lo.min(), how="down"), S_BCC, "smallest lower end of the 95% interval, TDMS-CNN - TDMS 1-NN MB, all ds/protocols (rounded down)")
bab = csv(BT, "ablations.csv")
S_BAB = rel(P(BT, "ablations.csv"))
AB_B = {"Zero": "(a) zero padding", "Nocoord": "(b) no coordinate channels", "Gap": "(c) global-average-pooling head",
        "Plain": "(d) plain CNN", "Nosqrt": "(e) no square-root input", "Zpnc": "(f) zero padding", "Small": "(f48)"}
for ds, tag in DS.items():
    for vt, pre in AB_B.items():
        r = bab[(bab.dataset == ds) & bab.comparison.str.startswith(pre)].iloc[0]
        N(f"ab{tag}{vt}Ci", ci(r.ci_lo, r.ci_hi, 2), S_BAB, f"{ds} {r.comparison}: 95% interval (seeds {r.seeds}), rounded outward")
# claims checked: (c), (d), (g) exclude zero on both; (a), (b) exclude on HMD, include on CMD; (e) includes on both
for ds in DS:
    for pre in ["(c) ", "(d) ", "(f48)"]:
        assert excl(bab[(bab.dataset == ds) & bab.comparison.str.startswith(pre)].iloc[0])
    for pre in ["(a) ", "(b) "]:
        assert excl(bab[(bab.dataset == ds) & bab.comparison.str.startswith(pre)].iloc[0]) == (ds == "hmd")
    assert not excl(bab[(bab.dataset == ds) & bab.comparison.str.startswith("(e) ")].iloc[0])
bod = csv(BT, "onedim.csv")
x = bod[bod.comparison.str.endswith("- full TDMS-CNN")]
assert (x.ci_hi < 0).all()
N("oneHiMin", fmt(-x.ci_hi.max(), how="down"), rel(P(BT, "onedim.csv")),
  "every 1-D model minus full TDMS-CNN (all ds, protocols): interval ends at least this many points below zero (magnitude of the largest upper end, rounded down)")
btc = csv(BT, "tonic_checks.csv")
assert not btc[btc.comparison.str.startswith("retrained")].apply(excl, axis=1).any()  # claim: retrained matches original
brl = csv(BT, "recording_level.csv")
brl = brl[brl.comparison.str.contains("whole recording")]
assert not brl[brl.dataset == "hmd"].apply(excl, axis=1).any() and brl[brl.dataset == "cmd"].apply(excl, axis=1).all()
btr = csv(BT, "trf.csv")
S_BTR = rel(P(BT, "trf.csv"))
for key, cmp_ in [("trfThaatGain", "TDMS-CNN - TDMS 1-NN MB: thaat, clip accuracy"), ("trfSongGain", "TDMS-CNN - TDMS 1-NN MB: thaat, song accuracy"),
                  ("trfRagaPooled", "TDMS-CNN - TDMS 1-NN MB: raga within thaat, clips pooled over thaats")]:
    r = btr[btr.comparison == cmp_].iloc[0]
    N(key, fmt(r.estimate), S_BTR, f"{cmp_}: seed-mean difference")
    N(key + "Ci", ci(r.ci_lo, r.ci_hi), S_BTR, f"{cmp_}: 95% interval, rounded outward")
assert not excl(btr[btr.comparison == "TDMS-CNN - TDMS 1-NN MB: thaat, song accuracy"].iloc[0])
btp = csv(BT, "trf_per_seed.csv")
x = btp[btp.comparison == "TDMS-CNN - TDMS 1-NN MB: thaat, song accuracy"]
assert len(x) == 3
N("trfSongMcMin", pfmt(x.p_mcnemar.min(), "down"), rel(P(BT, "trf_per_seed.csv")), "smallest per-seed exact McNemar p, song level (one song = one item), TDMS-CNN vs TDMS MB, thaat (rounded down)")

# nearest-neighbour baselines (experiments/tdms-cnn-nn-baselines/results/)
NB = "tdms-cnn-nn-baselines"
bv = csv(NB, "best_variants.csv")
bv = bv[bv.selection == "best (validation)"]
S_BV = rel(P(NB, "best_variants.csv"))
assert (bv.variant == "clip k-NN").all() and (bv.distance == "MB").all()
bb = csv(NB, "bootstrap_cnn_minus_baseline.csv")
S_BB = rel(P(NB, "bootstrap_cnn_minus_baseline.csv"))
sv = csv(NB, "summary_variants.csv")
S_SV = rel(P(NB, "summary_variants.csv"))
kg = []
for ds, tag in DS.items():
    ks = set(bv[bv.dataset == ds].k)
    assert len(ks) == 1
    N(f"knnK{tag}", ifmt(ks.pop()), S_BV, f"{ds} k of the validation-selected clip k-NN (MB)")
    for p in PR:
        r = bv[(bv.dataset == ds) & (bv.protocol == p)].iloc[0]
        N(f"knn{tag}{p}", fmt(r.clip_acc), S_BV, f"{ds} {p} best (validation) clip k-NN MB clip_acc")
        N(f"knnVote{tag}{p}", fmt(r.vote_acc), S_BV, f"{ds} {p} best (validation) clip k-NN MB vote_acc")
        b = bb[(bb.dataset == ds) & (bb.protocol == p) & (bb.variant == "clip k-NN") & (bb.distance == "MB")].iloc[0]
        assert b.k == r.k and abs(b.baseline_clip_acc - r.clip_acc) < 1e-9
        N(f"knnGain{tag}{p}", fmt(b["diff"]), S_BB, f"{ds} {p} TDMS-CNN (seed mean) - clip k-NN MB, diff")
        kg.append(b)
kg = pd.DataFrame(kg)
assert (kg.ci95_lo > 0).all()
N("knnGainMin", fmt(kg["diff"].min()), S_BB, "min diff TDMS-CNN - clip k-NN MB over ds/protocols")
N("knnGainMax", fmt(kg["diff"].max()), S_BB, "max diff")
N("knnGainLoMin", fmt(kg.ci95_lo.min(), how="down"), S_BB, "smallest lower end of the 95% interval (rounded down)")
# decomposition of the protocol-D gain over 1-NN (MB): neighbours, learned linear classifier, CNN
for ds, tag in DS.items():
    nn1 = sv[(sv.dataset == ds) & (sv.protocol == "D") & (sv.variant == "clip 1-NN (existing)") & (sv.distance == "MB")].clip_acc.iloc[0]
    knn = bv[(bv.dataset == ds) & (bv.protocol == "D")].clip_acc.iloc[0]
    lin = sd[(sd.dataset == ds) & (sd.protocol == "D") & (sd.method == "Linear softmax")].clip_acc_mean.iloc[0]
    N(f"knnOverNn{tag}", fmt(knn - nn1), f"{S_BV}; {S_SV}", f"{ds} D clip k-NN MB - clip 1-NN MB (clip_acc)")
    N(f"linOverKnn{tag}", fmt(lin - knn), f"{S_SD}; {S_BV}", f"{ds} D Linear softmax clip_acc_mean - clip k-NN MB clip_acc")

# composition overlap (experiments/tdms-cnn-composition/results/), primary definition mb_title_strict; reviewed for the upper end
CP = "tdms-cnn-composition"
ov = csv(CP, "overlap_by_protocol.csv")
S_OV = rel(P(CP, "overlap_by_protocol.csv"))
asu = csv(CP, "accuracy_seen_unseen.csv")
S_ASU = rel(P(CP, "accuracy_seen_unseen.csv"))
for ds, tag in DS.items():
    o = ov[(ov.dataset == ds) & (ov.definition == "mb_title_strict")]
    N(f"comp{tag}Min", fmt(o.pct_seen.min()), S_OV, f"{ds} mb_title_strict min pct_seen over D, E, F")
    N(f"comp{tag}Max", fmt(o.pct_seen.max()), S_OV, f"{ds} mb_title_strict max pct_seen over D, E, F")
    o = ov[(ov.dataset == ds) & (ov.definition == "mb_title_reviewed")]
    N(f"comp{tag}RevMax", fmt(o.pct_seen.max()), S_OV, f"{ds} mb_title_reviewed max pct_seen over D, E, F")
    a = asu[(asu.dataset == ds) & (asu.definition == "mb_title_strict") & (asu.comparison == "not_seen")]
    c_ = a[a.metric == "TDMS-CNN clip (seed mean)"]
    m_ = a[a.metric == "TDMS 1-NN MB clip"]
    if ds == "cmd":
        assert (c_.diff_seen_minus_unseen < 0).all()
        N("compCmdLowMin", fmt(-c_.diff_seen_minus_unseen.max()), S_ASU, "cmd TDMS-CNN clip: seen minus not seen, smallest magnitude (all negative)")
        N("compCmdLowMax", fmt(-c_.diff_seen_minus_unseen.min()), S_ASU, "cmd TDMS-CNN clip: seen minus not seen, largest magnitude")
    else:
        assert (c_.diff_seen_minus_unseen > 0).all() and (c_.change_when_seen_removed < 0).all() and (m_.change_when_seen_removed < 0).all()
        N("compHmdDiffMin", fmt(c_.diff_seen_minus_unseen.min()), S_ASU, "hmd TDMS-CNN clip: seen minus not seen, min over D, E, F")
        N("compHmdDiffMax", fmt(c_.diff_seen_minus_unseen.max()), S_ASU, "hmd TDMS-CNN clip: seen minus not seen, max")
        N("compHmdCnnMin", fmt(-c_.change_when_seen_removed.max()), S_ASU, "hmd TDMS-CNN clip: drop when seen recordings are removed, min over D, E, F")
        N("compHmdCnnMax", fmt(-c_.change_when_seen_removed.min()), S_ASU, "hmd TDMS-CNN clip: drop when removed, max")
        N("compHmdMbMin", fmt(-m_.change_when_seen_removed.max()), S_ASU, "hmd TDMS 1-NN MB clip: drop when removed, min")
        N("compHmdMbMax", fmt(-m_.change_when_seen_removed.min()), S_ASU, "hmd TDMS 1-NN MB clip: drop when removed, max")
        # the gain over 1-NN does not shrink when seen recordings are removed (protocol-wise)
        for p in PR:
            cc_, mm_ = c_[c_.protocol == p].iloc[0], m_[m_.protocol == p].iloc[0]
            assert cc_.acc_seen_removed - mm_.acc_seen_removed > cc_.acc_all - mm_.acc_all

# ------------------------------------------------------------------ CCIS version (added 10 Dec 2026)
# Ganguli, Senturk & Guedes, ISMIR 2022: TDMS adapted to makam, SVM. Values from the abstract, as reported.
NC = "Ganguli, Senturk & Guedes 2022, abstract"
N("litGanguliAcc", "77.2", NC, "reported by the authors (accuracy, %)")
N("litGanguliRec", ifmt(1000), NC, "reported by the authors (recordings)")
N("litGanguliMakam", "50", NC, "reported by the authors (makams)")

# median clips per recording (the IEEE version gives only the range)
for ds, tag in DS.items():
    cf = csv("clip-leakage-compmusic", f"clip_folds_{ds}.csv")
    N(f"n{tag}ClipRecMed", nfmt(cf.groupby("mbid").size().median()), rel(P("clip-leakage-compmusic", f"clip_folds_{ds}.csv")),
      "median clips per recording (rows grouped by mbid)")

# ------------------------------------------------------------------ review fixes (10 Dec 2026, third round)
BX = "tdms-cnn-bootstrap-extra"
bxr = csv(BX, "recording_clustered.csv")
bxa = csv(BX, "artist_clustered.csv")
S_BXR, S_BXA = rel(P(BX, "recording_clustered.csv")), rel(P(BX, "artist_clustered.csv"))
one_ = lambda df, **kw: df.loc[pd.concat([df[k] == v for k, v in kw.items()], axis=1).all(axis=1)].iloc[0]
# gain breakdown, protocol D: k-NN over 1-NN, linear over k-NN, CNN over linear (recording-clustered, stratified)
for ds, tag in DS.items():
    for name, cmp_, old in [("knnOverNn", "clip k-NN MB - clip 1-NN MB", f"knnOverNn{tag}"),
                            ("linOverKnn", "Linear softmax - clip k-NN MB", f"linOverKnn{tag}"),
                            ("cnnOverLin", "TDMS-CNN - Linear softmax", f"cnnOverLin{tag}")]:
        r = one_(bxr, dataset=ds, protocol="D", comparison=cmp_)
        assert fmt(r.estimate) == dict((l[0], l[1]) for l in LEDGER)[old], (old, r.estimate)
        assert r.ci_lo > 0
        N(f"{name}{tag}Ci", ci(r.ci_lo, r.ci_hi), S_BXR, f"{ds} D {cmp_}: 95% interval (recording-clustered, seed mean), rounded outward")
for cmp_ in ["clip k-NN MB - clip 1-NN MB", "Linear softmax - clip k-NN MB", "TDMS-CNN - Linear softmax"]:
    assert (bxr[bxr.comparison == cmp_].ci_lo > 0).all()  # claim: every step excludes zero in every ds/protocol
# same model, 2-D surface vs 1-D marginal (linear softmax), protocol D
for ds, tag in DS.items():
    r = one_(bxr, dataset=ds, protocol="D", comparison="Linear softmax (2-D surface) - linear softmax (1-D TDMS marginal)")
    assert r.ci_lo > 0
    N(f"linTwoOverOne{tag}", fmt(r.estimate), S_BXR, f"{ds} D linear softmax 2-D minus linear softmax on the 1-D marginal")
    N(f"linTwoOverOne{tag}Ci", ci(r.ci_lo, r.ci_hi), S_BXR, f"{ds} D same comparison: 95% interval, rounded outward")
r = bod[(bod.dataset == "hmd") & (bod.protocol == "D") & (bod.comparison == "TDMS marginal, h3 1-D CNN - 2-D linear softmax")].iloc[0]
assert not excl(r)
N("oneCnnOverLinHmd", fmt(r.estimate), rel(P(BT, "onedim.csv")), "hmd D 1-D CNN on marginal minus 2-D linear softmax (seed mean)")
N("oneCnnOverLinHmdCi", ci(r.ci_lo, r.ci_hi), rel(P(BT, "onedim.csv")), "same: 95% interval (includes zero), rounded outward")
# artist-clustered (unstratified) intervals
x = bxa[bxa.protocol.isin(["E", "F"]) & (bxa.comparison == "TDMS-CNN - clip k-NN MB")]
assert (x.ci_lo > 0).all()
N("artKnnLoMin", fmt(x.ci_lo.min(), how="down"), S_BXA, "smallest lower end, artist-clustered TDMS-CNN - clip k-NN MB, E and F, both ds (rounded down)")
x = bxa[bxa.protocol.isin(["E", "F"]) & (bxa.comparison == "TDMS-CNN - clip 1-NN MB")]
assert (x.ci_lo > 0).all()
N("artNnLoMin", fmt(x.ci_lo.min(), how="down"), S_BXA, "smallest lower end, artist-clustered TDMS-CNN - clip 1-NN MB, E and F, both ds (rounded down)")
for ds, tag in DS.items():
    for m, mt in [("TDMS-CNN: drop D - F", "Cnn"), ("TDMS 1-NN MB: drop D - F", "Mb")]:
        r = one_(bxa, dataset=ds, comparison=m)
        N(f"drop{tag}F{mt}ArtCi", ci(r.ci_lo, r.ci_hi), S_BXA, f"{ds} {m}: 95% interval, artist-clustered, rounded outward")
    r = one_(bxa, dataset=ds, comparison="drop D - F: TDMS-CNN - TDMS 1-NN MB")
    assert not excl(r)
    N(f"dropDiff{tag}", fmt(r.estimate), S_BXA, f"{ds} (D - F drop of TDMS-CNN) minus (D - F drop of TDMS 1-NN MB)")
    N(f"dropDiff{tag}Ci", ci(r.ci_lo, r.ci_hi), S_BXA, f"{ds} same: 95% interval, artist-clustered (includes zero), rounded outward")
N("nHmdArtGroups", ifmt(one_(bxa, dataset="hmd", comparison="TDMS-CNN: drop D - F").n_units), S_BXA, "hmd artists resampled")
# whole CMD recordings: TDMS-CNN clip vote minus whole-recording TDMS 1-NN MB, per protocol (seed mean)
brl_all = csv(BT, "recording_level.csv")
for p in PR:
    r = one_(brl_all, dataset="cmd", protocol=p, comparison="TDMS-CNN, clip majority vote - TDMS 1-NN whole recording, MB")
    assert excl(r)
    N(f"recCmd{p}VoteMb", fmt(r.estimate), rel(P(BT, "recording_level.csv")), f"cmd {p} TDMS-CNN vote - whole-recording TDMS MB (seed mean)")
    N(f"recCmd{p}VoteMbCi", ci(r.ci_lo, r.ci_hi), rel(P(BT, "recording_level.csv")), f"cmd {p} same: 95% interval, rounded outward")
# clip-level majority-class rate (classes are balanced by recording, not by clip)
for ds, tag in DS.items():
    cf = csv("clip-leakage-compmusic", f"clip_folds_{ds}.csv")
    assert len(cf) == int(tp[ds]["n_clips"])
    N(f"majClip{tag}", fmt(100 * cf.groupby("raga_id").size().max() / len(cf)), rel(P("clip-leakage-compmusic", f"clip_folds_{ds}.csv")),
      "largest rāga's share of all clips (%), i.e. accuracy of always predicting the most frequent rāga")
# recording-averaged clip accuracy of the TDMS-CNN, protocol D
bem = csv(BT, "extra_metrics.csv")
for ds, tag in DS.items():
    r = one_(bem, dataset=ds, protocol="D", comparison="TDMS-CNN: recording-averaged clip accuracy")
    N(f"rAvg{tag}D", fmt(r.estimate), rel(P(BT, "extra_metrics.csv")), f"{ds} D TDMS-CNN recording-averaged clip accuracy (seed mean)")
# ablations: (f) excludes zero on both; (a) on HMD: seed mean excludes zero, no single seed does
for ds in DS:
    assert excl(bab[(bab.dataset == ds) & bab.comparison.str.startswith("(f) ")].iloc[0])
bap = csv(BT, "ablations_per_seed.csv")
assert not bap[(bap.dataset == "hmd") & bap.comparison.str.startswith("(a) ")].apply(excl, axis=1).any()
# flattened head vs (c) coordinates + average pooling: parameter difference
_ri = ri[ri.model == "cnn"]
_pd = {ds: int(_ri[(_ri.dataset == ds) & (_ri.variant == "full")].n_params.iloc[0]) - int(_ri[(_ri.dataset == ds) & (_ri.variant == "gap")].n_params.iloc[0]) for ds in DS}
assert _pd["hmd"] == _pd["cmd"]
N("nParHeadDiff", ifmt(_pd["hmd"]), rel(P("tdms-cnn-robustness", "run_info.csv")), "full n_params - gap n_params (same for HMD and CMD)")
# tonic error of 30 cents (shift +-3 bins): loss of the TDMS-CNN and TDMS 1-NN MB, both datasets
x = sh[sh["shift"].astype(str).isin(["3", "-3"]) & sh.method.isin(["TDMS-CNN", "TDMS 1-NN MB"])]
N("shThirtyMin", fmt(-x.clip_acc_minus_s0.max(), how="down"), S_SH, "smallest loss at shift +-3 bins (30 cents), TDMS-CNN and TDMS MB, both ds (rounded down)")
N("shSmallCents", ifmt(3 * 10), "derived: shift of 3 bins x 10 cents per bin (check2_shift_curves.csv, shift +-3)", "cents")
N("shThirtyMax", fmt(-x.clip_acc_minus_s0.min(), how="up"), S_SH, "largest loss at shift +-3 bins, same (rounded up)")
# seed s.d. of the TDMS-CNN clip accuracy as printed in Table 2 (nearest rounding, same as the table)
_sdc = sd[sd.method == "TDMS-CNN"].clip_acc_sd
N("cnnSdMin", fmt(_sdc.min()), S_SD, "smallest clip_acc_sd, TDMS-CNN, all ds/protocols (as printed in the table)")
N("cnnSdMax", fmt(_sdc.max()), S_SD, "largest clip_acc_sd, TDMS-CNN, all ds/protocols (as printed in the table)")
# full model, seed 42, protocol D: the reference for ablation (e)
for ds, tag in DS.items():
    r = ab[(ab.dataset == ds) & (ab.variant == "nosqrt")].iloc[0]
    assert str(r.seeds) == "42"
    N(f"ab{tag}FullSeedA", fmt(r.full_acc_mean_same_seeds), S_AB, f"{ds} nosqrt row full_acc_mean_same_seeds (seed 42 full model)")
    # claim: the plain CNN (d) falls below TDMS k-NN (MB)
    assert ab[(ab.dataset == ds) & (ab.variant == "plain")].acc_mean.iloc[0] < bv[(bv.dataset == ds) & (bv.protocol == "D")].clip_acc.iloc[0]
# whole CMD recordings against the thesis value (Peri 2020, 90.3): margins over D, E, F
_pm = [float(rc[(rc.dataset == "cmd") & (rc.protocol == p) & (rc.method == "TDMS-CNN, clip majority vote")].accuracy_mean.iloc[0]) - float(dict((l[0], l[1]) for l in LEDGER)["litPeriCmd"]) for p in PR]
N("periMarginMin", fmt(min(_pm)), f"{S_RC}; litPeriCmd", "min over D, E, F of TDMS-CNN vote accuracy (CMD) minus litPeriCmd")
N("periMarginMax", fmt(max(_pm)), f"{S_RC}; litPeriCmd", "max of the same")
# HMD shared compositions: seen minus identified unseen (unidentified recordings left out), TDMS-CNN clip, primary definition
x = asu[(asu.dataset == "hmd") & (asu.definition == "mb_title_strict") & (asu.comparison == "identified_unseen") & (asu.metric == "TDMS-CNN clip (seed mean)")]
assert len(x) == 3
N("compHmdIdMin", fmt(x.diff_seen_minus_unseen.min()), S_ASU, "hmd TDMS-CNN clip: seen minus identified unseen, min over D, E, F")
N("compHmdIdMax", fmt(x.diff_seen_minus_unseen.max()), S_ASU, "hmd same, max")
# Chordia & Rae 2007, Table 2 (SVM, 60 s segments): both features, unseen performances
N("litChordiaUnseenBoth", "73.7", "Chordia & Rae 2007, ISMIR, Table 2 (SVM, 60 s segments, PCD + PCDD, unseen)", "reported by the authors")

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
             "Clip-level differences are judged only by recording-clustered bootstrap intervals (experiments/tdms-cnn-bootstrap/results/); "
             "exact McNemar p-values are used only where one item is one recording or one song.\n\n"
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
