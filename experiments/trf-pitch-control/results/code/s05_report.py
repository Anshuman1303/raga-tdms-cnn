"""Step 5: write results/RESULTS.md. Every number is read from a file in results/ (this run) or, where
labelled 'Majumder S4', from reference_results/majumder/summary.csv. Notes come from results/notes.md,
whose numbers are also inserted from files (placeholders {name} filled below)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from common import AUDIO_SRC, CFG, MAJ_SUMMARY, RES

R = lambda f: pd.read_csv(os.path.join(RES, f))  # noqa: E731
summ = R("summary.csv")
summ["fold"] = summ.fold.astype(str)
mj = pd.read_csv(MAJ_SUMMARY, dtype={"fold": str})
mj4 = mj[mj.protocol == "S4"]
params = json.load(open(os.path.join(RES, "params.json")))
env = dict(l.split(": ", 1) for l in open(os.path.join(RES, "environment.txt")).read().split("\n# pip")[0].splitlines()
           if ": " in l)
cc = R("clip_check.csv").iloc[0]


def pct(x):
    return "–" if pd.isna(x) else f"{100 * x:.1f}"


def msd(m, s):
    return f"{100 * m:.1f} ± {100 * s:.1f}"


def get(p, fold, task, v, col):
    r = summ[(summ.protocol == p) & (summ.fold == fold) & (summ.task == task) & (summ.variant == v)]
    assert len(r) == 1, (p, fold, task, v)
    return r.iloc[0][col]


def s_msd(task, v, col):
    return msd(get("S", "mean", task, v, col), get("S", "sd", task, v, col))


def mj_msd(model, col):
    x = mj4[mj4.model == model][col].astype(float)
    assert len(x) == 5
    return msd(x.mean(), x.std(ddof=1))


def pval(p):
    return f"{p:.3g}"


out = []
w = out.append

# ---------------------------------------------------------------- 1. Setup
w("# RESULTS: TDMS pitch-based control on the TRF clips of the Majumder S4 re-evaluation\n")
w("All numbers below are read from files in `results/` by `code/s05_report.py`, except values labelled "
  "**Majumder S4**, which are copied from `reference_results/majumder/summary.csv`. Accuracies in %.\n")
w("## 1. Setup\n")
w(f"- Audio: `{AUDIO_SRC}` "
  f"the 305 songs sampled by the Majumder run (`song_list.csv`).")
w(f"- Songs: {cc.n_songs}; clips: {cc.n_clips} (expected {cc.n_clips_expected}); all clips 30,000 ms: "
  f"{'yes' if cc.all_clips_30000_ms else 'NO'}; songs whose full-clip count differs from `song_list.csv` "
  f"`n_clips`: {cc.n_songs_fullclip_count_differs_from_song_list}. Clips cut as in the Majumder `s02_images.py` "
  f"(ffmpeg `-c:a pcm_s16le`, pydub slicing, short clips discarded); clip identity (`song_id`, `clip_id`).")
w(f"- SHA-256 check: {cc.n_sha256_match}/{cc.n_songs} source files match `song_list.csv`.")
w(f"- Essentia {env['essentia']} (pip wheel, WSL2). Full-song WAV loaded with `MonoLoader(sampleRate=44100)` "
  f"(source WAV sample rates: {cc.wav_sample_rates} Hz; songs resampled: {cc.n_songs_resampled_to_44100}); "
  f"`EqualLoudness` → `PredominantPitchMelodia(frameSize={CFG['frame_size']}, hopSize={CFG['hop_size']})`, other "
  f"parameters default; `TonicIndianArtMusic` defaults on the full song (one tonic per song). Pitch cut per clip: "
  f"frames {params['frames_per_clip']} per clip, [c·30, (c+1)·30) s.")
w(f"- TDMS: `reference_code/tdms/tdms_common.py` unchanged; τ = {params['delay_tap_s']} s = "
  f"{', '.join(map(str, params['tau_frames_values']))} frames (hop {params['hop_s']:.6f} s), α = "
  f"{params['compression_alpha']}, σ = {params['gaussian_sigma_bins']} bins, {params['resolution_cents']}-cent "
  f"octave-folded bins (surface {', '.join(params['surface_shapes'])}), frames < {params['min_pitch_hz']} Hz dropped, "
  f"L1 normalisation; distances MKL (`kld_symm`) and MB (`bhattacharya`). 1-NN.")
w(f"- Reference code (SHA-256 in `environment.txt`): `tdms_common.py` "
  f"{env['reference_code/tdms/tdms_common.py'][:12]}… (port of sankalpg/Library_PythonNew commit 076b521); "
  f"`s02_images.py` {env['reference_code/majumder/s02_images.py'][:12]}…; `splits.py` "
  f"{env['reference_code/majumder/splits.py'][:12]}….")
w(f"- Seeds: {params['seed']} (`np.random.default_rng`, only used to break exact 1-NN distance ties, as in the "
  f"reference `03_evaluate.py`). Nothing is trained or tuned. Versions: Python {env['python']}, numpy "
  f"{env['numpy']}, scipy {env['scipy']}, scikit-learn {env['scikit-learn']}; {env['ffmpeg']}.\n")

# ---------------------------------------------------------------- 2. Sanity
dist = R("sanity_distribution.csv").set_index("quantity")
flag = R("sanity_flagged_songs.csv")
bad = R("no_tdms_clips.csv")
w("## 2. Sanity statistics\n")
w("| Per song (n = 305) | mean | sd | min | 5% | 25% | median | 75% | 95% | max |")
w("|---|---|---|---|---|---|---|---|---|---|")
for qn, lab, f in (("tonic_hz", "Tonic (Hz)", lambda x: f"{x:.1f}"),
                   ("voiced_fraction", "Voiced fraction (%, pitch ≥ 60 Hz)", lambda x: f"{100 * x:.1f}")):
    d = dist.loc[qn]
    w(f"| {lab} | " + " | ".join(f(d[c]) for c in ("mean", "sd", "q00", "q05", "q25", "q50", "q75", "q95", "q100"))
      + " |")
w("")
w(f"Flagged songs (voiced fraction < {100 * CFG['voiced_flag_below']:.0f}% or tonic outside "
  f"{CFG['tonic_range_hz'][0]}–{CFG['tonic_range_hz'][1]} Hz; **not excluded**): {len(flag)}"
  f" (`sanity_flagged_songs.csv`).\n")
if len(flag):
    w("| song_id | thaat | raga | file | tonic (Hz) | voiced (%) | reason |")
    w("|---|---|---|---|---|---|---|")
    for _, r in flag.iterrows():
        w(f"| {r.song_id} | {r.thaat} | {r.raga} | {r.song_file} | {r.tonic_hz:.1f} | {100 * r.voiced_fraction:.1f} "
          f"| {r.reason} |")
    w("")
w(f"Clips without a TDMS (no voiced pair after the 60 Hz cut): {len(bad)}"
  + ("" if len(bad) == 0 else ": " + ", ".join(f"{r.song_id} clip {r.clip_id}" for _, r in bad.iterrows()))
  + ". They are counted as incorrect in all accuracies; accuracies without them are in `accuracy_excl_no_tdms.csv`.\n")

# ---------------------------------------------------------------- 3. Table 1
w("## 3. Table 1: Thaat accuracy (%)\n")
w("| Row | Clip accuracy (MKL) | Clip accuracy (MB) | Macro-F1 (MKL) | Balanced accuracy (MKL) | Song accuracy (MKL) |")
w("|---|---|---|---|---|---|")
w(f"| L (leave-one-clip-out) | {pct(get('L', 'x', 'thaat', 'MKL', 'clip_acc'))} | {pct(get('L', 'x', 'thaat', 'MB', 'clip_acc'))} "
  f"| {pct(get('L', 'x', 'thaat', 'MKL', 'macro_f1'))} | {pct(get('L', 'x', 'thaat', 'MKL', 'bal_acc'))} "
  f"| {pct(get('L', 'x', 'thaat', 'MKL', 'song_acc'))} |")
w(f"| S (mean ± sd, 5 folds) | {s_msd('thaat', 'MKL', 'clip_acc')} | {s_msd('thaat', 'MB', 'clip_acc')} "
  f"| {s_msd('thaat', 'MKL', 'macro_f1')} | {s_msd('thaat', 'MKL', 'bal_acc')} | {s_msd('thaat', 'MKL', 'song_acc')} |")
ch = pct(get("S", "pooled", "thaat", "MKL", "chance"))
w(f"| Uniform chance | {ch} | {ch} | – | {ch} | {ch} |")
mb = s_msd("thaat", "MKL", "majority_baseline")
w(f"| Majority-class baseline (S, mean ± sd) | {mb} | {mb} | – | – | – |")
mjc = mj_msd("thaat", "test_clip_acc")
w(f"| **Majumder S4** (copied; one CNN, no MKL/MB variant) | {mjc} | {mjc} | {mj_msd('thaat', 'test_macro_f1')} "
  f"| {mj_msd('thaat', 'test_bal_acc')} | {mj_msd('thaat', 'test_song_acc')} |")
w("")
bt = R("binomial_test.csv").set_index("variant")
w(f"S pooled over folds (all {int(bt.loc['MKL', 'n_test'])} clips): MKL {pct(bt.loc['MKL', 'clip_acc'])} "
  f"({int(bt.loc['MKL', 'n_correct'])} correct), MB {pct(bt.loc['MB', 'clip_acc'])} ({int(bt.loc['MB', 'n_correct'])} correct). "
  f"Exact binomial test against 10% (one-sided, greater): MKL p = {pval(bt.loc['MKL', 'p_value'])}, "
  f"MB p = {pval(bt.loc['MB', 'p_value'])} (`binomial_test.csv`). Per-fold values: `summary.csv`. "
  f"Pooled confusion matrices (MKL): `confusion_thaat_L.csv`, `confusion_thaat_S.csv` (MB: `*_MB.csv`).\n")

# ---------------------------------------------------------------- 4. Table 2
w("## 4. Table 2: Rāga-within-thaat accuracy (%) under S, per thaat\n")
w("Test clips are compared only with reference clips of their true thaat. TDMS and majority baseline: "
  "mean ± sd over the 5 folds. Mean row: mean over the 10 thaats per fold, then mean ± sd over folds "
  "(as in the Majumder Table 2); chance in the mean row is the plain mean.\n")
w("| Thaat | Rāgas | TDMS (MKL) | TDMS (MB) | **Majumder S4** test (copied) | Chance | Majority baseline |")
w("|---|---|---|---|---|---|---|")
thaats = sorted(t[5:] for t in summ.task.unique() if t.startswith("raga:") and t != "raga:mean_over_thaats")
for th in thaats:
    t = f"raga:{th}"
    c = get("S", "pooled", t, "MKL", "chance")
    w(f"| {th} | {round(1 / c)} | {s_msd(t, 'MKL', 'clip_acc')} | {s_msd(t, 'MB', 'clip_acc')} "
      f"| {mj_msd(t, 'test_clip_acc')} | {pct(c)} | {s_msd(t, 'MKL', 'majority_baseline')} |")
t = "raga:mean_over_thaats"
mjm = mj4[mj4.model.str.startswith("raga:")].groupby("fold").test_clip_acc.mean()
w(f"| **Mean** | | {s_msd(t, 'MKL', 'clip_acc')} | {s_msd(t, 'MB', 'clip_acc')} | {msd(mjm.mean(), mjm.std(ddof=1))} "
  f"| {pct(get('S', 'mean', t, 'MKL', 'chance'))} | {s_msd(t, 'MKL', 'majority_baseline')} |")
w("")

# ---------------------------------------------------------------- 5. Table 3
pr = R("paired_vs_majumder.csv")
w("## 5. Table 3: Paired comparison with Majumder S4 on common clips\n")
w("Join on (`song_id`, `clip_id`, fold) and model (thaat, or the rāga model of the clip's thaat). "
  "b = TDMS correct and Majumder wrong; c = TDMS wrong and Majumder correct; exact McNemar test (two-sided).\n")
w("| Task | Variant | Common clips | Unmatched (TDMS / Majumder) | TDMS acc. | **Majumder S4** acc. | b | c | p |")
w("|---|---|---|---|---|---|---|---|---|")
for v in ("MKL", "MB"):
    for task in ("thaat", "raga (pooled over thaats)"):
        r = pr[(pr.variant == v) & (pr.task == task)].iloc[0]
        w(f"| {task} | {v} | {r.n_common} | {r.n_unmatched_tdms} / {r.n_unmatched_majumder} | {pct(r.tdms_acc)} "
          f"| {pct(r.majumder_acc)} | {r.b_tdms_correct_majumder_wrong} | {r.c_tdms_wrong_majumder_correct} "
          f"| {pval(r.p_value)} |")
w("\nPer-thaat rāga rows: `paired_vs_majumder.csv`.\n")

# ---------------------------------------------------------------- 6. Leakage
lk = R("leakage_L.csv")
w("## 6. Leakage within L\n")
w("| Task | Variant | Test clips | NN from the same song | % | Clip acc. when NN same song | when NN other song |")
w("|---|---|---|---|---|---|---|")
for _, r in lk.iterrows():
    w(f"| {r.task} | {r.variant} | {r.n_test_with_tdms} | {r.n_nn_same_song} | {r.pct_nn_same_song:.1f} "
      f"| {pct(r.clip_acc_when_nn_same_song)} | {pct(r.clip_acc_when_nn_other_song)} |")
w("")

# ---------------------------------------------------------------- 7. Label inventory
inv = R("label_inventory.csv")
ov = R("label_name_overlaps.csv")
dup = R("duplicates.csv")
per = inv.n_songs
w("## 7. Label inventory\n")
w(f"Full TRF listing (Kaggle file list saved by the Majumder run): {inv.thaat.nunique()} thaats, {len(inv)} rāga "
  f"folders, {int(per.sum())} files; files per rāga folder: min {int(per.min())}, median {per.median():g}, "
  f"max {int(per.max())}. Rāga folders per thaat: "
  + ", ".join(f"{th} {n}" for th, n in inv.groupby("thaat").size().items()) + ". Full table: `label_inventory.csv`.\n")
w(f"Rāga folder names within the same thaat that share a word (lower-cased, punctuation removed): {len(ov)} pairs "
  f"(`label_name_overlaps.csv`).\n")
if len(ov):
    w("| Thaat | Rāga A | Rāga B | Shared word(s) |")
    w("|---|---|---|---|")
    for _, r in ov.iterrows():
        w(f"| {r.thaat} | {r.raga_a} | {r.raga_b} | {r.shared_words} |")
    w("")
w(f"Exact-duplicate audio among the sampled files (SHA-256, as found by the Majumder run; `duplicates.csv`): "
  + "; ".join(" = ".join(f"`{p}` ({s}, song_index {k})" for p, s, k in zip(g.path, g.song_id, g.song_index))
              for _, g in dup.groupby("group")) + ".\n")

# ---------------------------------------------------------------- 8. Notes
w("## 8. Notes\n")
lkm = lk[(lk.variant == "MKL") & (lk.task == "thaat")].iloc[0]
sl = pd.read_csv(os.path.join(os.path.dirname(MAJ_SUMMARY), "song_list.csv"))
ds = R("distance_stats.csv").set_index("variant")
ptm = pr[(pr.variant == "MKL") & (pr.task == "thaat")].iloc[0]
w(f"- Within L (thaat, MKL), test clips whose nearest neighbour is another clip of the same song were "
  f"{pct(lkm.clip_acc_when_nn_same_song)}% correct; the others were {pct(lkm.clip_acc_when_nn_other_song)}% correct "
  f"(S, MKL, pooled: {pct(get('S', 'pooled', 'thaat', 'MKL', 'clip_acc'))}%).")
w(f"- On the {ptm.n_common} common thaat clips (MKL), both methods were correct on {ptm.n_both_correct} and both wrong "
  f"on {ptm.n_both_wrong}.")
w(f"- {len(bad)} clips have no voiced pitch frame (≥ 60 Hz) and so no TDMS. {int(ds.loc['MB', 'n_pairs_inf'])} of "
  f"{int(ds.loc['MB', 'n_pairs'])} MB distances are +∞ (the ported `bhattacharya` has no ε; the two surfaces share no "
  f"non-zero cell), involving {int(ds.loc['MB', 'n_clips_with_any_inf'])} clips; no nearest neighbour is at an "
  f"infinite distance. MKL distances are all finite.")
w(f"- Tonics are single Essentia `TonicIndianArtMusic` estimates per song, without the per-artist majority vote "
  f"or manual correction used for the CompMusic tonics; "
  f"{int(flag.reason.astype(str).str.contains('tonic').sum()) if len(flag) else 0} songs fall outside "
  f"{CFG['tonic_range_hz'][0]}–{CFG['tonic_range_hz'][1]} Hz. Songs with no full "
  f"30 s clip: {int((sl.n_clips == 0).sum())} (they have no test clips; {cc.n_songs - int((sl.n_clips == 0).sum())} "
  f"songs have at least one clip).")
w(f"- The duplicate pair above has the same song_index, so under S neither is ever in the other's reference set; "
  f"under L their clips are in each other's reference set (both are labelled Kafi (thaat)).")

open(os.path.join(RES, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
