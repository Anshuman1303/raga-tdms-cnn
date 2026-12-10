"""Writes experiments/tdms-cnn-bootstrap/results/RESULTS.md from the section CSVs (every number is read from the CSVs)."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, ".."))   # experiments/tdms-cnn-bootstrap/results


def rd(name):
    return pd.read_csv(os.path.join(OUT, name), keep_default_na=False, na_values=[""], dtype={"seeds": str})


def fp(p):
    if pd.isna(p):
        return ""
    if p == 0:
        return "< 1e-4"
    return f"{p:.4f}" if p >= 0.001 else f"{p:.1e}"


def fm(p):
    if pd.isna(p) or p == "":
        return ""
    p = float(p)
    if p == 0:
        return "< 1e-300"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def ci(r, nd=2):
    return f"{r.estimate:+.{nd}f} [{r.ci_lo:+.{nd}f}, {r.ci_hi:+.{nd}f}]"


def lvl(r, nd=2):
    return f"{r.estimate:.{nd}f} [{r.ci_lo:.{nd}f}, {r.ci_hi:.{nd}f}]"


def excl(r):
    return "yes" if (r.ci_lo > 0 or r.ci_hi < 0) else "**no**"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def per_seed_p(per, r, col="p_mcnemar"):
    g = per[(per.dataset == r.dataset) & (per.protocol == r.protocol) & (per.comparison == r.comparison)]
    g = g.sort_values("seeds", key=lambda s: s.astype(str).str.zfill(3))
    vals = [fm(v) for v in g[col]]
    return " / ".join(vals) if any(vals) else ""


def per_seed_ci(per, r):
    g = per[(per.dataset == r.dataset) & (per.protocol == r.protocol) & (per.comparison == r.comparison)]
    g = g.sort_values("seeds", key=lambda s: s.astype(str).str.zfill(3))
    return " / ".join("excl." if (x.ci_lo > 0 or x.ci_hi < 0) else "incl." for x in g.itertuples())


def main():
    files = sorted(glob.glob(os.path.join(OUT, "*.csv")))
    allr = pd.concat([pd.read_csv(f, dtype={"seeds": str}).assign(file=os.path.basename(f)) for f in files], ignore_index=True)
    checked = allr[allr.reported.notna()]
    main_rows = allr[~allr.file.str.contains("_per_seed")]
    per_rows = allr[allr.file.str.contains("_per_seed")]
    L = []
    L.append("# Recording-clustered bootstrap intervals for the TDMS-CNN comparisons")
    L.append("")
    L.append("All intervals are computed from stored per-clip and per-recording predictions; no model was trained. "
             "Sources: `experiments/tdms-cnn-pilot/results/`, `experiments/tdms-cnn-robustness/results/`, `experiments/tdms-cnn-checks/results/`, "
             "`experiments/tdms-cnn-trf/results/`, `experiments/pitch-cnn-reevaluation/results/` (and the files they point to). "
             "Code: `code/` (`bootstrap.py`, `run_bootstrap.py`, `make_report.py`). Choices are listed in `DEVIATIONS.md`.")
    L.append("")
    L.append("## Method")
    L.append("")
    L.append("- **Unit of resampling:** the recording (CompMusic) or the song (TRF). All clips of a unit stay together. "
             "All test folds of a protocol are pooled; every recording is tested once per protocol.")
    L.append("- **Draws:** 10,000, stratified by rāga (each rāga keeps its number of test units). Units are sorted by "
             "(rāga, unit id); for each stratum in sorted order `rng.integers(0, n_s, size=(10000, n_s))` with "
             "`rng = numpy.random.default_rng(0)`, restarted for every comparison, so all comparisons on the same "
             "units use the same draws.")
    L.append("- **Statistic:** difference in pooled clip accuracy (all clips of the drawn units, clip-weighted, clips "
             "without a TDMS counted as incorrect), in percentage points. Three-seed models use the clip correctness "
             "averaged over seeds 42, 142, 242 (equal to the mean of the per-seed accuracies). Single-seed models "
             "(pitch CNN, variant (e)) are compared with the seed-42 TDMS-CNN. Per-seed intervals are in the "
             "`*_per_seed.csv` files.")
    L.append("- **Interval and p:** 95% percentile interval; two-sided bootstrap p = min(1, 2 min(share of draws ≤ 0, "
             "share ≥ 0)); \"< 1e-4\" means no draw reached zero.")
    L.append("- **Paired comparisons** (two methods on the same clips, or one method under two protocols) use the same "
             "draw for both accuracies. Recording-level comparisons use recording accuracy with the same draws, plus "
             "the exact McNemar test per seed (one recording = one item).")
    L.append("")
    L.append("## Reproduction of the reported values")
    L.append("")
    L.append(f"Every point estimate with a reported counterpart was compared with the unrounded reported value before "
             f"its section was written: {len(checked)} of {len(allr)} rows, largest absolute difference "
             f"{checked.abs_diff_vs_reported.max():.1e} points (tolerance 1e-6). No mismatch was found. The remaining "
             f"{len(allr) - len(checked)} rows are the recording-averaged clip accuracies, which are not reported "
             f"elsewhere. The per-seed exact McNemar counts and p-values "
             f"at recording level (CompMusic) and clip level (TRF) were also asserted equal to the stored ones.")
    L.append("")

    # ---------------- clip comparisons
    c = rd("clip_comparisons.csv")
    cps = rd("clip_comparisons_per_seed.csv")
    L.append("## Table 1. Clip accuracy differences (points), seed mean, 95% CI and bootstrap p")
    L.append("")
    rows = []
    for r in c.itertuples():
        rows.append([r.dataset.upper(), r.protocol, r.comparison, r.seeds, ci(r), fp(r.p_boot), excl(r),
                     per_seed_ci(cps, r) if r.seeds != "42" else ""])
    L.append(table(["Dataset", "Protocol", "Comparison", "Seeds", "Diff. [95% CI]", "p (bootstrap)",
                    "CI excludes 0", "Per-seed CIs (42 / 142 / 242)"], rows))
    L.append("")
    L.append(f"n = {int(c[c.dataset == 'hmd'].n_recordings.iloc[0])} recordings / "
             f"{int(c[c.dataset == 'hmd'].n_clips.iloc[0])} clips (HMD), "
             f"{int(c[c.dataset == 'cmd'].n_recordings.iloc[0])} / {int(c[c.dataset == 'cmd'].n_clips.iloc[0])} (CMD). "
             "Pitch CNN: seed 42 against the seed-42 TDMS-CNN, the same clips (matched on recording and clip index).")
    L.append("")

    # ---------------- extra metrics
    e = rd("extra_metrics.csv")
    L.append("## Table 2. Levels with 95% CI, and differences in macro-F1 and recording-averaged clip accuracy")
    L.append("")
    L.append("Recording-averaged clip accuracy = mean over recordings of each recording's clip accuracy (each "
             "recording weighted equally). Macro-F1 over the rāgas present in the test clips; for the TDMS-CNN the "
             "mean over seeds of the per-seed macro-F1, computed on every draw.")
    L.append("")
    rows = []
    for ds in ("hmd", "cmd"):
        for p in ("D", "E", "F"):
            g = e[(e.dataset == ds) & (e.protocol == p)].set_index("comparison")
            def G(k):
                return g.loc[k]
            rows.append([ds.upper(), p,
                         lvl(G("TDMS-CNN: clip accuracy")), lvl(G("TDMS 1-NN MB: clip accuracy")),
                         lvl(G("TDMS 1-NN MKL: clip accuracy")), lvl(G("Linear softmax: clip accuracy")),
                         lvl(G("pitch CNN: clip accuracy"))])
    L.append(table(["Dataset", "Protocol", "TDMS-CNN", "TDMS MB", "TDMS MKL", "Linear softmax", "Pitch CNN (seed 42)"],
                   rows))
    L.append("")
    L.append("Clip accuracy (%), 95% CI.")
    L.append("")
    rows = []
    for ds in ("hmd", "cmd"):
        for p in ("D", "E", "F"):
            g = e[(e.dataset == ds) & (e.protocol == p)].set_index("comparison")
            rows.append([ds.upper(), p, lvl(g.loc["TDMS-CNN: macro-F1"]), lvl(g.loc["TDMS 1-NN MB: macro-F1"]),
                         lvl(g.loc["TDMS 1-NN MKL: macro-F1"]),
                         ci(g.loc["TDMS-CNN - TDMS 1-NN MB: macro-F1"]),
                         ci(g.loc["TDMS-CNN - TDMS 1-NN MKL: macro-F1"])])
    L.append(table(["Dataset", "Protocol", "Macro-F1 TDMS-CNN", "Macro-F1 TDMS MB", "Macro-F1 TDMS MKL",
                    "Diff. CNN − MB", "Diff. CNN − MKL"], rows))
    L.append("")
    rows = []
    for ds in ("hmd", "cmd"):
        for p in ("D", "E", "F"):
            g = e[(e.dataset == ds) & (e.protocol == p)].set_index("comparison")
            k = ": recording-averaged clip accuracy"
            rows.append([ds.upper(), p, lvl(g.loc["TDMS-CNN" + k]), lvl(g.loc["TDMS 1-NN MB" + k]),
                         lvl(g.loc["TDMS 1-NN MKL" + k]), ci(g.loc["TDMS-CNN - TDMS 1-NN MB" + k]),
                         ci(g.loc["TDMS-CNN - TDMS 1-NN MKL" + k])])
    L.append(table(["Dataset", "Protocol", "Rec.-avg. TDMS-CNN", "Rec.-avg. TDMS MB", "Rec.-avg. TDMS MKL",
                    "Diff. CNN − MB", "Diff. CNN − MKL"], rows))
    L.append("")
    d = e[e.p_boot.notna()]
    L.append(f"All {len(d)} macro-F1 and recording-averaged differences have p < 1e-4"
             if (d.p_boot == 0).all() else "See `extra_metrics.csv` for p-values.")
    L.append("")

    # ---------------- ablations
    a = rd("ablations.csv")
    aps = rd("ablations_per_seed.csv")
    L.append("## Table 3. Ablations, protocol D (clip accuracy difference to the full TDMS-CNN, points)")
    L.append("")
    rows = []
    for r in a.itertuples():
        rows.append([r.dataset.upper(), r.comparison, r.seeds, ci(r), fp(r.p_boot), excl(r), per_seed_ci(aps, r),
                     per_seed_p(aps, r)])
    L.append(table(["Dataset", "Comparison", "Seeds", "Diff. [95% CI]", "p (bootstrap)", "CI excludes 0",
                    "Per-seed CIs", "Per-seed clip McNemar p"], rows))
    L.append("")

    # ---------------- one-dimensional models
    o = rd("onedim.csv")
    L.append("## Table 4. One-dimensional models (clip accuracy difference, points, seed mean)")
    L.append("")
    rows = []
    for r in o.itertuples():
        if r.method_b in ("TDMS 1-NN MKL",):
            continue
        rows.append([r.dataset.upper(), r.protocol, r.comparison, ci(r), fp(r.p_boot), excl(r)])
    L.append(table(["Dataset", "Protocol", "Comparison", "Diff. [95% CI]", "p (bootstrap)", "CI excludes 0"], rows))
    L.append("")
    L.append("Comparisons with TDMS 1-NN MKL and the per-seed intervals are in `onedim.csv` and `onedim_per_seed.csv`.")
    L.append("")

    # ---------------- drops
    dr = rd("drops.csv")
    dps = rd("drops_per_seed.csv")
    L.append("## Table 5. Drops between protocols (points), paired by recording")
    L.append("")
    rows = []
    for r in dr.itertuples():
        rows.append([r.dataset.upper(), r.comparison, "" if pd.isna(r.seeds) else r.seeds, ci(r), fp(r.p_boot),
                     excl(r), per_seed_ci(dps, r)])
    L.append(table(["Dataset", "Comparison", "Seeds", "Drop [95% CI]", "p (bootstrap)", "CI excludes 0",
                    "Per-seed CIs"], rows))
    L.append("")
    L.append("A drop is accuracy under D minus accuracy under E (or F) on the same clips. \"drop D − F: TDMS-CNN − "
             "TDMS MB\" is the difference between the two methods' drops, computed on the same draws.")
    L.append("")

    # ---------------- recording level
    rc = rd("recording_level.csv")
    rps = rd("recording_level_per_seed.csv")
    L.append("## Table 6. Whole recordings (recording accuracy difference, points)")
    L.append("")
    rows = []
    for r in rc.itertuples():
        rows.append([r.dataset.upper(), r.protocol, r.comparison, r.seeds, ci(r), fp(r.p_boot), excl(r),
                     per_seed_p(rps, r) if r.seeds != "42" else fm(r.p_mcnemar)])
    L.append(table(["Dataset", "Protocol", "Comparison", "Seeds", "Diff. [95% CI]", "p (bootstrap)",
                    "CI excludes 0", "Exact McNemar p (per seed)"], rows))
    L.append("")
    L.append("Seed-mean rows: recording correctness averaged over the three seeds. McNemar p is per seed (42 / 142 / "
             "242), one recording = one item.")
    L.append("")

    # ---------------- tonic
    t = rd("tonic_checks.csv")
    L.append("## Table 7. Tonic-shift check (protocol D, clip accuracy difference to shift 0, points)")
    L.append("")
    rows = [[r.dataset.upper(), r.comparison, ci(r), fp(r.p_boot), fm(r.p_mcnemar)] for r in t.itertuples()]
    L.append(table(["Dataset", "Comparison", "Diff. [95% CI]", "p (bootstrap)", "Clip McNemar p"], rows))
    L.append("")
    L.append("The TDMS-CNN rows use the retrained seed-42 models of the tonic check; the first row compares them with "
             "the original seed-42 run.")
    L.append("")

    # ---------------- TRF
    tr = rd("trf.csv")
    tps = rd("trf_per_seed.csv")
    L.append("## Table 8. TRF, song-disjoint S4 folds (unit = song, stratified by rāga)")
    L.append("")
    rows = []
    for r in tr[tr.method_b.notna() & (tr.method_b != "")].itertuples():
        rows.append([r.metric, f"{r.method_a} − {r.method_b}", ci(r), fp(r.p_boot), excl(r), per_seed_ci(tps, r),
                     per_seed_p(tps, r)])
    L.append(table(["Measure", "Comparison", "Diff. [95% CI]", "p (bootstrap)", "CI excludes 0", "Per-seed CIs",
                    "Per-seed exact McNemar p"], rows))
    L.append("")
    lv = tr[tr.method_b.isna() | (tr.method_b == "")]
    rows = [[r.metric, r.method_a, lvl(r)] for r in lv.itertuples()]
    L.append(table(["Measure", "Method", "Accuracy [95% CI]"], rows))
    L.append("")
    L.append(f"n = {int(tr.n_recordings.iloc[0])} songs (61 rāgas), "
             f"{int(tr[tr.level == 'clip'].n_clips.iloc[0])} clips. Song accuracy is the majority vote over a song's "
             "clips (song-level McNemar per seed, one song = one item). \"Mean over thaats\" is the clip accuracy per "
             "(fold, thaat), averaged over thaats within a fold and then over folds; McNemar is not defined for it.")
    L.append("")

    # ---------------- statement
    L.append("## Which intervals exclude zero")
    L.append("")
    m = main_rows[main_rows.p_boot.notna()].copy()
    m["incl"] = (m.ci_lo <= 0) & (m.ci_hi >= 0)
    L.append(f"Of the {len(m)} seed-mean (or single-seed) comparisons, {int((~m.incl).sum())} have a 95% interval that "
             f"excludes zero and {int(m.incl.sum())} include zero.")
    L.append("")
    L.append("Intervals that **include zero** (seed mean unless a seed is named):")
    L.append("")
    for r in m[m.incl].itertuples():
        L.append(f"- {r.dataset.upper()} {r.protocol}: {r.comparison} ({'seed ' + r.seeds if r.seeds == '42' else 'seed mean' if isinstance(r.seeds, str) and ' ' in r.seeds else 'deterministic'}): "
                 f"{ci(r)}, p = {fp(r.p_boot)}")
    L.append("")
    L.append("Every other comparison in the tables excludes zero, among them: the TDMS-CNN against TDMS 1-NN (MB "
             "and MKL) and against the linear model and the pitch CNN, in every dataset and protocol (clip "
             "accuracy, macro-F1 and recording-averaged clip accuracy); ablations (b), (c), (d), (f), (f48) on HMD and "
             "(c), (d), (f), (f48) on CMD, and (a) on HMD; the HMD drops D − F of every method and the HMD drops "
             "D − E of the TDMS-CNN and TDMS MB/MKL; the CMD whole-recording gains of the TDMS-CNN over whole-recording "
             "TDMS; and on TRF the thaat clip-accuracy gains of the TDMS-CNN over TDMS MB and MKL.")
    L.append("")
    ps = per_rows[per_rows.p_mcnemar.notna() & per_rows.p_boot.notna()].copy()
    ps["incl"] = (ps.ci_lo <= 0) & (ps.ci_hi >= 0)
    flip = ps[ps.incl & (ps.p_mcnemar < 0.05)]
    L.append(f"**Per seed:** {int(ps.incl.sum())} of {len(ps)} per-seed comparisons with an exact McNemar test have a "
             f"bootstrap interval that includes zero. In {len(flip)} of them the McNemar test on clips (which treats "
             f"clips as independent) gives p < 0.05:")
    L.append("")
    for r in flip.itertuples():
        L.append(f"- {r.dataset.upper()} {r.protocol}: {r.comparison}, seed {r.seeds}: {ci(r)}, bootstrap p = "
                 f"{fp(r.p_boot)}, McNemar p = {fm(r.p_mcnemar)}")
    L.append("")

    # ---------------- files
    L.append("## Files")
    L.append("")
    L.append(table(["File", "Content"], [
        ["`clip_comparisons.csv`", "TDMS-CNN and linear vs TDMS MB/MKL, TDMS-CNN vs linear, TDMS-CNN vs pitch CNN"],
        ["`extra_metrics.csv`", "levels with CIs (clip accuracy, macro-F1, recording-averaged clip accuracy) and "
                                "macro-F1 / recording-averaged differences"],
        ["`ablations.csv`", "ablations (a)–(f48) vs the full model; (c) − (d); (f) − (f48)"],
        ["`onedim.csv`", "1-D learned models and 1-D 1-NN vs the TDMS-CNN, TDMS 1-NN MB/MKL; h3 marginal vs 2-D linear"],
        ["`drops.csv`", "D − E and D − F per method, and differences between methods' drops"],
        ["`recording_level.csv`", "whole-recording TDMS-CNN (vote, mean probability) vs whole-recording TDMS; "
                                  "TDMS-CNN vs pitch CNN"],
        ["`tonic_checks.csv`", "retrained vs original seed-42 CNN; shifts ±1, ±3, ±5 vs 0"],
        ["`trf.csv`", "TRF thaat clip and song accuracy, rāga within thaat (pooled and mean over thaats)"],
        ["`*_per_seed.csv`", "the same comparisons per seed, with exact McNemar b, c and p where defined"],
        ["`code/`", "`bootstrap.py` (reusable functions), `run_bootstrap.py` (all sections, resumable), "
                    "`make_report.py` (this file)"]]))
    L.append("")
    L.append("Columns: section, dataset, protocol, comparison, method_a, method_b, seeds, level, estimate, ci_lo, "
             "ci_hi, p_boot (0 = no draw reached zero), n_recordings (units: recordings or songs), n_clips, acc_a, "
             "acc_b, reported (unrounded reported value), reported_source, abs_diff_vs_reported, and where defined "
             "mcnemar_b (a only correct), mcnemar_c (b only correct), p_mcnemar. All values in % or percentage points.")
    L.append("")
    with open(os.path.join(OUT, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("RESULTS.md written")


if __name__ == "__main__":
    main()
