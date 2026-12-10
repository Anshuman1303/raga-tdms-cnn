"""Writes experiments/tdms-cnn-bootstrap-extra/results/RESULTS.md from the two CSV files written by run_extra.py."""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, ".."))
rec = pd.read_csv(os.path.join(OUT, "recording_clustered.csv"))
art = pd.read_csv(os.path.join(OUT, "artist_clustered.csv"))


def fp(p):
    return "< 1e-4" if p == 0 else f"{p:.4f}"


def table(df):
    lines = ["| Dataset | Protocol | Comparison | Diff. [95% CI] | p (bootstrap) | CI excludes 0 | Units |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.dataset.upper()} | {r.protocol} | {r.comparison} | {r.estimate:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | "
                     f"{fp(r.p_boot)} | {'yes' if r.ci_excludes_zero else 'no'} | {r.n_units} |")
    return "\n".join(lines)


txt = f"""# Additional cluster-bootstrap intervals for the TDMS-CNN comparisons

All intervals are computed from stored per-clip predictions; no model was trained. Code: `code/run_extra.py` (computation), `code/make_report.py` (this file). The bootstrap itself is the unchanged function `bootstrap_accuracy` of `experiments/tdms-cnn-bootstrap/results/code/bootstrap.py`. Choices are listed in `DEVIATIONS.md`.

## Inputs

- Clip 1-NN (MB) and the validation-selected clip k-NN (MB): `experiments/tdms-cnn-nn-baselines/results/predictions_best_variants.csv.gz` (rows `clip 1-NN (existing)` and `clip k-NN`, selection `best (validation)`).
- TDMS-CNN (full model), linear softmax, 1-D linear softmax on the TDMS marginal, TDMS 1-NN: the per-clip table of `experiments/tdms-cnn-bootstrap/results/code/run_bootstrap.py` (`clip_table`), built from `experiments/tdms-cnn-pilot/results/`, `experiments/tdms-cnn-robustness/results/` and `experiments/tdms-cnn-checks/results/`.
- Lead artist of each recording: `experiments/tdms2016-reevaluation/results/folds_hmd.csv` and `experiments/tdms2016-carnatic-reevaluation/results/folds_cmd.csv` (`artist_id`; HMD 56 artists, CMD 64).

## Method

- **Draws:** 10,000, `numpy.random.default_rng(0)` restarted for every comparison, 95% percentile interval, two-sided bootstrap p as in `experiments/tdms-cnn-bootstrap/results/`. Statistic: difference in pooled clip accuracy (points); three-seed models use the clip correctness averaged over seeds 42, 142 and 242.
- **(a) Recording-clustered:** unit = recording, resampled within each rāga (stratified), exactly as in `experiments/tdms-cnn-bootstrap/results/`.
- **(b) Artist-clustered:** unit = lead artist; all recordings and clips of a drawn artist enter together. **Unstratified** (one stratum): most artists sing several rāgas (HMD median 3 rāgas per artist, up to 16), so artists cannot be grouped by rāga.
- **Drops** (D − F, D − E) pair the same clips under the two protocols on the same draw. The difference between two methods' drops uses the same draws for both.

## Reproduction checks

Asserted in `run_extra.py` (tolerance 1e-9 for intervals, 1e-6 for drops): the stored clip 1-NN (MB) equals the TDMS 1-NN MB of the per-clip table for every clip; recording-clustered TDMS-CNN − linear softmax and TDMS-CNN − TDMS 1-NN MB reproduce `experiments/tdms-cnn-bootstrap/results/clip_comparisons.csv` (estimate and interval); TDMS-CNN − clip k-NN MB reproduces `experiments/tdms-cnn-nn-baselines/results/bootstrap_cnn_minus_baseline.csv`; the artist-clustered drop estimates equal `experiments/tdms-cnn-robustness/results/drops_mean_sd.csv`.

## Table 1. Recording-clustered, rāga-stratified intervals (clip accuracy, points)

{table(rec)}

Units = test recordings (HMD 13,779 clips, CMD 14,631).

## Table 2. Artist-clustered, unstratified intervals (clip accuracy, points)

{table(art)}

Units = lead artists. Rows "drop D − q" give the method's clip accuracy under D minus under protocol q (paired on the same clips); rows "drop D − q: A − B" give the difference between the two methods' drops on the same draws.

## Main points

1. **Gain breakdown (recording-clustered, protocol D).** Clip k-NN (MB) is above clip 1-NN (MB) by {rec.query("dataset=='hmd' and protocol=='D' and comparison=='clip k-NN MB - clip 1-NN MB'").estimate.iloc[0]:.2f} (HMD) and {rec.query("dataset=='cmd' and protocol=='D' and comparison=='clip k-NN MB - clip 1-NN MB'").estimate.iloc[0]:.2f} (CMD) points; the linear softmax above clip k-NN by {rec.query("dataset=='hmd' and protocol=='D' and comparison=='Linear softmax - clip k-NN MB'").estimate.iloc[0]:.2f} and {rec.query("dataset=='cmd' and protocol=='D' and comparison=='Linear softmax - clip k-NN MB'").estimate.iloc[0]:.2f}; the TDMS-CNN above the linear softmax by {rec.query("dataset=='hmd' and protocol=='D' and comparison=='TDMS-CNN - Linear softmax'").estimate.iloc[0]:.2f} and {rec.query("dataset=='cmd' and protocol=='D' and comparison=='TDMS-CNN - Linear softmax'").estimate.iloc[0]:.2f}. Every interval of these steps excludes zero in every dataset and protocol.
2. **Artist-clustered gains.** With artists resampled, every TDMS-CNN − clip k-NN and TDMS-CNN − clip 1-NN interval stays above zero under D, E and F (smallest lower end {art[art.comparison.isin(['TDMS-CNN - clip k-NN MB'])].ci_lo.min():.2f} points for k-NN).
3. **Unseen artists (artist-clustered).** HMD: the TDMS-CNN drop D − F is {art.query("dataset=='hmd' and comparison=='TDMS-CNN: drop D - F'").estimate.iloc[0]:.2f} [{art.query("dataset=='hmd' and comparison=='TDMS-CNN: drop D - F'").ci_lo.iloc[0]:.2f}, {art.query("dataset=='hmd' and comparison=='TDMS-CNN: drop D - F'").ci_hi.iloc[0]:.2f}], TDMS 1-NN MB {art.query("dataset=='hmd' and comparison=='TDMS 1-NN MB: drop D - F'").estimate.iloc[0]:.2f} [{art.query("dataset=='hmd' and comparison=='TDMS 1-NN MB: drop D - F'").ci_lo.iloc[0]:.2f}, {art.query("dataset=='hmd' and comparison=='TDMS 1-NN MB: drop D - F'").ci_hi.iloc[0]:.2f}]; difference of drops {art.query("dataset=='hmd' and comparison=='drop D - F: TDMS-CNN - TDMS 1-NN MB'").estimate.iloc[0]:.2f} [{art.query("dataset=='hmd' and comparison=='drop D - F: TDMS-CNN - TDMS 1-NN MB'").ci_lo.iloc[0]:.2f}, {art.query("dataset=='hmd' and comparison=='drop D - F: TDMS-CNN - TDMS 1-NN MB'").ci_hi.iloc[0]:.2f}] (includes zero). CMD: difference of drops {art.query("dataset=='cmd' and comparison=='drop D - F: TDMS-CNN - TDMS 1-NN MB'").estimate.iloc[0]:.2f} [{art.query("dataset=='cmd' and comparison=='drop D - F: TDMS-CNN - TDMS 1-NN MB'").ci_lo.iloc[0]:.2f}, {art.query("dataset=='cmd' and comparison=='drop D - F: TDMS-CNN - TDMS 1-NN MB'").ci_hi.iloc[0]:.2f}].
4. **Same model, 1-D against 2-D input (recording-clustered).** The linear softmax on the 2-D surface is above the linear softmax on the 1-D TDMS marginal by {rec.query("dataset=='hmd' and protocol=='D' and comparison.str.startswith('Linear softmax (2-D')").estimate.iloc[0]:.2f} (HMD) and {rec.query("dataset=='cmd' and protocol=='D' and comparison.str.startswith('Linear softmax (2-D')").estimate.iloc[0]:.2f} (CMD) points under D; every interval excludes zero.

## Files

| File | Content |
|---|---|
| `recording_clustered.csv` | Table 1, one row per dataset, protocol and comparison (acc_a, acc_b, estimate, ci_lo, ci_hi, p_boot, n_units, n_clips) |
| `artist_clustered.csv` | Table 2, same columns |
| `code/` | `run_extra.py`, `make_report.py` (copies of the code that produced these files) |
"""
open(os.path.join(OUT, "RESULTS.md"), "w", encoding="utf-8").write(txt)
print("written")
