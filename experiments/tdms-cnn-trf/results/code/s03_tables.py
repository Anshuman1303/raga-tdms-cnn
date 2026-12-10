"""Step 3: markdown tables for RESULTS.md, read from the CSVs written by s02_stats.py (experiments/tdms-cnn-trf/results/).
Prints to stdout and writes work/tables.md."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, WORK

ORDER = ["cnn", "linear", "tdms_mkl", "tdms_mb", "majumder"]


def pm(m, s, d=1):
    if s != s:
        return f"{m:.{d}f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


def fmt_p(p):
    return "< 1e-300" if p == 0 else (f"{p:.2g}" if p < 0.001 else f"{p:.3f}")


def main():
    A = pd.read_csv(os.path.join(OUT, "summary_seeds.csv"))
    T = pd.read_csv(os.path.join(OUT, "summary.csv"), dtype={"fold": str, "seed": str})
    BL = pd.read_csv(os.path.join(OUT, "baselines.csv"))
    MC = pd.read_csv(os.path.join(OUT, "mcnemar.csv"))
    RI = pd.read_csv(os.path.join(OUT, "run_info.csv"))
    out = []

    def row(method, task):
        return A[(A.method == method) & (A.task == task)].iloc[0]

    # ---- thaat
    out.append("### Thaat (10 classes)\n")
    out.append("| Method | Clip acc., pooled | Clip acc., fold mean | Fold sd | Macro-F1 (fold mean) | Song acc. (fold mean) | Pooled clip acc. per seed (42 / 142 / 242) |")
    out.append("|---|---|---|---|---|---|---|")
    for m in ORDER:
        r = row(m, "thaat")
        per = ""
        if m in ("cnn", "linear"):
            v = T[(T.method == m) & (T.task == "thaat") & (T.fold == "pooled")].sort_values("seed", key=lambda s: s.astype(int))
            per = " / ".join(f"{x:.1f}" for x in v.clip_acc)
        out.append(f"| {r.method_name} | {pm(r.clip_acc_pooled_mean, r.clip_acc_pooled_seedsd)} | "
                   f"{pm(r.clip_acc_foldmean_mean, r.clip_acc_foldmean_seedsd)} | {r.clip_acc_foldsd_mean:.1f} | "
                   f"{pm(r.macro_f1_foldmean_mean, r.macro_f1_foldmean_seedsd)} | "
                   f"{pm(r.song_acc_foldmean_mean, r.song_acc_foldmean_seedsd)} | {per} |")
    b = BL[BL.task == "thaat"].iloc[0]
    out.append(f"| Majority class | – | {pm(b.majority_mean, b.majority_sd)} (fold mean ± fold sd) | – | – | – | – |")
    out.append(f"| Uniform chance | {b.chance:.1f} | {b.chance:.1f} | – | – | – | – |\n")

    # ---- raga within thaat
    out.append("### Rāga within thaat (true thaat given; mean over the 10 thaats per fold, then over folds)\n")
    out.append("| Method | Clip acc., mean over thaats (fold mean) | Fold sd | Macro-F1 | Song acc. | Clip acc. pooled over all thaats' models | Mean over thaats per seed (42 / 142 / 242) |")
    out.append("|---|---|---|---|---|---|---|")
    for m in ORDER:
        r, p = row(m, "raga:mean_over_thaats"), row(m, "raga:pooled")
        per = ""
        if m in ("cnn", "linear"):
            v = T[(T.method == m) & (T.task == "raga:mean_over_thaats") & (T.fold == "mean")].sort_values("seed", key=lambda s: s.astype(int))
            per = " / ".join(f"{x:.1f}" for x in v.clip_acc)
        out.append(f"| {r.method_name} | {pm(r.clip_acc_foldmean_mean, r.clip_acc_foldmean_seedsd)} | "
                   f"{r.clip_acc_foldsd_mean:.1f} | {pm(r.macro_f1_foldmean_mean, r.macro_f1_foldmean_seedsd)} | "
                   f"{pm(r.song_acc_foldmean_mean, r.song_acc_foldmean_seedsd)} | "
                   f"{pm(p.clip_acc_pooled_mean, p.clip_acc_pooled_seedsd)} | {per} |")
    b = BL[BL.task == "raga:mean_over_thaats"].iloc[0]
    out.append(f"| Majority class | {pm(b.majority_mean, b.majority_sd)} (fold mean ± fold sd) | – | – | – | – | – |")
    out.append(f"| Uniform chance | {b.chance:.1f} | – | – | – | – | – |\n")

    # ---- per thaat
    out.append("### Rāga within thaat, per thaat (clip acc., fold mean; trained models: 3-seed mean ± sd)\n")
    out.append("| Thaat | Rāgas | TDMS-CNN | Linear softmax | TDMS 1-NN, MKL | TDMS 1-NN, MB | Majumder S4 | Chance | Majority |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for task in [t for t in BL.task if t.startswith("raga:") and t != "raga:mean_over_thaats"]:
        cells = []
        for m in ORDER:
            r = row(m, task)
            cells.append(pm(r.clip_acc_foldmean_mean, r.clip_acc_foldmean_seedsd))
        b = BL[BL.task == task].iloc[0]
        nr = int(RI[RI.task == task].n_classes.iloc[0])
        out.append(f"| {task[5:]} | {nr} | " + " | ".join(cells) + f" | {b.chance:.1f} | {b.majority_mean:.1f} |")
    out.append("")

    # ---- McNemar
    out.append("### Paired exact McNemar tests (all 1488 clips matched)\n")
    out.append("| Method | Task | vs | Acc. (per seed) | Acc. vs | Diff., 3-seed mean | b / c per seed | p per seed |")
    out.append("|---|---|---|---|---|---|---|---|")
    vsname = {"tdms_mkl": "TDMS MKL", "tdms_mb": "TDMS MB", "majumder": "Majumder S4", "linear": "Linear softmax"}
    for m in ("cnn", "linear"):
        for task in ("thaat", "raga (pooled over thaats)"):
            for vs in ("tdms_mkl", "tdms_mb", "majumder", "linear"):
                g = MC[(MC.method == m) & (MC.task == task) & (MC.vs == vs)].sort_values("seed")
                if g.empty:
                    continue
                out.append(f"| {'TDMS-CNN' if m == 'cnn' else 'Linear softmax'} | {task} | {vsname[vs]} | "
                           f"{' / '.join(f'{x:.1f}' for x in g.acc)} | "
                           f"{' / '.join(f'{x:.1f}' for x in g.acc_vs.unique()) if vs != 'linear' else ' / '.join(f'{x:.1f}' for x in g.acc_vs)} | "
                           f"{g['diff'].mean():+.1f} | {', '.join(f'{b}/{c}' for b, c in zip(g.b_method_only, g.c_vs_only))} | "
                           f"{', '.join(fmt_p(p) for p in g.p_value)} |")
    out.append("")

    # ---- run info
    out.append("### Training runs\n")
    out.append("| Method | Task | Models | Best epoch: median (min–max) | Epochs run: median (max) | Training time, total (min) |")
    out.append("|---|---|---|---|---|---|")
    for m in ("cnn", "linear"):
        for task, sel in (("thaat", RI.task == "thaat"), ("rāga within thaat", RI.task != "thaat")):
            g = RI[(RI.method == m) & sel]
            out.append(f"| {'TDMS-CNN' if m == 'cnn' else 'Linear softmax'} | {task} | {len(g)} | "
                       f"{g.best_epoch.median():.0f} ({g.best_epoch.min()}–{g.best_epoch.max()}) | "
                       f"{g.epochs_run.median():.0f} ({g.epochs_run.max()}) | {g.train_seconds.sum() / 60:.1f} |")
    txt = "\n".join(out)
    print(txt)
    open(os.path.join(WORK, "tables.md"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
