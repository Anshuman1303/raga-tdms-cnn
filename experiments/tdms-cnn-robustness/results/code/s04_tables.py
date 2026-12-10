"""Markdown tables for RESULTS.md from the CSVs written by s02 and s03 (writes work/tables.md), and GPU time
from run_info.csv and work/driver_events.jsonl."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, WORK, fmt_p

DSN = {"hmd": "HMD", "cmd": "CMD"}


def pm(m, s, nd=1):
    return f"{m:.{nd}f} ± {s:.{nd}f}" if s == s else f"{m:.{nd}f}"


def main():
    L = []
    S = pd.read_csv(os.path.join(OUT, "seeds_mean_sd.csv"))
    L.append("## Clip level, selected settings (pooled clip accuracy, macro-F1, vote accuracy; %)\n")
    L.append("| Dataset | Protocol | Method | Clip acc. seed 42 / 142 / 242 | Clip acc. mean ± sd | Macro-F1 mean ± sd | Vote acc. mean ± sd |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in S[S.variant == "full"].iterrows():
        seeds = " / ".join(f"{r.get(f'clip_acc_seed{s}', np.nan):.1f}" for s in (42, 142, 242))
        L.append(f"| {DSN[r.dataset]} | {r.protocol} | {r.method} | {seeds} | {pm(r.clip_acc_mean, r.clip_acc_sd)} | "
                 f"{pm(r.macro_f1_mean, r.macro_f1_sd)} | {pm(r.vote_acc_mean, r.vote_acc_sd)} |")
    D = pd.read_csv(os.path.join(OUT, "drops_per_seed.csv"))
    Dm = pd.read_csv(os.path.join(OUT, "drops_mean_sd.csv"))
    L.append("\n## Drops (points)\n")
    L.append("| Dataset | Method | Comparison | Seed 42 (p) | Seed 142 (p) | Seed 242 (p) | Mean ± sd |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in Dm.iterrows():
        g = D[(D.dataset == r.dataset) & (D.method == r.method) & (D.comparison == r.comparison)]
        if r.method.startswith("TDMS "):
            x = g.iloc[0]
            cells = [f"{x.drop_points:.1f} ({fmt_p(x.mcnemar_p)}), deterministic", "", ""]
        else:
            cells = []
            for s in (42, 142, 242):
                x = g[pd.to_numeric(g.seed, errors="coerce") == s]
                cells.append(f"{x.drop_points.iloc[0]:.1f} ({fmt_p(x.mcnemar_p.iloc[0])})" if len(x) else "")
        L.append(f"| {DSN[r.dataset]} | {r.method} | {r.comparison} | {' | '.join(cells)} | {pm(r.drop_mean, r.drop_sd)} |")
    M = pd.read_csv(os.path.join(OUT, "mcnemar_vs_tdms_per_seed.csv"))
    G = pd.read_csv(os.path.join(OUT, "gain_vs_tdms_mean_sd.csv"))
    for ref in ("TDMS MB", "TDMS MKL"):
        L.append(f"\n## Gain over {ref} (points; b / c, p)\n")
        L.append("| Dataset | Protocol | Method | Seed 42 | Seed 142 | Seed 242 | Mean ± sd |")
        L.append("|---|---|---|---|---|---|---|")
        for _, r in G[G.vs == ref].iterrows():
            g = M[(M.dataset == r.dataset) & (M.protocol == r.protocol) & (M.method == r.method) & (M.vs == ref)]
            cells = []
            for s in (42, 142, 242):
                x = g[g.seed == s]
                cells.append(f"+{x.gain_points.iloc[0]:.1f} ({x.b_method_only.iloc[0]} / {x.c_ref_only.iloc[0]}, "
                             f"{fmt_p(x.p.iloc[0])})" if len(x) else "")
            L.append(f"| {DSN[r.dataset]} | {r.protocol} | {r.method} | {' | '.join(cells)} | {pm(r.gain_mean, r.gain_sd)} |")
    if os.path.exists(os.path.join(OUT, "ablation_per_seed.csv")) and os.path.getsize(os.path.join(OUT, "ablation_per_seed.csv")) > 5:
        A = pd.read_csv(os.path.join(OUT, "ablation_per_seed.csv"))
        Am = pd.read_csv(os.path.join(OUT, "ablation_mean_sd.csv"))
        L.append("\n## Ablations, protocol D (clip accuracy %, paired difference to the full model in points)\n")
        L.append("| Dataset | Variant | Seeds | Clip acc. mean ± sd | Full model, same seeds | Diff. seed 42 (b / c, p) | Diff. seed 142 (p) | Diff. seed 242 (p) | Diff. mean ± sd | Macro-F1 mean ± sd | Vote acc. mean ± sd |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in Am.iterrows():
            g = A[(A.dataset == r.dataset) & (A.variant == r.variant)]
            cells = []
            for s in (42, 142, 242):
                x = g[g.seed == s]
                if not len(x):
                    cells.append("not run")
                    continue
                x = x.iloc[0]
                bc = f"{x.b_variant_only} / {x.c_full_only}, " if s == 42 else ""
                cells.append(f"{x.diff_points:+.1f} ({bc}{fmt_p(x.mcnemar_p)})")
            L.append(f"| {DSN[r.dataset]} | {r.label} | {r.n_seeds} | {pm(r.acc_mean, r.acc_sd)} | "
                     f"{pm(r.full_acc_mean_same_seeds, r.full_acc_sd_same_seeds)} | {' | '.join(cells)} | "
                     f"{pm(r.diff_mean, r.diff_sd)} | {pm(r.macro_f1_mean, r.macro_f1_sd)} | {pm(r.vote_acc_mean, r.vote_acc_sd)} |")
    R = pd.read_csv(os.path.join(OUT, "recording_accuracy.csv"))
    RM = pd.read_csv(os.path.join(OUT, "recording_mcnemar.csv"))
    L.append("\n## Recording level (accuracy %, 95% bootstrap CI)\n")
    L.append("| Dataset | Protocol | Method | Seed | Correct / n | Acc. [95% CI] | vs whole-rec. TDMS MKL: diff. (b / c, p) | vs whole-rec. TDMS MB: diff. (b / c, p) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in R.iterrows():
        sd = "" if pd.isna(r.seed) else int(r.seed)
        cells = []
        for v in ("MKL", "MB"):
            x = RM[(RM.dataset == r.dataset) & (RM.protocol == r.protocol) & (RM.method == r.method)
                   & (RM.seed == r.seed) & (RM.vs == f"TDMS 1-NN whole recording, {v}")]
            cells.append(f"{x.diff_points.iloc[0]:+.1f} ({x.b_method_only.iloc[0]} / {x.c_ref_only.iloc[0]}, "
                         f"{fmt_p(x.p.iloc[0])})" if len(x) else "")
        L.append(f"| {DSN[r.dataset]} | {r.protocol} | {r.method} | {sd} | {r.n_correct} / {r.n_recordings} | "
                 f"{r.accuracy:.1f} [{r.ci95_lo:.1f}, {r.ci95_hi:.1f}] | {cells[0]} | {cells[1]} |")
    RC = pd.read_csv(os.path.join(OUT, "recording_cnn_mean_sd.csv"))
    L.append("\n## Recording level, TDMS-CNN mean ± sd over seeds\n")
    L.append("| Dataset | Protocol | Aggregation | Seeds | Per seed | Mean ± sd |")
    L.append("|---|---|---|---|---|---|")
    for _, r in RC.iterrows():
        L.append(f"| {DSN[r.dataset]} | {r.protocol} | {r.method} | {r.n_seeds} | {r.accuracies} | {pm(r.accuracy_mean, r.accuracy_sd)} |")
    # GPU time
    ri = pd.read_csv(os.path.join(OUT, "run_info.csv"))
    new = ri[~((ri.seed == 42) & (ri.variant == "full"))]
    L.append("\n## GPU time (new runs only; seed-42 full runs are the pilot's)\n")
    for (kind, var), g in new.groupby(["model", "variant"]):
        L.append(f"- {kind} {var}: {len(g)} folds, train_seconds {g.train_seconds.sum() / 3600:.2f} h, "
                 f"paused {g.paused_seconds.sum():.0f} s, mean epochs {g.epochs_run.mean():.1f}")
    L.append(f"- total: {len(new)} folds, {new.train_seconds.sum() / 3600:.2f} h")
    ev = [json.loads(l) for l in open(os.path.join(WORK, "driver_events.jsonl"))]
    ends = [e for e in ev if e["msg"] == "end"]
    starts = [e for e in ev if e["msg"] == "start"]
    L.append(f"- fold processes: {len(ends)} ended, wall-clock in fold processes {sum(e['seconds'] for e in ends) / 3600:.2f} h, "
             f"lock wait {sum(e.get('lock_wait_seconds', 0) for e in starts) / 3600:.2f} h, "
             f"failed {sum(e['returncode'] != 0 for e in ends)}, retries {sum(e['msg'].startswith('fold failed') for e in ev)}")
    if starts and ends:
        L.append(f"- first start {starts[0]['time']}, last end {ends[-1]['time']}")
    open(os.path.join(WORK, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
