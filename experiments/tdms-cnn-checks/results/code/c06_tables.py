"""Markdown tables for RESULTS.md from the CSVs in experiments/tdms-cnn-checks/results/ (and, for reference rows, the pilot
and robustness results). Writes work/tables.md."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, OUT, PILOT_RES, PROTOCOLS, ROB_RES, WORK, fmt_p

DSN = {"hmd": "HMD", "cmd": "CMD"}
METHOD_ORDER = ["h1 linear softmax", "h2 MLP", "h3 1-D CNN", "1-NN, Bhattacharyya (MB)"]


def pm(m, s):
    return f"{m:.1f}" if not np.isfinite(s) else f"{m:.1f} ± {s:.1f}"


def table_main(ms, pil, rob):
    L = ["| Dataset | Protocol | Input | Method | Clip acc. per seed (42 / 142 / 242) | Clip acc. mean ± sd | "
         "Macro-F1 mean ± sd | Vote acc. mean ± sd |", "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for p in PROTOCOLS:
            for v in ("MKL", "MB"):
                q = pil[(pil.dataset == ds) & (pil.method == "TDMS 1-NN") & (pil.variant_or_setting == v)
                        & (pil.protocol == p) & (pil.fold == "pooled")].iloc[0]
                L.append(f"| {DSN[ds]} | {p} | 2-D TDMS | TDMS 1-NN, {v} (reference) | deterministic | "
                         f"{q.clip_acc:.1f} | {q.macro_f1:.1f} | {q.vote_acc:.1f} |")
            for meth, src in (("Linear softmax", "rob"), ("Full TDMS-CNN", "ms")):
                if src == "rob":
                    q = rob[(rob.dataset == ds) & (rob.method == "Linear softmax") & (rob.protocol == p)].iloc[0]
                    per = " / ".join(f"{q[f'clip_acc_seed{s}']:.1f}" for s in (42, 142, 242))
                    L.append(f"| {DSN[ds]} | {p} | 2-D TDMS | Linear softmax (reference) | {per} | "
                             f"{pm(q.clip_acc_mean, q.clip_acc_sd)} | {pm(q.macro_f1_mean, q.macro_f1_sd)} | "
                             f"{pm(q.vote_acc_mean, q.vote_acc_sd)} |")
                else:
                    q = ms[(ms.dataset == ds) & (ms.method == meth) & (ms.protocol == p)].iloc[0]
                    per = " / ".join(f"{float(x):.1f}" for x in q.clip_acc_per_seed.split())
                    L.append(f"| {DSN[ds]} | {p} | 2-D TDMS | **Full TDMS-CNN** (reference) | {per} | "
                             f"{pm(q.clip_acc_mean, q.clip_acc_sd)} | {pm(q.macro_f1_mean, q.macro_f1_sd)} | "
                             f"{pm(q.vote_acc_mean, q.vote_acc_sd)} |")
            for inp in ("TDMS marginal", "pitch histogram"):
                for meth in METHOD_ORDER:
                    g = ms[(ms.dataset == ds) & (ms.protocol == p) & (ms.input == inp) & (ms.method == meth)]
                    if g.empty:
                        continue
                    q = g.iloc[0]
                    per = ("deterministic" if q.n_seeds == 1 else
                           " / ".join(f"{float(x):.1f}" for x in q.clip_acc_per_seed.split()))
                    L.append(f"| {DSN[ds]} | {p} | 1-D {inp} | {meth} | {per} | {pm(q.clip_acc_mean, q.clip_acc_sd)} | "
                             f"{pm(q.macro_f1_mean, q.macro_f1_sd)} | {pm(q.vote_acc_mean, q.vote_acc_sd)} |")
    return "\n".join(L)


def table_vs(mc, vs_name, title_ref):
    L = [f"| Dataset | Protocol | Input | Method | Seed 42: diff. (b / c, p) | Seed 142: diff. (b / c, p) | "
         f"Seed 242: diff. (b / c, p) | Diff. mean ± sd |", "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for p in PROTOCOLS:
            for inp in ("TDMS marginal", "pitch histogram"):
                for meth in METHOD_ORDER:
                    g = mc[(mc.dataset == ds) & (mc.protocol == p) & (mc.input == inp) & (mc.method == meth)]
                    if meth.startswith("1-NN"):
                        if vs_name == "Full TDMS-CNN, same seed":
                            g = g[g.vs.str.startswith("Full TDMS-CNN, seed")]
                            g = g.assign(seed=[int(v.split()[-1]) for v in g.vs])
                        else:
                            g = g[g.vs == vs_name]
                    else:
                        g = g[g.vs == vs_name]
                    if g.empty:
                        continue
                    cells = []
                    for s in (42, 142, 242):
                        h = g[g.seed == s] if not (meth.startswith("1-NN") and vs_name != "Full TDMS-CNN, same seed") else g
                        if h.empty:
                            cells.append("")
                            continue
                        x = h.iloc[0]
                        cells.append(f"{x.diff_points:+.1f} ({x.b_method_only} / {x.c_ref_only}, {fmt_p(x.p_value)})")
                        if meth.startswith("1-NN") and vs_name != "Full TDMS-CNN, same seed":
                            cells += ["deterministic", "deterministic"]
                            break
                    d = g.diff_points.values
                    mean = f"{d.mean():+.1f} ± {d.std(ddof=1):.1f}" if len(d) > 1 else f"{d[0]:+.1f}"
                    L.append(f"| {DSN[ds]} | {p} | {inp} | {meth} | " + " | ".join(cells) + f" | {mean} |")
    return "\n".join(L)


def table_sel(sl):
    L = ["| Input | Dataset | Family | Setting | Weight decay | Dropout | Mean val. macro-F1 (D, 5 folds) | "
         "Mean best epoch | Selected |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in sl.iterrows():
        L.append(f"| {x.input} | {DSN[x.dataset]} | {x.family} | {x.setting} | {x.weight_decay:g} | {x.dropout:g} | "
                 f"{x.mean_val_macro_f1:.2f} | {x.mean_best_epoch:.1f} | {'yes' if x.selected else 'no'} |")
    return "\n".join(L)


def table_retrain(rt):
    L = ["| Dataset | Fold | Retrained clip acc. | Original clip acc. | Diff. | Retrained vote acc. | Original vote acc. |",
         "|---|---|---|---|---|---|---|"]
    for _, x in rt.iterrows():
        L.append(f"| {DSN[x.dataset]} | {x.fold} | {x.retrained_clip_acc:.2f} | {x.original_clip_acc:.2f} | "
                 f"{x.diff_points:+.2f} | {x.retrained_vote_acc:.1f} | {x.original_vote_acc:.1f} |")
    p = rt[rt.fold == "pooled"]
    extra = [f"{DSN[x.dataset]}: same predicted raga for {int(x.n_same_prediction)} of {int(x.n_clips)} clips; "
             f"McNemar retrained vs original b / c = {int(x.b_retrained_only)} / {int(x.c_original_only)}, "
             f"p = {fmt_p(x.mcnemar_p)}" for _, x in p.iterrows()]
    return "\n".join(L) + "\n\n" + "\n".join(f"- {e}" for e in extra)


def table_shift(cv, col):
    meths = ["TDMS-CNN", "TDMS 1-NN MB", "TDMS 1-NN MKL"]
    hdr = "| Shift (bins) | Cents | " + " | ".join(f"{DSN[ds]} {m}" for ds in DATASETS for m in meths) + " |"
    L = [hdr, "|" + "---|" * (2 + 2 * len(meths))]
    order = ["0", "0u", "1", "-1", "2", "-2", "3", "-3", "5", "-5", "10", "-10", "20", "-20", "50", "70"]
    for s in order:
        cells = []
        for ds in DATASETS:
            for m in meths:
                g = cv[(cv.dataset == ds) & (cv.method == m) & (cv["shift"].astype(str) == s)]
                if g.empty:
                    cells.append("n/a" if s == "0u" and m == "TDMS-CNN" else "")
                else:
                    v = g.iloc[0][col]
                    cells.append(f"{v:+.1f}" if "minus" in col else f"{v:.1f}")
        lab = {"0u": "0 (fold-unfold only)", "50": "+50 (Pa as tonic)", "70": "+70 (Ma as tonic)"}.get(
            s, s if s.startswith("-") or s == "0" else "+" + s)
        cents = "0" if s == "0u" else str(10 * int(s))
        L.append(f"| {lab} | {cents} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main():
    parts = []
    pil = pd.read_csv(os.path.join(PILOT_RES, "summary.csv"))
    rob = pd.read_csv(os.path.join(ROB_RES, "seeds_mean_sd.csv"))
    f = os.path.join(OUT, "check1_mean_sd.csv")
    if os.path.exists(f):
        ms = pd.read_csv(f, keep_default_na=False, na_values={"clip_acc_sd": ["", "nan"], "macro_f1_sd": ["", "nan"],
                                                              "vote_acc_sd": ["", "nan"]})
        mc = pd.read_csv(os.path.join(OUT, "check1_mcnemar.csv"))
        parts += ["## T1 main", table_main(ms, pil, rob),
                  "## T2 vs full TDMS-CNN", table_vs(mc, "Full TDMS-CNN, same seed", "full"),
                  "## T3 vs TDMS MB", table_vs(mc, "TDMS 1-NN MB", "MB"),
                  "## T4 selection", table_sel(pd.read_csv(os.path.join(OUT, "check1_selection.csv")))]
    f = os.path.join(OUT, "check2_shift_curves.csv")
    if os.path.exists(f):
        cv = pd.read_csv(f, dtype={"shift": str})
        parts += ["## T5 retrain", table_retrain(pd.read_csv(os.path.join(OUT, "check2_retrain_vs_original.csv"))),
                  "## T6 clip acc", table_shift(cv, "clip_acc"), "## T7 clip minus s0", table_shift(cv, "clip_acc_minus_s0"),
                  "## T8 vote acc", table_shift(cv, "vote_acc")]
    open(os.path.join(WORK, "tables.md"), "w", encoding="utf-8").write("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
