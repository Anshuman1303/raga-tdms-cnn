"""Step 5: copy the result files to experiments/tdms-cnn-nn-baselines/results/ and write the markdown tables used in
RESULTS.md (work/tables.md). Every number in the tables is read from the CSVs written by steps 1-4.
"""
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ALPHAS, DATASETS, DEFAULT, DISTANCES, HERE, K_GRID, OUT, PROTOCOLS, SIGMAS, WORK  # noqa: E402

import pandas as pd  # noqa: E402

COLS = [(ds, p) for ds in DATASETS for p in PROTOCOLS]
HDR = "| " + " | ".join(f"{ds.upper()} {p}" for ds, p in COLS) + " |"


def f1(x):
    return f"{x:.1f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    S = pd.read_csv(os.path.join(WORK, "variants_summary.csv"))
    A = pd.read_csv(os.path.join(WORK, "eval_all_configs.csv"))
    B = pd.read_csv(os.path.join(WORK, "best_variants.csv"))
    BS = pd.read_csv(os.path.join(WORK, "bootstrap_cnn_minus_baseline.csv"))
    CN = pd.read_csv(os.path.join(WORK, "cnn_reference.csv"))
    L = []

    # ---- Table 1: clip accuracy of every variant
    L.append("TABLE 1 (clip accuracy, %, pooled over the five test folds)\n")
    L.append("| Classifier | Distance " + HDR)
    L.append("|---|---" + "|---:" * len(COLS) + "|")
    for v in S.variant.drop_duplicates():
        for d in DISTANCES:
            g = S[(S.variant == v) & (S.distance == d)].set_index(["dataset", "protocol"])
            L.append(f"| {v} | {d} | " + " | ".join(f1(g.loc[c].clip_acc) for c in COLS) + " |")
    cn = CN.set_index(["dataset", "protocol"])
    L.append("| TDMS-CNN (mean of 3 seeds) | - | " + " | ".join(f1(cn.loc[c].clip_acc) for c in COLS) + " |")
    L.append("")

    # ---- Table 2: selected k and setting
    L.append("TABLE 2 (selected alpha, sigma and k per variant; k chosen on validation per protocol)\n")
    L.append("| Classifier | Distance | alpha | sigma | " + " | ".join(f"k {ds.upper()} {p}" for ds, p in COLS) + " |")
    L.append("|---|---|---|---" + "|---:" * len(COLS) + "|")
    for v in S.variant.drop_duplicates():
        for d in DISTANCES:
            g = S[(S.variant == v) & (S.distance == d)].set_index(["dataset", "protocol"])
            al = "/".join(f"{g.loc[(ds, 'D')].alpha:g}" for ds in DATASETS)
            si = "/".join(f"{g.loc[(ds, 'D')].sigma:g}" for ds in DATASETS)
            ks = " | ".join("-" if g.loc[c].k == 0 else str(int(g.loc[c].k)) for c in COLS)
            L.append(f"| {v} | {d} | {al} | {si} | {ks} |")
    L.append("(alpha and sigma given as HMD/CMD; '-' = no k)\n")

    # ---- Table 3: vote accuracy
    L.append("TABLE 3 (recording accuracy by majority vote over clips, %)\n")
    L.append("| Classifier | Distance " + HDR)
    L.append("|---|---" + "|---:" * len(COLS) + "|")
    for v in S.variant.drop_duplicates():
        for d in DISTANCES:
            g = S[(S.variant == v) & (S.distance == d)].set_index(["dataset", "protocol"])
            L.append(f"| {v} | {d} | " + " | ".join(f1(g.loc[c].vote_acc) for c in COLS) + " |")
    L.append("| TDMS-CNN (mean of 3 seeds) | - | " + " | ".join(f1(cn.loc[c].vote_acc_mean) for c in COLS) + " |")
    L.append("")

    # ---- Table 4: best variants and CNN differences
    L.append("TABLE 4 (best baseline per dataset and protocol; CNN minus baseline clip accuracy, "
             "recording-clustered bootstrap)\n")
    L.append("| Dataset | Protocol | Selection | Baseline | Distance | alpha | sigma | k | Val. acc. | Clip acc. | "
             "Vote acc. | CNN clip acc. | CNN vote acc. | CNN - baseline | 95% CI | p |")
    L.append("|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for ds, p in COLS:
        for sel in ("best (validation)", "best (test)", "existing"):
            if sel == "existing":
                b = S[(S.dataset == ds) & (S.protocol == p) & (S.variant == "clip 1-NN (existing)")
                      & (S.distance == "MB")].iloc[0]
            else:
                b = B[(B.dataset == ds) & (B.protocol == p) & (B.selection == sel)].iloc[0]
            bs = BS[(BS.dataset == ds) & (BS.protocol == p) & (BS.variant == b.variant)
                    & (BS.distance == b.distance)].iloc[0]
            c = cn.loc[(ds, p)]
            pv = "< 1e-4" if bs.p_boot == 0 else f"{bs.p_boot:.4f}"
            name = "existing 1-NN (MB)" if sel == "existing" else sel
            L.append(f"| {ds.upper()} | {p} | {name} | {b.variant} | {b.distance} | {b.alpha:g} | {b.sigma:g} | "
                     f"{'-' if b.k == 0 else int(b.k)} | {f1(b.val_clip_acc)} | {f1(b.clip_acc)} | {f1(b.vote_acc)} | "
                     f"{f1(c.clip_acc)} | {f1(c.vote_acc_mean)} | {bs['diff']:.1f} | "
                     f"[{bs.ci95_lo:.1f}, {bs.ci95_hi:.1f}] | {pv} |")
    L.append("(p = 0 in all 10,000 draws is printed as < 1e-4)\n")

    # ---- Table 5: alpha/sigma tuning on protocol-D validation
    L.append("TABLE 5 (protocol-D pooled validation clip accuracy, %, per surface setting; k-NN at its "
             "validation k from the specified grid)\n")
    grid = [(a, s) for a in ALPHAS for s in SIGMAS]
    L.append("| Dataset | Classifier | Distance | " + " | ".join(f"a{a:g} s{s:g}" for a, s in grid) + " |")
    L.append("|---|---|---" + "|---:" * len(grid) + "|")
    V = A[(A.refset == "val") & (A.protocol == "D")]
    for ds in DATASETS:
        for fam, lab in (("clip-kNN", "clip 1-NN"), ("clip-kNN", "clip k-NN"), ("rec-kNN", "clip-to-recording 1-NN"),
                         ("rec-kNN", "clip-to-recording k-NN"), ("clip-mean", "nearest mean of clips"),
                         ("rec-mean", "nearest mean of recordings")):
            for d in DISTANCES:
                vals = []
                for a, s in grid:
                    g = V[(V.dataset == ds) & (V.family == fam) & (V.distance == d) & (V.alpha == a) & (V.sigma == s)]
                    if "1-NN" in lab:
                        g = g[g.k == 1]
                    elif "k-NN" in lab:
                        g = g[g.k.isin(K_GRID)]
                    vals.append(f1(g.clip_acc.max()) if len(g) else "n/a")
                L.append(f"| {ds.upper()} | {lab} | {d} | " + " | ".join(vals) + " |")
    L.append("")

    # ---- Table 6: fold mean and sd of the best (validation) variant
    L.append("TABLE 6 (per-fold clip accuracy of the best (validation) baseline)\n")
    PF = pd.read_csv(os.path.join(WORK, "variants_per_fold.csv"))
    L.append("| Dataset | Protocol | Baseline | Distance | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean | sd |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds, p in COLS:
        b = B[(B.dataset == ds) & (B.protocol == p) & (B.selection == "best (validation)")].iloc[0]
        g = PF[(PF.dataset == ds) & (PF.protocol == p) & (PF.variant == b.variant)
               & (PF.distance == b.distance)].sort_values("fold")
        L.append(f"| {ds.upper()} | {p} | {b.variant} | {b.distance} | " + " | ".join(f1(x) for x in g.clip_acc)
                 + f" | {f1(g.clip_acc.mean())} | {g.clip_acc.std(ddof=1):.1f} |")
    L.append("")
    # ---- Table 7: accuracy against k at the default setting, protocol D
    from common import K_GRID_EXT
    L.append("TABLE 7 (protocol D, default setting (0.75, 2): pooled clip accuracy, %, against k; "
             "val = validation reference set, test = test reference set)\n")
    L.append("| Dataset | Classifier | Distance | Set | " + " | ".join(f"k={k}" for k in K_GRID_EXT) + " |")
    L.append("|---|---|---|---" + "|---:" * len(K_GRID_EXT) + "|")
    D0 = A[(A.protocol == "D") & (A.alpha == DEFAULT[0]) & (A.sigma == DEFAULT[1])]
    for ds in DATASETS:
        for fam, lab in (("clip-kNN", "clip k-NN"), ("rec-kNN", "clip-to-recording k-NN")):
            for d in DISTANCES:
                for r in ("val", "test"):
                    g = D0[(D0.dataset == ds) & (D0.family == fam) & (D0.distance == d) & (D0.refset == r)]
                    g = g.set_index("k").clip_acc
                    L.append(f"| {ds.upper()} | {lab} | {d} | {r} | " + " | ".join(f1(g.loc[k]) for k in K_GRID_EXT) + " |")
    L.append("")
    open(os.path.join(WORK, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    # ---- copy result files
    copies = {
        "variants_summary.csv": "summary_variants.csv",
        "variants_per_fold.csv": "per_fold_variants.csv",
        "eval_all_configs.csv": "all_configs_pooled.csv",
        "eval_per_fold.csv": "all_configs_per_fold.csv",
        "best_variants.csv": "best_variants.csv",
        "predictions_variants.csv.gz": "predictions_best_variants.csv.gz",
        "bootstrap_cnn_minus_baseline.csv": "bootstrap_cnn_minus_baseline.csv",
        "cnn_reference.csv": "cnn_reference.csv",
        "reproduction_check.txt": "reproduction_check.txt",
        "s02_timing.csv": "timing_distances.csv",
    }
    for a, b in copies.items():
        shutil.copy2(os.path.join(WORK, a), os.path.join(OUT, b))
    chk = {ds: json.load(open(os.path.join(WORK, f"s01_check_{ds}.json"))) for ds in DATASETS}
    tim = {k: json.load(open(os.path.join(WORK, f))) for k, f in (("s03", "s03_timing.json"), ("s04", "s04_timing.json"))
           if os.path.exists(os.path.join(WORK, f))}
    json.dump({"surface_checks": chk, "timing": tim, "default_setting": DEFAULT},
              open(os.path.join(OUT, "checks_and_timing.json"), "w"), indent=2)
    dst = os.path.join(OUT, "code")
    os.makedirs(dst, exist_ok=True)
    if os.path.abspath(dst) != os.path.abspath(HERE):  # the scripts may already run from results/code/
        for f in glob.glob(os.path.join(HERE, "*.py")):
            shutil.copy2(f, dst)
    print(open(os.path.join(WORK, "tables.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
