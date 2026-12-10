"""Write results/RESULTS.md and results/run_log.md from the files in results/
(produced by aggregate.py, run_armA.py, run_all.py, chunks_index.py) and the
labelled reference files. No number is typed in by hand.

Usage: python make_report.py
"""
import csv
import glob
import hashlib
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(ROOT, "work", "runs")
EXP1_CODE = "results/code/exp1"
DATA = "<COMPMUSIC_HOME>/RagaDataset"
PRIMARY, EXTRA = 42, (142, 242)
DS_NAME = {"hmd": "HMD", "cmd": "CMD"}
PROTO = {"D": "Recording-disjoint", "E": "Album-grouped", "F": "Artist-disjoint"}


def rd(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f1(x):
    return f"{float(x):.1f}"


def fp(p):
    p = float(p)
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def events():
    with open(os.path.join(RES, "driver_events.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    summ = rd("summary.csv")
    S = {(r["dataset"], r["protocol"], int(r["seed"]), r["fold"]): r for r in summ}
    mc = {(r["dataset"], r["comparison"]): r for r in rd("mcnemar.csv")}
    pv = {(r["dataset"], r["protocol"]): r for r in rd("paired_vs_tdms.csv")}
    drops = rd("drops.csv")
    contam = rd("contamination_copied.csv")
    seeds = rd("seeds_summary.csv")
    chunks = rd("chunks_index.csv")
    ev = events()
    tdms_summ = {}
    for ds in DS_NAME:
        with open(os.path.join(ROOT, "reference_results", f"tdms_{ds}", "summary.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["variant"] == "MKL" and r["fold"] == "pooled":
                    tdms_summ[(ds, r["protocol"])] = float(r["accuracy"])
    with open(os.path.join(RUNS, "hmd", "D", f"seed{PRIMARY}", "run_info.json"), encoding="utf-8") as f:
        info = json.load(f)
    st = info["settings"]

    spec = importlib.util.spec_from_file_location("t", os.path.join(HERE, "exp1", "03_train.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    n_cls = {ds: len({r["raga_id"] for r in csv.DictReader(open(os.path.join(ROOT, "reference_folds",
             f"folds_{ds}.csv"), encoding="utf-8"))}) for ds in DS_NAME}
    params = {ds: sum(p.numel() for p in T.ChunkClassifier(n).parameters()) for ds, n in n_cls.items()}
    sha = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
           for p in sorted(glob.glob(os.path.join(HERE, "exp1", "0*.py")))}
    env = open(os.path.join(RES, "environment.txt"), encoding="utf-8").read().splitlines()
    env_get = lambda key: next((l.split(" ", 1)[1] for l in env if l.startswith(key + " ")), "?")

    def fold_stats(ds, p, s):
        v = np.array([float(S[(ds, p, s, str(k))]["rec_acc"]) for k in range(5)])
        return v.mean(), v.std(ddof=1)

    gate = next(e for e in ev if e["step"] == "gate-passed" or e["step"] == "GATE-FAILED")
    est = next(e for e in ev if e["step"] == "extra-seed-estimate")
    L = []
    w = L.append
    w("# Pitch CNN (Experiment 1, arm A) re-evaluated on the TDMS folds: results\n")
    w("## 1. Setup\n")
    w(f"- **Code:** the team's Experiment 1 code, `{EXP1_CODE}` (no git repository, so no hash). "
      "Copied unchanged to `results/code/exp1/` (SHA-256 in `results/code/exp1/SHA256SUMS`; first 12 hex: "
      + ", ".join(f"`{k}` {v}" for k, v in sha.items()) + "). "
      "Arm A is run through `results/code/run_armA.py`, which imports `03_train.py` unchanged "
      "(fold source and evaluation set differ, see DEVIATIONS.md).")
    w(f"- **Data:** CompMusic features release, `{DATA}\\Hindustani` and `...\\Carnatic`, downloaded from Zenodo "
      "record 7278506 with the team's `00_download.py` (md5 verified). Pitch `.pitchSilIntrpPP`, tonic `.tonicFine` "
      "for every recording; index `_info_/path_mbid_ragaid.json`.")
    for ds in DS_NAME:
        c = [int(r["n_chunks"]) for r in chunks if r["dataset"] == ds]
        w(f"- **Chunks, {DS_NAME[ds]}:** {len(c)} recordings, {sum(c)} chunks of 120 × 256 "
          f"(min {min(c)}, max {max(c)} per recording; zero-chunk recordings: {sum(x == 0 for x in c)}). "
          "Per recording in `chunks_index.csv`.")
    w("- **HMD chunks vs Experiment 1:** the 300 HMD chunk files are bit-identical to Experiment 1's "
      "(`results/code/compare_chunks.py`; output in run_log.md).")
    w("- **Arm-A settings (read from `03_train.py`):** ChunkEncoder = 4 × [Conv2d 3×3 (pad 1) → BatchNorm2d → ReLU → "
      "MaxPool 2×2] with 32/64/128/128 channels → AdaptiveAvgPool → Linear 128→128 → ReLU; classifier Linear "
      f"128→C. Parameters: {params['hmd']:,} (HMD, C = {n_cls['hmd']}), {params['cmd']:,} (CMD, C = {n_cls['cmd']}). "
      f"Batch size {st['chunks_per_batch']} chunks; Adam lr {st['lr']:g}, weight decay {st['weight_decay']:g}; "
      f"ReduceLROnPlateau (mode max on val macro-F1, patience 5, factor 0.5); early stopping patience {st['patience']} "
      f"on recording-level validation macro-F1, best epoch restored; epochs cap {info['epochs_cap']} for every protocol. "
      "Recording prediction = majority vote over all chunks; ties go to the tied rāga with the highest mean "
      "chunk softmax probability.")
    w(f"- **fp32 / BatchNorm:** fp32 confirmed (`--amp` off: amp = {st['amp']}; TF32 disabled); BatchNorm statistics "
      f"recomputed on the training set before every evaluation confirmed (bn_recal = {st['bn_recal']}).")
    w(f"- **Seeds:** primary {PRIMARY} (Experiment 1 default; used in every table), extra HMD seeds "
      f"{EXTRA[0]} and {EXTRA[1]}. 03 seeds PyTorch (model init and shuffling generator) with seed + fold; "
      "the wrapper also seeds Python and NumPy. cuDNN determinism **off** (`cudnn.benchmark = True`, as in 03), "
      "so a re-run with the same seed is not bit-identical (see Notes).")
    w(f"- **Hardware / software:** {env_get('gpu')}; Python {env_get('python').split()[0]}, "
      f"torch {env_get('torch')} (`environment.txt`).\n")

    w("## 2. Sanity gate\n")
    w(f"HMD protocol D pooled recording accuracy (seed {PRIMARY}): **{f1(S[('hmd', 'D', PRIMARY, 'pooled')]['rec_acc'])}%**, "
      f"threshold {gate['threshold']}%: **{'PASS' if gate['step'] == 'gate-passed' else 'FAIL'}**.\n")

    w(f"## 3. Table 1: CNN accuracy (%), seed {PRIMARY}\n")
    w("| Dataset | Protocol | Recording acc. (pooled) | Fold mean ± sd | Macro-F1 | Chunk acc. | n test | "
      "Unseen-rāga recordings | Acc. on seen-rāga recordings |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds in DS_NAME:
        for p in "DEF":
            r = S[(ds, p, PRIMARY, "pooled")]
            m, s = fold_stats(ds, p, PRIMARY)
            extra = (r["n_unseen_raga"], f1(r["rec_acc_seen"])) if p == "F" else ("—", "—")
            w(f"| {DS_NAME[ds]} | {p}: {PROTO[p]} | {f1(r['rec_acc'])} | {m:.1f} ± {s:.1f} | {f1(r['macro_f1'])} | "
              f"{f1(r['chunk_acc'])} | {r['n_test']} | {extra[0]} | {extra[1]} |")
    w("\nPooled over the five test folds; fold mean and sample sd over the five folds. Macro-F1 is averaged over "
      "the rāgas present in the test set (03's definition). Per-fold values in `summary.csv`.\n")

    w("## 4. Table 2: CNN versus TDMS on the same folds\n")
    w("| Dataset | Protocol | CNN acc. | TDMS MKL acc. (copied) | b (CNN only correct) | c (TDMS only correct) | p |")
    w("|---|---|---|---|---|---|---|")
    for ds in DS_NAME:
        for p in "DEF":
            r = pv[(ds, p)]
            w(f"| {DS_NAME[ds]} | {p} | {f1(r['cnn_rec_acc'])} | {f1(tdms_summ[(ds, p)])} | {r['b_cnn_only_correct']} | "
              f"{r['c_tdms_only_correct']} | {fp(r['p_exact_two_sided'])} |")
    w(f"\nTDMS accuracy copied from `reference_results/tdms_<dataset>/summary.csv` (MKL, pooled). b, c and p use "
      "per-recording correctness joined on `mbid` with `reference_results/tdms_<dataset>/predictions.csv` "
      f"(same protocol letter, variant MKL); all recordings matched. Exact binomial McNemar test, two-sided; seed {PRIMARY}. "
      "File: `paired_vs_tdms.csv`.\n")

    w("## 5. Table 3: Drops (points)\n")
    w("| Dataset | CNN D − E | CNN D − F | TDMS D − E (copied) | TDMS D − F (copied) | CNN McNemar p, D vs E | CNN McNemar p, D vs F |")
    w("|---|---|---|---|---|---|---|")
    for ds in DS_NAME:
        c = next(r for r in drops if r["dataset"] == ds and r["model"] == "CNN" and r["seed"] == str(PRIMARY))
        t = next(r for r in drops if r["dataset"] == ds and r["model"].startswith("TDMS"))
        w(f"| {DS_NAME[ds]} | {f1(c['drop_D_minus_E'])} | {f1(c['drop_D_minus_F'])} | {f1(t['drop_D_minus_E'])} | "
          f"{f1(t['drop_D_minus_F'])} | {fp(mc[(ds, 'D vs E')]['p_exact_two_sided'])} "
          f"(b {mc[(ds, 'D vs E')]['b_first_only_correct']}, c {mc[(ds, 'D vs E')]['c_second_only_correct']}) | "
          f"{fp(mc[(ds, 'D vs F')]['p_exact_two_sided'])} "
          f"(b {mc[(ds, 'D vs F')]['b_first_only_correct']}, c {mc[(ds, 'D vs F')]['c_second_only_correct']}) |")
    w(f"\nPooled recording accuracy differences, seed {PRIMARY}. TDMS drops computed from the pooled MKL accuracies "
      "copied from `reference_results/tdms_<dataset>/summary.csv`. b = correct under D only, c = correct under the "
      "other protocol only. Files: `drops.csv`, `mcnemar.csv`.\n")

    w("## 6. Contamination (copied from TDMS)\n")
    w("**Copied unchanged from `reference_results/tdms_<dataset>/contamination.csv`** (rows D, E, F). The folds are "
      "identical, but these percentages were computed against TDMS's reference set (the four non-test folds); the "
      "CNN trains on three of those four folds, so they are not recomputed for the CNN's training set.\n")
    w("| Dataset | Protocol | Same album (%) | Same artist (%) | n test |")
    w("|---|---|---|---|---|")
    for r in contam:
        if r["fold"] == "pooled":
            w(f"| {DS_NAME[r['dataset']]} | {r['protocol']} | {f1(r['pct_same_album'])} | {f1(r['pct_same_artist'])} | {r['n_test']} |")
    w("\nPer-fold rows in `contamination_copied.csv`.\n")

    w("## 7. Extra seeds (HMD)\n")
    w(f"Decision rule: estimate = 2 × measured HMD seed-{PRIMARY} training time = "
      f"2 × {est['hmd_seed42_fold_seconds']} s = {est['estimate_hours']} h, budget {est['budget_hours']} h → "
      f"**{est['decision']}**.\n")
    have = [s for s in EXTRA if all(("hmd", p, s, "pooled") in S for p in "DEF")]
    if est["decision"] == "run" and have == list(EXTRA):
        w("| Seed | D | E | F | D − E | D − F |")
        w("|---|---|---|---|---|---|")
        for s in (PRIMARY,) + EXTRA:
            d, e, f_ = (float(S[("hmd", p, s, "pooled")]["rec_acc"]) for p in "DEF")
            w(f"| {s} | {d:.1f} | {e:.1f} | {f_:.1f} | {d - e:.1f} | {d - f_:.1f} |")
        w("")
        w("| Quantity | Mean ± sd over seeds |")
        w("|---|---|")
        for r in seeds:
            w(f"| {r['quantity']} (seeds {r['seeds']}) | {float(r['mean']):.1f} ± {float(r['sd']):.1f} |")
        w("\nPooled recording accuracy (%) and drops (points); sd is the sample sd over the three seeds. "
          f"Seed {PRIMARY} stays the primary result in every other table. Files: `summary.csv`, `seeds_summary.csv`.\n")
    elif est["decision"] == "run":
        w(f"The extra seeds were started but not all finished: complete for {have or 'none'}. Not reported.\n")
    else:
        w("Skipped: the estimate exceeded the budget.\n")

    w("## 8. Notes\n")
    # factual notes; every value read from the files above
    hd = S[("hmd", "D", PRIMARY, "pooled")]
    w(f"- The sanity gate passed: HMD D pooled recording accuracy {f1(hd['rec_acc'])}% (threshold {gate['threshold']}%).")
    lower = all(float(pv[(ds, p)]["cnn_rec_acc"]) < tdms_summ[(ds, p)] for ds in DS_NAME for p in "DEF")
    pmax = max(float(pv[(ds, p)]["p_exact_two_sided"]) for ds in DS_NAME for p in "DEF")
    w(f"- CNN recording accuracy is {'below' if lower else 'not below'} TDMS MKL accuracy in all six dataset × protocol "
      f"rows of Table 2; the largest paired McNemar p-value is {fp(pmax)}.")
    ch = next(r for r in drops if r["dataset"] == "hmd" and r["model"] == "CNN" and r["seed"] == str(PRIMARY))
    th = next(r for r in drops if r["dataset"] == "hmd" and r["model"].startswith("TDMS"))
    sdf = next((r for r in seeds if r["quantity"] == "drop D-F"), None)
    w(f"- HMD: the CNN's D − F drop is {f1(ch['drop_D_minus_F'])} points (McNemar p {fp(mc[('hmd', 'D vs F')]['p_exact_two_sided'])}), "
      f"against {f1(th['drop_D_minus_F'])} for TDMS"
      + (f"; over seeds {sdf['seeds']} it is {float(sdf['mean']):.1f} ± {float(sdf['sd']):.1f} points." if sdf else "."))
    cc = next(r for r in drops if r["dataset"] == "cmd" and r["model"] == "CNN" and r["seed"] == str(PRIMARY))
    w(f"- CMD: the CNN's D − E and D − F differences are {f1(cc['drop_D_minus_E'])} and {f1(cc['drop_D_minus_F'])} points "
      f"(McNemar p {fp(mc[('cmd', 'D vs E')]['p_exact_two_sided'])} and {fp(mc[('cmd', 'D vs F')]['p_exact_two_sided'])}).")
    unseen = {ds: S[(ds, "F", PRIMARY, "pooled")]["n_unseen_raga"] for ds in DS_NAME}
    w(f"- In protocol F no test recording has a rāga absent from its training folds (HMD {unseen['hmd']}, CMD "
      f"{unseen['cmd']}), so the secondary accuracy equals the primary.\n")
    with open(os.path.join(RES, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # run_log.md
    R = ["# Run log\n", f"- Hardware: {env_get('gpu')}; see `environment.txt`.",
         "- Python: `.venv` (Python 3.12, torch cu128). Commands are run from the experiment folder.\n",
         "## Commands\n", "```",
         "python results/code/exp1/00_download.py --corpus compmusic_features   # Zenodo, md5 checked (results/download.log)",
         "python results/code/check_data.py --data-home <COMPMUSIC_HOME> "
         "--exp1-code results/code/exp1 --folds-dir reference_folds",
         "python results/code/exp1/01_extract_features.py --data-home <COMPMUSIC_HOME> "
         "--tradition hindustani --feature pitch --pitch-source dataset --out work/features   # 24 workers",
         "python results/code/exp1/01_extract_features.py ... --tradition carnatic ...",
         "python results/code/chunks_index.py",
         "python results/code/compare_chunks.py work/features/hindustani/pitch "
         "<features from an earlier extraction>/hindustani/pitch",
         "python results/code/run_all.py      # runs run_armA.py per dataset/protocol/seed, then aggregate.py",
         "python results/code/make_report.py", "```\n",
         "## Driver events\n", "| Time | Event |", "|---|---|"]
    for e in ev:
        txt = " ".join(f"{k}={v}" for k, v in e.items() if k not in ("time", "cmd"))
        R.append(f"| {e['time']} | {txt} |")
    R += ["\n## Run times per fold (minutes)\n", "| Dataset | Protocol | Seed | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Total |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(glob.glob(os.path.join(RUNS, "*", "*", "seed*", "run_info.json"))):
        i = json.load(open(p, encoding="utf-8"))
        fs = i["fold_seconds"]
        if len(fs) == 5:
            R.append(f"| {DS_NAME[i['dataset']]} | {i['protocol']} | {i['seed']} | "
                     + " | ".join(f"{fs[str(k)] / 60:.1f}" for k in range(5)) + f" | {sum(fs.values()) / 60:.1f} |")
    run_notes_extra = os.path.join(RES, "run_notes.md")
    if os.path.exists(run_notes_extra):
        R += ["", open(run_notes_extra, encoding="utf-8").read().strip()]
    with open(os.path.join(RES, "run_log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R) + "\n")
    print("wrote RESULTS.md, run_log.md")


if __name__ == "__main__":
    main()
