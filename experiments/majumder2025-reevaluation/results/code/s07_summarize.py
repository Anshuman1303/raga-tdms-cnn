"""Aggregate job outputs into the deliverables and write RESULTS.md.

Reads work/logs/jobs/*/summary.json, preds_*.csv, overlap.csv and work/logs/checks.json.
Writes results/summary.csv, predictions_clips.csv, predictions_songs.csv, overlap_O.csv,
confusion_thaat_S4.csv, confusion_thaat_S3.csv, environment.txt, RESULTS.md.
Every number in RESULTS.md is computed here from those files, except the paper's values
(code/paper_values.py), which are labelled as such.
"""
import csv
import glob
import json
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import AUDIO_SRC, CFG, IMAGES, LOGS, MODELS, RES, read_song_list, thaat_names, \
    raga_names
from paper_values import PAPER_RAGA_ACC, PAPER_THAAT_ACC

FOLDS = range(5)
SUMMARY_COLS = ["protocol", "fold", "model", "train_acc", "val_acc", "test_clip_acc", "test_macro_f1",
                "test_bal_acc", "test_song_acc", "stop_epoch", "n_classes"]


def load_jobs():
    jobs = {}
    for f in sorted(glob.glob(os.path.join(LOGS, "jobs", "*", "summary.json"))):
        s = json.load(open(f))
        s["_dir"] = os.path.dirname(f)
        jobs[(s["protocol"], str(s["fold"]), s["model"])] = s
    return jobs


def concat(jobs, fname, out, order=("O", "S4", "S3", "AR")):
    header, rows = None, []
    for p in order:
        for key in sorted(k for k in jobs if k[0] == p):
            path = os.path.join(jobs[key]["_dir"], fname)
            if not os.path.exists(path):
                continue
            with open(path, newline="", encoding="utf-8") as f:
                r = list(csv.reader(f))
            header = header or r[0]
            rows += r[1:]
    if header:
        with open(os.path.join(RES, out), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    return rows


def pct(x):
    return f"{100 * x:.1f}"


def msd(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return "n/a" if not vals else pct(vals[0])
    return f"{100 * np.mean(vals):.1f} ± {100 * np.std(vals, ddof=1):.1f}"


def get(jobs, p, k, m, field):
    s = jobs.get((p, str(k), m))
    return None if s is None else s[field]


def confusion(protocol, thaats):
    idx = {t: i for i, t in enumerate(thaats)}
    cm = np.zeros((len(thaats), len(thaats)), int)
    path = os.path.join(RES, "predictions_clips.csv")
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["protocol"] == protocol and r["model"] == "thaat":
                cm[idx[r["true"]], idx[r["pred"]]] += 1
    with open(os.path.join(RES, f"confusion_thaat_{protocol}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true \\ pred"] + thaats)
        for t in thaats:
            w.writerow([t] + cm[idx[t]].tolist())
    return cm


def environment():
    import tensorflow as tf
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    if not freeze.strip():  # uv-created env has no pip; uv may not be on PATH in run.sh
        import shutil
        uv = shutil.which("uv") or os.path.expanduser("~/.local/bin/uv")
        try:
            freeze = subprocess.run([uv, "pip", "freeze", "--python", sys.executable],
                                    capture_output=True, text=True).stdout
        except FileNotFoundError:
            freeze = "(pip freeze unavailable: neither pip nor uv found)\n"
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    cpu = subprocess.run(["bash", "-c", "lscpu | grep 'Model name' | sed 's/.*: *//'"],
                         capture_output=True, text=True).stdout.strip()
    info = {"python": platform.python_version(), "tensorflow": tf.__version__,
            "keras": __import__("keras").__version__, "gpu": gpu, "cpu": cpu,
            "os": platform.platform(), "ffmpeg": ffmpeg}
    with open(os.path.join(RES, "environment.txt"), "w") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")
        f.write("\n# pip freeze\n" + freeze)
    return info


def main():
    rows = read_song_list()
    thaats = thaat_names(rows)
    jobs = load_jobs()

    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLS)
        for p in ("O", "S4", "S3", "AR"):
            for key in sorted(k for k in jobs if k[0] == p):
                s = jobs[key]
                w.writerow([s[c] for c in SUMMARY_COLS])
    concat(jobs, "preds_clips.csv", "predictions_clips.csv")
    concat(jobs, "preds_songs.csv", "predictions_songs.csv")
    concat(jobs, "overlap.csv", "overlap_O.csv", order=("O",))
    for p in ("S4", "S3"):
        if any(k[0] == p for k in jobs):
            confusion(p, thaats)
    env = environment()
    checks = json.load(open(os.path.join(LOGS, "checks.json"))) if os.path.exists(
        os.path.join(LOGS, "checks.json")) else None
    artist_md = open(os.path.join(RES, "trf_artist_check.md"), encoding="utf-8").read() \
        if os.path.exists(os.path.join(RES, "trf_artist_check.md")) else ""

    O = jobs.get(("O", "x", "thaat"))
    gate = O is not None and O["test_clip_acc"] >= 0.95
    out = ["# RESULTS: Majumder & Bhattacharya (2025) re-evaluated with song-disjoint splits\n",
           "All numbers below are read from files in `results/` by `code/s07_summarize.py`, except values "
           "labelled **paper**, which are copied from the paper's Tables 3 and 4. Accuracies in %.\n"]

    # 1. Setup
    n_clips = sum(r["n_clips"] for r in rows)
    out += ["## 1. Setup\n",
            f"- Data: TRF, Kaggle `suryamajumder/thaat-and-raga-forest-trf-dataset`; sampled songs in "
            f"`work/audio_src`. "
            f"{len(rows)} songs (5 per raga, {len({(r['thaat'], r['raga']) for r in rows})} ragas, "
            f"{len(thaats)} thaats), {n_clips} clips of 30 s. Songs with fewer than 5 full clips: "
            f"{sum(r['n_clips'] < 5 for r in rows)}.",
            "- Authors' notebook: **found**: https://github.com/SuryaMajumder/Thaat_and_Raga_Identification "
            "(`Thaat_and_Raga_Identification.ipynb`, commit ad2dcbf). Its settings were used where available "
            "(see `DEVIATIONS.md`).",
            f"- Hardware: {env['gpu']}; CPU {env['cpu']}; WSL2 ({env['os']}).",
            f"- Seeds: {CFG['seed']} (Python, NumPy, TensorFlow via `tf.keras.utils.set_random_seed`) before every "
            "model; fp32.",
            f"- Versions: Python {env['python']}, TensorFlow {env['tensorflow']}, Keras {env['keras']}, "
            f"{env['ffmpeg']} (full list in `environment.txt`).",
            f"- Images, models and logs (not in `results/`): `{IMAGES}`, `{MODELS}`, `{LOGS}`.\n"]

    # 2. Gate
    out.append("## 2. Reproduction gate (protocol O, thaat model)\n")
    if O is None:
        out.append("Protocol O was not run.\n")
    else:
        out += [f"- O thaat test clip accuracy: **{pct(O['test_clip_acc'])}** "
                f"(paper: {100 * PAPER_THAAT_ACC:.2f}). Threshold 95.0 → **{'PASS' if gate else 'FAIL'}**.",
                f"- O test images that appeared in training at least once (any training epoch): "
                f"**{O['pct_test_images_seen_in_training']:.1f}%** "
                f"({O['take_batches'][2]} test batches of {CFG['batch_size']} from {O['n_images']} images; "
                f"per-image list in `overlap_O.csv`)."]
        rg = [jobs[("O", "x", f"raga:{t}")]["pct_test_images_seen_in_training"] for t in thaats
              if ("O", "x", f"raga:{t}") in jobs]
        if rg:
            out.append(f"- Raga models under O: test images seen in training, range "
                       f"{min(rg):.1f}–{max(rg):.1f}% over the 10 thaats.")
        out.append("")

    # 3. Checks
    out.append("## 3. Validity checks (checks 1-2 on S4 rotation 0; check 3 on all S4 and S3 rotations; details in `checks.md`)\n")
    if checks is None:
        out.append("Checks were not run.\n")
    else:
        f = lambda b: "PASS" if b else "FAIL"  # noqa: E731
        out += [f"- Check 1 (label mapping): **{f(checks['check1'])}**",
                f"- Check 2 (positive control): **{f(checks['check2'])}**",
                f"- Check 3 (disjointness; exact duplicates): **{f(checks['check3'])}**; "
                f"{checks['dup_groups']} exact-duplicate group(s) among the sampled files, "
                f"{len(checks['crossing'])} crossing a split.",
                "- Bugs found and fixed: see `DEVIATIONS.md` section F.\n"]

    # 4. Table 1
    out += ["## 4. Table 1: Thaat accuracy (%)\n",
            "| Row | Train | Val | Test clip | Test macro-F1 | Test song | Chance |",
            "|---|---|---|---|---|---|---|",
            f"| Paper (reported, Table 3) | – | – | {100 * PAPER_THAAT_ACC:.2f} | – | – | 10.0 |"]
    if O:
        out.append(f"| O | {pct(O['train_acc'])} | {pct(O['val_acc'])} | {pct(O['test_clip_acc'])} | "
                   f"{pct(O['test_macro_f1'])} | {pct(O['test_song_acc'])} | {100 / O['n_classes']:.1f} |")
    for p in ("S4", "S3"):
        if all((p, str(k), "thaat") in jobs for k in FOLDS):
            v = lambda fld: msd([get(jobs, p, k, "thaat", fld) for k in FOLDS])  # noqa: E731
            out.append(f"| {p} (mean ± sd, 5 folds) | {v('train_acc')} | {v('val_acc')} | "
                       f"{v('test_clip_acc')} | {v('test_macro_f1')} | {v('test_song_acc')} | "
                       f"{100 / len(thaats):.1f} |")
        else:
            out.append(f"| {p} | not run (all 5 folds required) | | | | | |")
    out.append("\nS3 trains on 3 songs per raga and S4 on 4 (S4's validation clips come from its training "
               "songs), so S3 has less training data by design. Pooled thaat confusion matrices: "
               "`confusion_thaat_S4.csv`, `confusion_thaat_S3.csv`.\n")

    # 5. Table 2
    out += ["## 5. Table 2: Raga accuracy (%) per thaat (test clip accuracy)\n",
            "| Thaat | Paper (reported, Table 4) | O test | S4 test (mean ± sd) | S3 test (mean ± sd) | "
            "Ragas (chance %) |",
            "|---|---|---|---|---|---|"]
    for t in thaats:
        m = f"raga:{t}"
        o = get(jobs, "O", "x", m, "test_clip_acc")
        s4 = [get(jobs, "S4", k, m, "test_clip_acc") for k in FOLDS]
        s3 = [get(jobs, "S3", k, m, "test_clip_acc") for k in FOLDS]
        n = len(raga_names(rows, t))
        out.append(f"| {t} | {100 * PAPER_RAGA_ACC[t]:.2f} | {pct(o) if o is not None else 'n/a'} | "
                   f"{msd(s4)} | {msd(s3)} | {n} ({100 / n:.1f}) |")
    o_all = [get(jobs, "O", "x", f"raga:{t}", "test_clip_acc") for t in thaats]
    fold_means = {p: [np.mean([get(jobs, p, k, f"raga:{t}", "test_clip_acc") for t in thaats])
                      if all(get(jobs, p, k, f"raga:{t}", "test_clip_acc") is not None for t in thaats)
                      else None for k in FOLDS] for p in ("S4", "S3")}
    chance_mean = np.mean([100 / len(raga_names(rows, t)) for t in thaats])
    out.append(f"| **Mean** | {100 * np.mean(list(PAPER_RAGA_ACC.values())):.2f} | "
               f"{pct(np.mean(o_all)) if None not in o_all else 'n/a'} | {msd(fold_means['S4'])} | "
               f"{msd(fold_means['S3'])} | mean chance {chance_mean:.1f} |")
    out.append("\nMean row: paper and O are plain means over the 10 thaats; for S4/S3, the mean over thaats is "
               "taken per fold, then mean ± sd over the 5 folds.\n")

    # 6. Table 3
    out += ["## 6. Table 3: Per-fold thaat test clip accuracy (%)\n",
            "| Protocol | k=0 | k=1 | k=2 | k=3 | k=4 |", "|---|---|---|---|---|---|"]
    for p in ("S4", "S3"):
        vals = [get(jobs, p, k, "thaat", "test_clip_acc") for k in FOLDS]
        out.append(f"| {p} | " + " | ".join(pct(v) if v is not None else "not run" for v in vals) + " |")
    out.append("")

    # 7. Artist
    concl = artist_md.split("## Conclusion", 1)[-1].strip() if artist_md else "Artist check not run."
    out += ["## 7. Artist metadata\n", concl, "Details: `trf_artist_check.md`.\n"]

    # 8. Notes (factual only)
    out.append("## 8. Notes\n")
    notes = []
    if checks is not None:
        notes.append("S4 and S3 are song-disjoint. Each TRF file is one recording, so they are also "
                     "recording-disjoint. Exact duplicates were checked by SHA-256 (" f"{checks['dup_groups']} "
                     f"group(s), {len(checks['crossing'])} crossing a split); near-duplicate recordings (e.g. the "
                     "same performance re-encoded as a different file) cannot be detected by this check.")
    s4v = [get(jobs, "S4", k, "thaat", "val_acc") for k in FOLDS]
    s4t = [get(jobs, "S4", k, "thaat", "test_clip_acc") for k in FOLDS]
    if None not in s4v + s4t:
        notes.append(f"S4 thaat validation accuracy {msd(s4v)} vs test clip accuracy {msd(s4t)}: S4 "
                     "validation clips are clips of the training songs, test clips are of held-out songs.")
    by = {}
    for r in rows:
        by.setdefault((r["raga"], int(r["song_index"])), 0)
        by[(r["raga"], int(r["song_index"]))] += r["n_clips"]
    empty = sorted({(ra, k) for (ra, k), n in by.items() if n == 0})
    if empty:
        notes.append("Ragas with no test clips in a fold (all songs of that song_index shorter than 30 s; same "
                     "folds in S4 and S3): " + "; ".join(f"{ra} in fold {k}" for ra, k in empty) +
                     ". Those ragas still count as classes in the model.")
    stops = [s["stop_epoch"] for (p, k, m), s in jobs.items() if p in ("S4", "S3")]
    if stops:
        notes.append(f"Restored (best) epoch over all {len(stops)} S4/S3 models: {min(stops)}-{max(stops)} "
                     f"(median {int(np.median(stops))}), with a maximum of {CFG['max_epochs']} epochs (notebook); "
                     "the paper's Table 1 lists 20 epochs (**paper**).")
    s3 = [jobs.get(("S3", str(k), "thaat")) for k in FOLDS]
    if None not in s3:
        notes.append("S3 thaat model per fold (k=0..4): restored epoch " + ", ".join(str(j["stop_epoch"]) for j in s3)
                     + "; train accuracy " + ", ".join(pct(j["train_acc"]) for j in s3) + "; val accuracy "
                     + ", ".join(pct(j["val_acc"]) for j in s3) + ". S3 validation clips are of a held-out song.")
    out += [f"- {n}" for n in notes[:5]] or ["- (none)"]
    with open(os.path.join(RES, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
