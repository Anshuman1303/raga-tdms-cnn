"""Validity checks. Writes results/checks.md and work/logs/checks.json.

Usage: python s05_checks.py
  Check 1: reads the S4 rotation-0 job summaries (mappings printed and asserted during training,
           test labels verified against folders) and re-verifies the mappings here.
  Check 2: evaluates the saved S4 rotation-0 models on images/PC/x/test (training songs of
           rotation 0 rendered through the test path) and compares with training accuracy.
  Check 3: song disjointness over every rotation of S4 and S3 (split definitions AND image files
           on disk), and SHA-256 exact duplicates across song IDs.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (IMAGES, LOGS, RES, gpu_memory_growth, parse_image_name, raga_names,
                    read_song_list, thaat_names)
from splits import get_splits, songs_in


def model_list(rows):
    return [("thaat", None, thaat_names(rows))] + \
        [("raga", t, raga_names(rows, t)) for t in thaat_names(rows)]


def job_summary(protocol, fold, model_name):
    from trainlib import job_dir
    with open(os.path.join(job_dir(protocol, fold, model_name), "summary.json")) as f:
        return json.load(f)


def check1(rows, out):
    ok = True
    out.append("## Check 1: label mapping (S4, rotation k = 0)\n")
    for kind, t, classes in model_list(rows):
        name = "thaat" if kind == "thaat" else f"raga:{t}"
        s = job_summary("S4", 0, name)
        fixed = {c: i for i, c in enumerate(classes)}
        same = s["mapping"]["train"] == s["mapping"]["val"] == s["mapping"]["test"] == fixed
        decoded = s["check1_test_labels_verified"] == s["n_test_clips"]
        ok &= same and decoded
        out.append(f"### {name}: {'PASS' if same and decoded else 'FAIL'}")
        out.append(f"- train mapping: `{s['mapping']['train']}`")
        out.append(f"- val mapping:   `{s['mapping']['val']}`")
        out.append(f"- test mapping:  `{s['mapping']['test']}`")
        out.append(f"- identical to the fixed class list: {same}")
        out.append(f"- test labels decoded to their file's folder: "
                   f"{s['check1_test_labels_verified']}/{s['n_test_clips']} verified\n")
    return ok


def check2(rows, out):
    from trainlib import evaluate_saved
    ok = True
    root = os.path.join(IMAGES, "PC", "x", "test")
    out.append("## Check 2: positive control (S4 rotation 0 training songs through the test path)\n")
    out.append("| model | training accuracy | accuracy on test-path images of training songs | "
               "difference (points) | n images | result |")
    out.append("|---|---|---|---|---|---|")
    res = []
    for kind, t, classes in model_list(rows):
        name = "thaat" if kind == "thaat" else f"raga:{t}"
        s = job_summary("S4", 0, name)
        acc, n = evaluate_saved("S4", 0, name, root if kind == "thaat" else os.path.join(root, t),
                                classes)
        diff = 100 * (acc - s["train_acc"])
        passed = abs(diff) <= 10.0
        ok &= passed
        res.append({"model": name, "train_acc": s["train_acc"], "pc_acc": acc, "n": n})
        out.append(f"| {name} | {100 * s['train_acc']:.1f} | {100 * acc:.1f} | {diff:+.1f} | {n} | "
                   f"{'PASS' if passed else 'FAIL'} |")
    out.append("")
    return ok, res


def check3(rows, out):
    ok = True
    out.append("## Check 3: disjointness and exact duplicates\n")
    lines = []
    for protocol in ("S4", "S3"):
        for k in range(5):
            sp = get_splits(rows, protocol, k)
            tr, va, te = songs_in(sp["train"]), songs_in(sp["val"]), songs_in(sp["test"])
            d_trte, d_vate = tr & te, va & te
            disk = {}
            for split in ("train", "val", "test"):
                d = os.path.join(IMAGES, protocol, f"k{k}", split)
                if os.path.isdir(d):
                    disk[split] = {parse_image_name(f)[0] for _, _, fs in os.walk(d)
                                   for f in fs if f.endswith(".png")}
            disk_ok = None
            if len(disk) == 3:
                has = lambda items: {r["song_id"] for r, c in items if c}  # noqa: E731  songs with >=1 clip
                disk_ok = not (disk["train"] & disk["test"]) and not (disk["val"] & disk["test"]) \
                    and disk["test"] == has(sp["test"]) and disk["train"] == has(sp["train"]) \
                    and disk["val"] == has(sp["val"])
            this_ok = not d_trte and not d_vate and disk_ok is not False
            ok &= this_ok
            lines.append(f"| {protocol} | {k} | {len(tr)} | {len(va)} | {len(te)} | {len(d_trte)} | "
                         f"{len(d_vate)} | {'not built yet' if disk_ok is None else disk_ok} | "
                         f"{'PASS' if this_ok else 'FAIL'} |")
    out.append("| protocol | fold | train songs | val songs | test songs | train∩test | val∩test | "
               "image files on disk match split | result |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    out += lines
    out.append("\nIn S4 the validation clips come from training songs by design, "
               "so train∩val is not empty there; only train∩test and val∩test are asserted.\n")

    by_hash = collections.defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r)
    dups = [v for v in by_hash.values() if len(v) > 1]
    out.append(f"### SHA-256 exact duplicates among the {len(rows)} sampled source files: {len(dups)} groups")
    crossing = []
    for g in dups:
        out.append("- " + ", ".join(f"{r['song_id']} ({r['thaat']}/{r['raga']}/{r['song_file']})" for r in g))
        for protocol in ("S4", "S3"):
            for k in range(5):
                sp = get_splits(rows, protocol, k)
                side = {}
                for split in ("train", "val", "test"):
                    for s in songs_in(sp[split]):
                        side[s] = split
                ss = {side[r["song_id"]] for r in g}
                if "test" in ss and len(ss) > 1:
                    crossing.append((protocol, k, [r["song_id"] for r in g]))
    out.append(f"\nDuplicate pairs on opposite sides of a train/val vs test boundary: {len(crossing)}")
    for c in crossing:
        out.append(f"- {c}")
    out.append("")
    return ok, dups, crossing


def main():
    rows = read_song_list()
    gpu_memory_growth()
    out = ["# Validity checks\n",
           "Run on rotation k = 0 of protocol S4 before rotations 1-4 and protocol S3. "
           "Generated by `code/s05_checks.py`.\n"]
    ok1 = check1(rows, out)
    ok2, res2 = check2(rows, out)
    ok3, dups, crossing = check3(rows, out)
    out.insert(2, f"**Overall: Check 1 {'PASS' if ok1 else 'FAIL'}; Check 2 {'PASS' if ok2 else 'FAIL'}; "
                  f"Check 3 {'PASS' if ok3 else 'FAIL'}; exact duplicates crossing a split: "
                  f"{len(crossing)}**\n")
    with open(os.path.join(RES, "checks.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(LOGS, "checks.json"), "w") as f:
        json.dump({"check1": ok1, "check2": ok2, "check3": ok3, "check2_detail": res2,
                   "dup_groups": len(dups), "crossing": crossing}, f, indent=1)
    print(f"check1 {ok1} check2 {ok2} check3 {ok3} dup_groups {len(dups)} crossing {len(crossing)}")
    sys.exit(0 if (ok1 and ok2 and ok3 and not crossing) else 2)


if __name__ == "__main__":
    main()
