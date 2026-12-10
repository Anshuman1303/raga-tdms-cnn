"""Check the CompMusic index against the TDMS fold files and locate every
recording's .pitchSilIntrpPP and .tonicFine with 01_extract_features.build_tasks_compmusic
(the Experiment 1 code path). Reads no pitch data.

Usage: python check_data.py --data-home ~/mir_datasets/compmusic_raga --exp1-code <dir> --folds-dir <dir>
"""
import argparse
import csv
import importlib.util
import json
import os
import sys


def load_exp1(code_dir):
    spec = importlib.util.spec_from_file_location("exp1_extract", os.path.join(code_dir, "01_extract_features.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-home", required=True)
    ap.add_argument("--exp1-code", required=True)
    ap.add_argument("--folds-dir", required=True)
    args = ap.parse_args()
    ex = load_exp1(args.exp1_code)
    ok = True
    for trad, fname in (("hindustani", "folds_hmd.csv"), ("carnatic", "folds_cmd.csv")):
        info = os.path.join(args.data_home, "RagaDataset", trad.capitalize(), "_info_", "path_mbid_ragaid.json")
        with open(info, encoding="utf-8") as f:
            index = {r["mbid"]: r for r in json.load(f).values()}
        with open(os.path.join(args.folds_dir, fname), encoding="utf-8") as f:
            folds = list(csv.DictReader(f))
        fold_mbids = {r["mbid"] for r in folds}
        tasks, missing = ex.build_tasks_compmusic(args.data_home, trad, "pitch", "dataset")
        # same lookup 01 uses (it sanitises ':' etc. in archive paths on Windows)
        tonic_fine = sum(ex.resolve(args.data_home, index[t["mbid"]]["path"].replace("/audio/", "/features/", 1),
                                    ".tonicFine") is not None for t in tasks)
        raga_mismatch = [r["mbid"] for r in folds if r["mbid"] in index and index[r["mbid"]]["ragaid"] != r["raga_id"]]
        task_mbids = {t["mbid"] for t in tasks}
        print(f"{trad}: index {len(index)}, fold file {len(folds)} rows / {len(fold_mbids)} unique, "
              f"fold-not-in-index {len(fold_mbids - set(index))}, index-not-in-fold {len(set(index) - fold_mbids)}, "
              f"raga mismatches {len(raga_mismatch)}")
        print(f"  located: {len(tasks)} with pitch+tonic, {len(missing)} missing {missing[:5]}, "
              f"{tonic_fine} via .tonicFine, fold recordings without files {len(fold_mbids - task_mbids)}")
        ok &= (fold_mbids == set(index) == task_mbids and len(folds) == len(fold_mbids)
               and not raga_mismatch and tonic_fine == len(tasks))
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
