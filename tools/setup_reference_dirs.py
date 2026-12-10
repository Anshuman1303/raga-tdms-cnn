"""Create the reference_code/, reference_folds/ and reference_results/ folders that the later
experiments read, by copying files from the earlier experiments in this repository.

Each experiment's code expects these folders next to its results/ folder:
  experiments/<name>/reference_code/..., reference_folds/..., reference_results/...
They are not stored in the repository because they duplicate files that are already here.

Run once from the repository root, before running the pitch-CNN, clip-leakage or TRF-control code:
  python tools/setup_reference_dirs.py
"""
import os
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXP = os.path.join(ROOT, "experiments")
TDMS_HMD = os.path.join(EXP, "tdms2016-reevaluation", "results")
TDMS_CMD = os.path.join(EXP, "tdms2016-carnatic-reevaluation", "results")
CNN = os.path.join(EXP, "pitch-cnn-reevaluation", "results")
MAJ = os.path.join(EXP, "majumder2025-reevaluation", "results")

# (target experiment, target folder inside it, source folder, files or None for the whole folder)
PLAN = [
    # pitch CNN: TDMS folds and TDMS results for the paired comparison
    ("pitch-cnn-reevaluation", "reference_folds", TDMS_HMD, ["folds_hmd.csv"]),
    ("pitch-cnn-reevaluation", "reference_folds", TDMS_CMD, ["folds_cmd.csv"]),
    ("pitch-cnn-reevaluation", "reference_results/tdms_hmd", TDMS_HMD, ["contamination.csv", "predictions.csv", "RESULTS.md", "summary.csv"]),
    ("pitch-cnn-reevaluation", "reference_results/tdms_cmd", TDMS_CMD, ["contamination.csv", "predictions.csv", "RESULTS.md", "summary.csv"]),
    # clip leakage: TDMS and CNN code, TDMS folds, CNN chunk index and predictions
    ("clip-leakage-compmusic", "reference_code/tdms_hmd", os.path.join(TDMS_HMD, "code"), None),
    ("clip-leakage-compmusic", "reference_code/tdms_cmd", os.path.join(TDMS_CMD, "code"), None),
    ("clip-leakage-compmusic", "reference_code/cnn", os.path.join(CNN, "code"), None),
    ("clip-leakage-compmusic", "reference_folds", TDMS_HMD, ["folds_hmd.csv"]),
    ("clip-leakage-compmusic", "reference_folds", TDMS_CMD, ["folds_cmd.csv"]),
    ("clip-leakage-compmusic", "reference_results/cnn", CNN, ["chunks_index.csv", "predictions_chunks.csv", "predictions_recordings.csv", "RESULTS.md", "summary.csv"]),
    ("clip-leakage-compmusic", "reference_results/tdms_hmd", TDMS_HMD, ["RESULTS.md", "summary.csv"]),
    ("clip-leakage-compmusic", "reference_results/tdms_cmd", TDMS_CMD, ["RESULTS.md", "summary.csv"]),
    # TRF pitch control: TDMS code and the image-CNN song list and predictions
    ("trf-pitch-control", "reference_code/tdms", os.path.join(TDMS_HMD, "code"), None),
    ("trf-pitch-control", "reference_code/majumder", os.path.join(MAJ, "code"), None),
    ("trf-pitch-control", "reference_results/majumder", MAJ, ["predictions_clips.csv", "RESULTS.md", "song_list.csv", "summary.csv"]),
]


def main():
    for exp, sub, src, files in PLAN:
        dst = os.path.join(EXP, exp, *sub.split("/"))
        os.makedirs(dst, exist_ok=True)
        if files is None:
            shutil.copytree(src, dst, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            print(f"{exp}/{sub}/  <- {os.path.relpath(src, ROOT)}/")
        else:
            for f in files:
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                print(f"{exp}/{sub}/{f}  <- {os.path.relpath(os.path.join(src, f), ROOT)}")


if __name__ == "__main__":
    main()
