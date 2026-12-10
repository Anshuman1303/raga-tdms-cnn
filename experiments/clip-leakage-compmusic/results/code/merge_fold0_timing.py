"""After the 2026-12-04 pause: put fold 0's saved timing back into run_info.json of HMD NC seed 42
(the resumed run wrote run_info.json with folds 1-4 only). See run_log.md."""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "work", "runs", "hmd", "NC", "seed42")
f0 = json.load(open(os.path.join(R, "run_info_fold0.json")))
info = json.load(open(os.path.join(R, "run_info.json")))
assert set(info["fold_seconds"]) == {"1", "2", "3", "4"} and info["labels"] == f0["labels"] and info["folds"] == f0["folds"]
info["fold_seconds"] = {"0": f0["fold_seconds"]["0"], **info["fold_seconds"]}
info["argv_fold0"] = f0["argv"]
info["note"] = "fold 0 from the first invocation (run_info_fold0.json); folds 1-4 resumed after a pause, see run_log.md"
json.dump(info, open(os.path.join(R, "run_info.json"), "w"), indent=1)
print("fold_seconds", info["fold_seconds"], "total", sum(info["fold_seconds"].values()))
