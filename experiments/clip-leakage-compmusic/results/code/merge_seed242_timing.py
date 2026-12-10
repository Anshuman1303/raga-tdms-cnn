"""After the 2026-12-04 crash: merge folds 0-3 timing (run_info_folds0-3.json) with the resumed fold 4
into run_info.json of HMD NC seed 242. See run_log.md."""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "work", "runs", "hmd", "NC", "seed242")
a = json.load(open(os.path.join(R, "run_info_folds0-3.json")))
b = json.load(open(os.path.join(R, "run_info.json")))
assert set(a["fold_seconds"]) == {"0", "1", "2", "3"} and set(b["fold_seconds"]) == {"4"}
assert a["labels"] == b["labels"] and a["folds"] == b["folds"]
b["fold_seconds"] = {**a["fold_seconds"], **b["fold_seconds"]}
b["note"] = "folds 0-3 from the first invocation (run_info_folds0-3.json); fold 4 re-run after a crash, see run_log.md"
json.dump(b, open(os.path.join(R, "run_info.json"), "w"), indent=1)
print("fold_seconds", b["fold_seconds"])
