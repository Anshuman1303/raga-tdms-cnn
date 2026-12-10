"""Check 1 setting selection (validation folds only, as the pilot's s02_select.py).

Per input x dataset x model family: the setting with the highest mean validation clip macro-F1 (best epoch
restored, val_f1_restored) over the five protocol-D folds, seed 42. Test results are not used. A family is
selected only when all five folds of every one of its settings exist.
Writes work/selected_<input>.json ({ds: {family: setting}}) and work/selection_<input>.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, WORK
from train1d import INPUTS, SETTINGS1D, run_dir1d


def main():
    for inp in INPUTS:
        rows, sel = [], {}
        path = os.path.join(WORK, f"selected_{inp}.json")
        if os.path.exists(path):
            sel = json.load(open(path))
        for ds in DATASETS:
            sel.setdefault(ds, {})
            for fam in ("linear", "mlp", "cnn1d"):
                sts = [s for s, v in SETTINGS1D.items() if v[0] == fam]
                means, complete = {}, True
                for st in sts:
                    f1 = []
                    for k in range(5):
                        mp = os.path.join(run_dir1d(inp, ds, "D", st, 42), f"fold{k}_metrics.json")
                        if not os.path.exists(mp):
                            complete = False
                            break
                        m = json.load(open(mp))
                        f1.append(m["val_f1_restored"])
                        rows.append({"input": inp, "dataset": ds, "family": fam, "setting": st, "fold": k,
                                     "val_f1_restored": m["val_f1_restored"], "best_epoch": m["best_epoch"],
                                     "test_acc_with_tdms": m["test_acc_with_tdms"]})
                    if not complete:
                        break
                    means[st] = float(np.mean(f1))
                if complete:
                    best = max(sts, key=lambda s: means[s])
                    if fam in sel[ds] and sel[ds][fam] != best:
                        sys.exit(f"selection changed for {inp} {ds} {fam}: {sel[ds][fam]} -> {best}")
                    sel[ds][fam] = best
                    print(inp, ds, fam, {s: round(v, 2) for s, v in means.items()}, "->", best,
                          "(edge of grid)" if best in (sts[0], sts[-1]) else "", flush=True)
        json.dump(sel, open(path, "w"), indent=1)
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(WORK, f"selection_{inp}.csv"), index=False)


if __name__ == "__main__":
    main()
