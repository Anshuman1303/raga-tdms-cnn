"""Setting selection on validation folds only.

For each dataset and model family (linear, cnn), the setting with the highest mean validation clip
macro-F1 over the five protocol-D folds (validation fold (k + 1) % 5 of each test fold k, best epoch
restored) is selected; test results play no part. The selected setting is then used for protocols E and F.

Writes work/selection.csv (every setting, its mean and per-fold validation macro-F1, selected flag).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, WORK
from train_fold import SETTINGS


def main(seed=42):
    rows = []
    for ds in DATASETS:
        for st, (kind, lr, wd, do) in SETTINGS.items():
            d = os.path.join(WORK, "runs", ds, "D", st, f"seed{seed}")
            f1 = []
            for k in range(5):
                p = os.path.join(d, f"fold{k}_metrics.json")
                if not os.path.exists(p):
                    sys.exit(f"missing {p}")
                f1.append(json.load(open(p))["val_f1_restored"])
            rows.append({"dataset": ds, "model": kind, "setting": st, "lr": lr, "weight_decay": wd, "dropout": do,
                         "val_macro_f1_mean": float(np.mean(f1)),
                         **{f"val_macro_f1_fold{k}": f1[k] for k in range(5)}})
    df = pd.DataFrame(rows)
    df["selected"] = False
    for (ds, kind), g in df.groupby(["dataset", "model"]):
        df.loc[g.val_macro_f1_mean.idxmax(), "selected"] = True
    df.to_csv(os.path.join(WORK, "selection.csv"), index=False)
    print(df[["dataset", "model", "setting", "val_macro_f1_mean", "selected"]].to_string(index=False))
    sel = df[df.selected]
    print("--settings " + " ".join(f"{ds}:{','.join(g.setting)}" for ds, g in sel.groupby("dataset")))


if __name__ == "__main__":
    main()
