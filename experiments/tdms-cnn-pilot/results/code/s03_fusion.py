"""Late fusion of the selected TDMS-CNN with TDMS 1-NN (MB distance), weights chosen on validation folds.

TDMS scores per clip: d_c = minimum MB distance to a reference clip of raga c (s00_tdms_baseline.py);
q_c = softmax_c(-beta * (d_c / min_c' d_c' - 1)), so argmax q = the 1-NN raga.
Fused score: s_c = w * p_cnn,c + (1 - w) * q_c; prediction argmax s.

Validation: clips of fold (k + 1) % 5 with the fold-k CNN, TDMS reference = the three training folds of
test fold k (classdist '_val'). Test: clips of fold k, TDMS reference = the four other folds (as the
TDMS baseline; classdist '_test'). (w, beta) is chosen per dataset x protocol on the pooled validation
clips of all five folds (highest macro-F1; ties -> first in grid order), then applied to the test clips.
Grid: w in {0, 0.1, ..., 1}, beta in {1, 3, 10, 30, 100}.

Check: argmax of the '_test' class distances equals the stored 1-NN prediction for every clip.
Writes work/fusion/<ds>_<P>.npz (test rows, fused scores), work/fusion_grid.csv, work/fusion_selected.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, WORK, clip_table, label_map, macro_f1

W_GRID = np.round(np.arange(0, 1.01, 0.1), 1)
B_GRID = [1, 3, 10, 30, 100]
VARIANT = "MB"


def q_scores(d, beta):
    r = d / d.min(axis=1, keepdims=True) - 1.0
    z = -beta * r
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main(seed=42):
    sel = pd.read_csv(os.path.join(WORK, "selection.csv"))
    nn = pd.read_csv(os.path.join(WORK, "step0_predictions.csv"), keep_default_na=False)
    os.makedirs(os.path.join(WORK, "fusion"), exist_ok=True)
    grid_rows, chosen = [], []
    for ds in DATASETS:
        ct, ok = clip_table(ds)
        lab, ragas = label_map(ct)
        y = ct.raga_id.map(lab).values
        st = sel[(sel.dataset == ds) & (sel.model == "cnn") & sel.selected].setting.iloc[0]
        for p in ("D", "E", "F"):
            run = os.path.join(WORK, "runs", ds, p, st, f"seed{seed}")
            if not all(os.path.exists(os.path.join(run, f"fold{k}_metrics.json")) for k in range(5)):
                print(f"{ds} {p}: CNN runs incomplete, skipped")
                continue
            dt = np.load(os.path.join(WORK, f"classdist_{ds}_{VARIANT}_{p}_test.npy"))
            dv = np.load(os.path.join(WORK, f"classdist_{ds}_{VARIANT}_{p}_val.npy"))
            # check: class-distance argmax == stored 1-NN prediction
            n1 = nn[(nn.dataset == ds) & (nn.protocol == p) & (nn.variant == VARIANT)].reset_index(drop=True)
            assert list(n1.mbid) == list(ct.mbid) and list(n1.chunk_index) == list(ct.chunk_index)
            nn_pred = np.array([ragas[i] for i in dt[ok].argmin(1)])
            assert np.array_equal(nn_pred, n1.pred.values[ok]), f"{ds} {p}: class distance argmin != 1-NN"
            V_idx, V_p, T_idx, T_p = [], [], [], []
            for k in range(5):
                z = np.load(os.path.join(run, f"fold{k}.npz"))
                V_idx.append(z["val_idx"]); V_p.append(z["val_prob"])
                T_idx.append(z["test_idx"]); T_p.append(z["test_prob"])
            vi, vp = np.concatenate(V_idx), np.concatenate(V_p)
            ti, tp = np.concatenate(T_idx), np.concatenate(T_p)
            assert np.all(np.isfinite(dv[vi])) and np.all(np.isfinite(dt[ti]))
            best = None
            for w in W_GRID:
                for b in B_GRID:
                    s = w * vp + (1 - w) * q_scores(dv[vi].astype(np.float64), b)
                    f1 = macro_f1(y[vi], s.argmax(1))
                    acc = 100 * float((s.argmax(1) == y[vi]).mean())
                    grid_rows.append({"dataset": ds, "protocol": p, "cnn_setting": st, "w": w, "beta": b,
                                      "val_macro_f1": f1, "val_acc": acc})
                    if best is None or f1 > best[0]:
                        best = (f1, acc, w, b)
            f1, acc, w, b = best
            s = w * tp + (1 - w) * q_scores(dt[ti].astype(np.float64), b)
            np.savez_compressed(os.path.join(WORK, "fusion", f"{ds}_{p}.npz"), test_idx=ti, score=s.astype(np.float32))
            chosen.append({"dataset": ds, "protocol": p, "cnn_setting": st, "tdms_variant": VARIANT, "w": w,
                           "beta": b, "val_macro_f1": f1, "val_acc": acc})
            print(chosen[-1], flush=True)
    pd.DataFrame(grid_rows).to_csv(os.path.join(WORK, "fusion_grid.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(WORK, "fusion_selected.csv"), index=False)


if __name__ == "__main__":
    main()
