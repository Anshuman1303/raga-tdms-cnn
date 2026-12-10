"""Step 6: collect protocol NC outputs (03's own fold files) into results/.

Maps each pseudo-recording chunk (pid, local chunk_idx) back to (mbid, chunk_index) with the
pseudo_folds file, checks that every clip appears exactly once per (dataset, seed) and that its fold
equals fold_clip.
Writes results/predictions_cnn_NC.csv, results/predictions_cnn_NC_pseudorec.csv (03's vote per
pseudo-recording), results/training_log_NC.csv, results/nc_run_info.csv.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, RES, WORK

RUNS = os.path.join(WORK, "runs")
preds, recs, logs, infos = [], [], [], []
for ds in DATASETS:
    cf = pd.read_csv(os.path.join(RES, f"clip_folds_{ds}.csv"))
    pf = pd.read_csv(os.path.join(WORK, "features_nc", f"pseudo_folds_{ds}.csv"))
    pmap = {r.pid: (r.mbid, [int(x) for x in str(r.chunk_indices).split()]) for r in pf.itertuples()}
    for sd in sorted(os.listdir(os.path.join(RUNS, ds, "NC"))):
        rd = os.path.join(RUNS, ds, "NC", sd)
        if not all(os.path.exists(os.path.join(rd, f"fold{k}_metrics.json")) for k in range(5)):
            print("incomplete, skipped:", rd)
            continue
        seed = int(sd[4:])
        info = json.load(open(os.path.join(rd, "run_info.json")))
        inv = {i: r for r, i in info["labels"].items()}
        rows = []
        for k in range(5):
            ch = pd.read_csv(os.path.join(rd, f"fold{k}_chunks.csv"))
            for r in ch.itertuples():
                mbid, idx = pmap[r.mbid]
                rows.append({"dataset": ds, "seed": seed, "fold": k, "mbid": mbid, "chunk_index": idx[r.chunk_idx],
                             "true_raga": inv[r.true], "pred_raga": inv[r.unit_pred],
                             "correct": int(r.true == r.unit_pred), "pseudo_recording": r.mbid})
            rr = pd.read_csv(os.path.join(rd, f"fold{k}_recordings.csv"))
            for r in rr.itertuples():
                recs.append({"dataset": ds, "seed": seed, "fold": k, "pseudo_recording": r.mbid,
                             "mbid": pmap[r.mbid][0], "true_raga": inv[r.true], "pred_raga": inv[r.pred],
                             "correct": int(r.true == r.pred), "n_chunks": len(pmap[r.mbid][1])})
            hist = json.load(open(os.path.join(rd, f"fold{k}_history.json")))
            met = json.load(open(os.path.join(rd, f"fold{k}_metrics.json")))
            for h in hist:
                logs.append({"dataset": ds, "seed": seed, "fold": k, **h, "best_epoch": met["best_epoch"]})
            infos.append({"dataset": ds, "seed": seed, "fold": k, "best_epoch": met["best_epoch"],
                          "epochs_run": len(hist), "best_val_f1": met["best_val_f1"],
                          "fold_seconds": info["fold_seconds"][str(k)], "device": info["device"],
                          "torch": info["torch"], "feature_cache": info["feature_cache"]})
        df = pd.DataFrame(rows)
        m = df.merge(cf[["mbid", "chunk_index", "fold_clip", "raga_id"]], on=["mbid", "chunk_index"], how="outer",
                     indicator=True)
        assert (m._merge == "both").all() and len(df) == len(cf), (ds, seed)
        assert not df.duplicated(["mbid", "chunk_index"]).any()
        assert (m.fold == m.fold_clip).all() and (m.true_raga == m.raga_id).all()
        preds.append(df)
        print(ds, seed, f"{len(df)} chunks, acc {100 * df.correct.mean():.2f}")
pd.concat(preds).drop(columns="pseudo_recording").to_csv(os.path.join(RES, "predictions_cnn_NC.csv"), index=False)
pd.DataFrame(recs).to_csv(os.path.join(RES, "predictions_cnn_NC_pseudorec.csv"), index=False)
pd.DataFrame(logs).to_csv(os.path.join(RES, "training_log_NC.csv"), index=False)
pd.DataFrame(infos).to_csv(os.path.join(RES, "nc_run_info.csv"), index=False)
