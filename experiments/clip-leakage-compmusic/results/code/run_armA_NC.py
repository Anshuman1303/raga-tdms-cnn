"""Protocol NC (clip-leakage the evaluation protocol): arm A on clip-random folds via pseudo-recordings.

Copy of reference_code/cnn/run_armA.py (the pitch-CNN run's wrapper). Changes, and nothing else:
  * TRAIN_PY points at reference_code/cnn/exp1/03_train.py (unchanged; SHA-256 checked there);
  * folds come from work/features_nc/pseudo_folds_<ds>.csv: one pseudo-recording per
    (mbid, fold_clip), with the recording's raga, in fold fold_clip (protocol "NC");
  * features default to work/features_nc (per-pseudo-recording chunk subsets of the reused chunk files);
  * outputs go to work/runs/<ds>/NC/seed<seed>/.
03 then trains, early-stops on validation macro-F1 over pseudo-recordings, and evaluates unchanged.

Original docstring follows.

Arm A (chunk baseline) of Experiment 1 on the TDMS fold files.

Imports results/code/exp1/03_train.py unchanged and calls its run_fold /
FeatureStore / evaluate. Only the inputs differ from Experiment 1:

  * folds come from reference_folds/folds_<ds>.csv (column fold_recording /
    fold_album / fold_artist), not from 02_build_bags.py;
  * every recording is evaluated. 03 evaluates only recordings with >= 1 bag of
    16 chunks (the 8-minute filter, needed only for arms B/C). We pass one
    pseudo-bag per recording holding all its chunks; for arm A, run_fold uses
    bags only to decide which recordings are evaluable, and evaluate() ignores
    them (it votes over all chunks, as in 03);
  * label map: sorted raga ids -> 0..C-1, as 02 builds it.

Hyperparameters are 03's argparse defaults, checked against 03's source at
start-up, except --epochs (150 for every protocol, per the evaluation protocol).

Outputs per run in <out>/<ds>/<protocol>/seed<seed>/ : 03's own fold files
(fold{k}_history.json, _metrics.json, _recordings.csv, _chunks.csv, _model.pt)
plus run_info.json (labels, folds, timings, settings).

Usage:
  python run_armA.py --dataset hmd --protocol D --seed 42
"""
import argparse
import csv
import importlib.util
import json
import os
import random
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN_PY = os.path.join(ROOT, "reference_code", "cnn", "exp1", "03_train.py")
PROTOCOL_COL = {"NC": "fold"}  # pseudo_folds_<ds>.csv column
TRADITION = {"hmd": "hindustani", "cmd": "carnatic"}

# 03_train.py argparse defaults used by arm A (verified against its source below)
EXP1_DEFAULTS = {
    "patience": 10, "lr": 1e-3, "weight_decay": 1e-4, "bags_per_batch": 8,
    "chunks_per_batch": 128, "eval_batch_chunks": 256, "epochs": 50, "seed": 42,
}


def load_train_module():
    spec = importlib.util.spec_from_file_location("exp1_train", TRAIN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_defaults():
    src = open(TRAIN_PY, encoding="utf-8").read()
    for k, v in EXP1_DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        m = re.search(re.escape(f'"{flag}"') + r"[^)]*?default=([^,)]+)", src)
        if m is None or float(m.group(1)) != float(v):
            raise SystemExit(f"03_train.py default for {flag} is not {v} (found {m and m.group(1)})")
    # fp32 and precise BN are on unless --amp / --no-bn-recal are passed
    assert 'ap.add_argument("--amp", action="store_true"' in src
    assert 'dest="bn_recal", action="store_false"' in src


def read_folds(path, protocol):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = PROTOCOL_COL[protocol]
    folds = [sorted(r["pid"] for r in rows if int(r[col]) == k) for k in range(5)]
    assert sum(map(len, folds)) == len(rows) == len({r["pid"] for r in rows})
    raga = {r["pid"]: r["raga_id"] for r in rows}
    return folds, raga


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(TRADITION))
    ap.add_argument("--protocol", required=True, choices=list(PROTOCOL_COL))
    ap.add_argument("--seed", type=int, default=EXP1_DEFAULTS["seed"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--features", default=os.path.join(ROOT, "work", "features_nc"))
    ap.add_argument("--folds-dir", default=os.path.join(ROOT, "work", "features_nc"))
    ap.add_argument("--out", default=os.path.join(ROOT, "work", "runs"))
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--cache", default="auto", choices=["auto", "gpu", "cpu"])
    a = ap.parse_args()

    check_defaults()
    T = load_train_module()

    # 03 main(): device and precision settings, copied verbatim in effect
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # the evaluation protocol: also seed Python and NumPy (03 seeds only torch, per fold, with seed + fold;
    # arm A draws no Python/NumPy random numbers, so this changes nothing in 03's behaviour)
    random.seed(a.seed)
    np.random.seed(a.seed)

    args = SimpleNamespace(**EXP1_DEFAULTS)
    args.epochs, args.seed = a.epochs, a.seed
    args.amp, args.bn_recal = False, True  # 03 defaults: fp32, precise BN on

    folds, raga = read_folds(os.path.join(a.folds_dir, f"pseudo_folds_{a.dataset}.csv"), a.protocol)
    labels = {rid: i for i, rid in enumerate(sorted(set(raga.values())))}
    n_classes = len(labels)
    feat_dir = os.path.join(a.features, TRADITION[a.dataset], "pitch")
    all_recs = [m for fold in folds for m in fold]
    store = T.FeatureStore(feat_dir, all_recs, device, a.cache)
    for m in all_recs:  # feature meta must agree with the fold file's raga
        assert store.meta[m]["raga_id"] == raga[m], m
    zero = [m for m in all_recs if store.n_chunks(m) == 0]
    if zero:
        raise SystemExit(f"recordings with zero chunks (stop and check): {zero}")
    rec_label = {m: labels[raga[m]] for m in all_recs}
    pseudo_bags = [{"bag_id": f"{m}_all", "mbid": m, "raga_id": raga[m], "label": rec_label[m],
                    "chunk_indices": list(range(store.n_chunks(m)))} for m in all_recs]

    out_dir = os.path.join(a.out, a.dataset, a.protocol, f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"{a.dataset} {a.protocol} seed {a.seed}: {len(all_recs)} recordings, {n_classes} classes, "
          f"device {gpu}, fp32, BN recal on, cudnn.benchmark True, deterministic False")
    timings = {}
    for k in a.folds:
        t0 = time.time()
        T.run_fold("A", k, folds, store, pseudo_bags, rec_label, n_classes, args, out_dir, device)
        timings[k] = time.time() - t0
        print(f"  fold {k} wall time {timings[k] / 60:.1f} min", flush=True)
        info = {"dataset": a.dataset, "protocol": a.protocol, "seed": a.seed, "epochs_cap": a.epochs,
                "settings": vars(args), "labels": labels, "folds": folds, "fold_seconds": timings,
                "device": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
                "cudnn_benchmark": True, "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "feature_cache": store.cache, "argv": sys.argv}
        with open(os.path.join(out_dir, "run_info.json"), "w") as f:
            json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
