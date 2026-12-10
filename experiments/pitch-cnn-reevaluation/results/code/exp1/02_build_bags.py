"""02 - Bags and cross-validation folds.

Bags: within each recording, shuffle chunk indices, cut into groups of B=16,
discard the remainder. Folds: StratifiedKFold(5, shuffle, rs=42) over
RECORDINGS stratified by raga; bags follow their recording. Never split at
bag or chunk level.

Chunking is identical for every feature type, so bags/folds built from the
mel metadata are valid for pitch features too (checked in 03).

Writes (commit these):
    splits/{tradition}/labels.json   raga_id -> {index, name}
    splits/{tradition}/bags.json     [{bag_id, mbid, raga_id, label, chunk_indices}]
    splits/{tradition}/folds.json    {n_splits, seed, folds: [[mbid, ...], ...]}

Usage:
    python 02_build_bags.py --tradition hindustani --feature mel
    python 02_build_bags.py --tradition hindustani --feature pitch --group album    # -> splits/hindustani_album
"""

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--tradition", default="hindustani", choices=["hindustani", "carnatic", "saraga_carnatic", "saraga_hindustani"])
    ap.add_argument("--feature", default="mel", help="which feature dir to read chunk counts from")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--bag-size", type=int, default=16)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-per-raga", type=int, default=None,
                    help="drop ragas with fewer eligible recordings (default: n_splits, so every "
                         "fold holds each raga). Needed for small open corpora like Saraga.")
    ap.add_argument("--group", default="none", choices=["none", "album", "artist"],
                    help="none: recording-disjoint folds (StratifiedKFold). album: recordings from the "
                         "same release/session never straddle folds. artist: artist-disjoint folds. "
                         "Grouped folds use StratifiedGroupKFold and go to splits/<tradition>_<group>/")
    ap.add_argument("--min-chunks", type=int, default=None,
                    help="recordings with fewer chunks are dropped before counting (default: bag size)")
    args = ap.parse_args()

    feat_dir = os.path.join(args.features, args.tradition, args.feature)
    metas = []
    for p in sorted(glob.glob(os.path.join(feat_dir, "*_meta.json"))):
        with open(p) as f:
            metas.append(json.load(f))
    if not metas:
        raise SystemExit(f"no *_meta.json in {feat_dir}; run 01 first")
    metas.sort(key=lambda m: m["mbid"])  # deterministic order independent of filesystem

    # eligibility: long enough for >= 1 bag, and raga has enough such recordings for stratified CV
    min_chunks = args.min_chunks if args.min_chunks is not None else args.bag_size
    min_per_raga = args.min_per_raga if args.min_per_raga is not None else args.n_splits
    n_all, ragas_all = len(metas), len({m["raga_id"] for m in metas})
    metas = [m for m in metas if len(m["chunk_start_times"]) >= min_chunks]
    n_long = len(metas)
    per_raga = Counter(m["raga_id"] for m in metas)
    metas = [m for m in metas if per_raga[m["raga_id"]] >= min_per_raga]
    print(f"eligibility: {n_all} recordings / {ragas_all} ragas -> {n_long} with >= {min_chunks} chunks "
          f"-> {len(metas)} in ragas with >= {min_per_raga} such recordings")
    if not metas:
        raise SystemExit("no recordings left; lower --bag-size / --min-per-raga")

    # label map: sorted raga ids -> 0..C-1
    raga_names = {m["raga_id"]: m["raga_name"] for m in metas}
    labels = {rid: {"index": i, "name": raga_names[rid]} for i, rid in enumerate(sorted(raga_names))}

    # bags
    rng = np.random.default_rng(args.seed)
    B = args.bag_size
    bags, no_bag = [], []
    for m in metas:
        n = len(m["chunk_start_times"])
        perm = rng.permutation(n)
        n_bags = n // B
        if n_bags == 0:
            no_bag.append((m["mbid"], m["raga_name"], n))
        for b in range(n_bags):
            bags.append({
                "bag_id": f"{m['mbid']}_{b}",
                "mbid": m["mbid"],
                "raga_id": m["raga_id"],
                "label": labels[m["raga_id"]]["index"],
                "chunk_indices": sorted(int(i) for i in perm[b * B:(b + 1) * B]),
            })

    # folds over recordings
    mbids = np.array([m["mbid"] for m in metas])
    y = np.array([labels[m["raga_id"]]["index"] for m in metas])
    if args.group == "none":
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        folds = [sorted(mbids[test].tolist()) for _, test in skf.split(mbids, y)]
    else:
        if any(m.get(args.group) is None for m in metas):
            raise SystemExit(f"meta json lacks '{args.group}'; re-run 01 with --overwrite")
        groups = np.array([m[args.group] for m in metas])
        sgk = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        folds = [sorted(mbids[test].tolist()) for _, test in sgk.split(mbids, y, groups)]
        g_of = dict(zip(mbids, groups))
        for i in range(len(folds)):
            for j in range(i + 1, len(folds)):
                assert not ({g_of[m] for m in folds[i]} & {g_of[m] for m in folds[j]}), "group straddles folds"
        print(f"grouped by {args.group}: {len(set(groups))} groups, none straddles folds")

    out_dir = os.path.join(args.out, args.tradition if args.group == "none" else f"{args.tradition}_{args.group}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(labels, f, indent=1)
    with open(os.path.join(out_dir, "bags.json"), "w") as f:
        json.dump({"bag_size": B, "seed": args.seed, "bags": bags}, f, indent=1)
    with open(os.path.join(out_dir, "folds.json"), "w") as f:
        json.dump({"n_splits": args.n_splits, "seed": args.seed, "group": args.group, "folds": folds}, f, indent=1)

    # report
    n_chunks = [len(m["chunk_start_times"]) for m in metas]
    per_rec = Counter(b["mbid"] for b in bags)
    print(f"{len(metas)} recordings, {len(labels)} ragas, {sum(n_chunks)} chunks "
          f"(median {int(np.median(n_chunks))}/recording)")
    print(f"{len(bags)} bags of {B}; bags/recording min {min(per_rec.values(), default=0)} "
          f"median {int(np.median(list(per_rec.values())))} max {max(per_rec.values(), default=0)}")
    used = sum(len(b["chunk_indices"]) for b in bags)
    print(f"chunks in bags: {used}/{sum(n_chunks)} ({100 * used / sum(n_chunks):.1f}%)")
    if no_bag:
        print(f"WARNING: {len(no_bag)} recordings have < {B} chunks -> no bags. "
              f"They are excluded from evaluation for ALL arms (03) to keep the comparison fair:")
        for mbid, name, n in no_bag:
            print(f"  {mbid}  {name}  ({n} chunks)")
    for k, fold in enumerate(folds):
        cnt = Counter(y[np.isin(mbids, fold)])
        print(f"fold {k}: {len(fold)} recordings, {sum(per_rec[m] for m in fold)} bags, "
              f"{len(cnt)}/{len(labels)} ragas present, per-raga {min(cnt.values())}-{max(cnt.values())}")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
