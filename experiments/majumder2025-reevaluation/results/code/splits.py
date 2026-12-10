"""Song-level split definitions. Every split is decided from song_list.csv before any clip exists.

Returns, per split name, a list of (row, [clip_ids]) items.
"""
import numpy as np

from common import CFG


def clips_of(row):
    return list(range(row["n_clips"]))


def split_O(rows):
    return {"all": [(r, clips_of(r)) for r in rows]}


def split_S4(rows, k):
    train_songs = [r for r in rows if r["song_index"] != k]
    test = [(r, clips_of(r)) for r in rows if r["song_index"] == k]
    pool = sorted((r["song_id"], c) for r in train_songs for c in clips_of(r))
    rng = np.random.RandomState(CFG["seed"] + k)
    n_val = int(round(0.1 * len(pool)))
    val_set = {pool[i] for i in rng.choice(len(pool), size=n_val, replace=False)}
    train, val = [], []
    for r in train_songs:
        tr = [c for c in clips_of(r) if (r["song_id"], c) not in val_set]
        va = [c for c in clips_of(r) if (r["song_id"], c) in val_set]
        if tr:
            train.append((r, tr))
        if va:
            val.append((r, va))
    return {"train": train, "val": val, "test": test}


def split_S3(rows, k):
    v = (k + 1) % 5
    return {"train": [(r, clips_of(r)) for r in rows if r["song_index"] not in (k, v)],
            "val": [(r, clips_of(r)) for r in rows if r["song_index"] == v],
            "test": [(r, clips_of(r)) for r in rows if r["song_index"] == k]}


def split_PC(rows):
    """Check 2: the training songs of S4 rotation 0, all their clips, rendered via the test path."""
    return {"test": [(r, clips_of(r)) for r in rows if r["song_index"] != 0]}


def get_splits(rows, protocol, fold=None):
    if protocol == "O":
        return split_O(rows)
    if protocol == "S4":
        return split_S4(rows, fold)
    if protocol == "S3":
        return split_S3(rows, fold)
    if protocol == "PC":
        return split_PC(rows)
    raise ValueError(protocol)


def songs_in(items):
    return {r["song_id"] for r, _ in items}
