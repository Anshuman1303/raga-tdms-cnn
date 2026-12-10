"""Models, loaders, training and evaluation shared by all protocols."""
import csv
import json
import os
import re

import numpy as np

from common import CFG, LOGS, MODELS, parse_image_name, set_seed

import tensorflow as tf  # noqa: E402
from tensorflow.keras import Model, Sequential  # noqa: E402
from tensorflow.keras.layers import (GRU, Activation, BatchNormalization, Conv2D, Dense,  # noqa: E402
                                     Dropout, GlobalAveragePooling2D, Input, MaxPool2D,
                                     Permute, Reshape)
from tensorflow.keras.applications import DenseNet201  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

IMG = tuple(CFG["image_size"])
BS = CFG["batch_size"]


# ---------------------------------------------------------------- models (notebook cell 14)
def crnn2d(n_classes):
    c = CFG["crnn"]
    m = Sequential()
    m.add(Input((IMG[0], IMG[1], 3)))
    m.add(BatchNormalization(axis=c["input_batchnorm_axis"]))
    for i, nf in enumerate(c["filters"]):
        m.add(Conv2D(nf, kernel_size=tuple(c["kernel"]), padding="same"))
        m.add(Activation(c["activation"]))
        m.add(BatchNormalization(axis=3))
        m.add(MaxPool2D(pool_size=tuple(c["pool"][i]), strides=tuple(c["pool"][i])))
        m.add(Dropout(c["conv_dropout"]))
    m.add(Permute((2, 1, 3)))                       # (time, frequency, channels)
    m.add(Reshape((m.output_shape[1], m.output_shape[2] * m.output_shape[3])))
    m.add(GRU(c["gru_units"][0], return_sequences=True))
    m.add(GRU(c["gru_units"][1], return_sequences=False))
    m.add(Dropout(c["final_dropout"]))
    m.add(Dense(n_classes))
    m.add(Activation("softmax"))
    return m


def densenet(n_classes):
    d = CFG["densenet"]
    base = DenseNet201(input_shape=(IMG[0], IMG[1], 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = Input((IMG[0], IMG[1], 3))
    x = base(inp, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(rate=d["head_dropout"])(x)
    x = Dense(d["dense_units"], activation=d["dense_activation"])(x)
    out = Dense(n_classes, activation="softmax")(x)
    return Model(inp, out)


def build_model(kind, n_classes):
    m = crnn2d(n_classes) if kind == "thaat" else densenet(n_classes)
    m.compile(optimizer="Adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def early_stopping():
    e = CFG["early_stopping"]
    return tf.keras.callbacks.EarlyStopping(monitor=e["monitor"], min_delta=e["min_delta"],
                                            patience=e["patience"], verbose=1, mode=e["mode"],
                                            restore_best_weights=e["restore_best_weights"],
                                            start_from_epoch=e["start_from_epoch"])


# ---------------------------------------------------------------- loaders (song-disjoint protocols)
CACHE = os.environ.get("TRF_CACHE", "1") == "1"


def load_dir(directory, class_names, shuffle):
    """= image_dataset_from_directory(class_names=..., shuffle, seed=42) then x/255.

    With CACHE (default) it is rebuilt from Keras' own internals in the order load -> cache -> shuffle
    instead of Keras' shuffle -> load. The yielded sequence is identical (the shuffle permutation does
    not depend on element content; verified, see DEVIATIONS.md); each PNG is decoded once.
    """
    seed = CFG["seed"] if shuffle else None
    # A class can have no images in a split (e.g. no S4 validation clip drawn for a raga, or a raga whose
    # test song has 0 clips). Keras rejects class_names when a folder is missing, so create it empty.
    for n in class_names:
        os.makedirs(os.path.join(directory, n), exist_ok=True)
    if not CACHE:
        ds = tf.keras.utils.image_dataset_from_directory(
            directory, labels="inferred", label_mode="int", class_names=class_names,
            batch_size=BS, image_size=IMG, shuffle=shuffle, seed=seed)
        paths, names = list(ds.file_paths), ds.class_names
    else:
        from keras.src.utils import dataset_utils, image_dataset_utils
        paths, labels, names = dataset_utils.index_directory(
            directory, labels="inferred", formats=(".bmp", ".gif", ".jpeg", ".jpg", ".png"),
            class_names=class_names, shuffle=shuffle, seed=seed, follow_links=False)
        print(f"Found {len(paths)} files belonging to {len(names)} classes. (cached loader)")
        ds = tf.data.Dataset.zip((tf.data.Dataset.from_tensor_slices(paths),
                                  tf.data.Dataset.from_tensor_slices(np.asarray(labels, "int32"))))
        ds = ds.map(lambda p, y: (image_dataset_utils._load_image_tf(
            p, IMG, 3, "bilinear", "channels_last"), y), num_parallel_calls=tf.data.AUTOTUNE).cache()
        if shuffle:
            ds = ds.shuffle(buffer_size=BS * 8, seed=seed)
        ds = ds.batch(BS).prefetch(tf.data.AUTOTUNE)
    mapping = {n: i for i, n in enumerate(names)}
    ds = ds.map(lambda x, y: (x / 255.0, y))
    return ds, list(paths), mapping


def label_from_path(path, root, class_names):
    """Class index of the top-level folder under root that the file actually sits in."""
    top = os.path.relpath(path, root).split(os.sep)[0]
    return class_names.index(top)


def check_test_labels(ds, paths, root, class_names):
    """Check 1b: every yielded test label decodes to the folder its file came from."""
    ys = np.concatenate([y.numpy() for _, y in ds])
    assert len(ys) == len(paths)
    want = np.array([label_from_path(p, root, class_names) for p in paths])
    bad = int((ys != want).sum())
    assert bad == 0, f"{bad} test labels do not match their folders"
    return len(ys)


# ---------------------------------------------------------------- metrics
def song_votes(song_ids, probs):
    """Majority vote over a song's clips; ties go to the highest summed probability."""
    out = {}
    for s in sorted(set(song_ids)):
        idx = [i for i, x in enumerate(song_ids) if x == s]
        p = probs[idx]
        votes = np.bincount(p.argmax(1), minlength=p.shape[1])
        tied = np.flatnonzero(votes == votes.max())
        sums = p.sum(0)
        out[s] = int(tied[np.argmax(sums[tied])])
    return out


def clip_metrics(y_true, y_pred):
    return {"test_clip_acc": float(accuracy_score(y_true, y_pred)),
            "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "test_bal_acc": float(balanced_accuracy_score(y_true, y_pred))}


def safe(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def job_dir(protocol, fold, model_name):
    d = os.path.join(LOGS, "jobs", f"{protocol}_{fold}_{safe(model_name)}")
    os.makedirs(d, exist_ok=True)
    return d


def write_predictions(jd, protocol, fold, model_name, class_names, paths, y_true, probs):
    y_pred = probs.argmax(1)
    ids = [parse_image_name(p) for p in paths]
    with open(os.path.join(jd, "preds_clips.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "fold", "model", "song_id", "clip_id", "true", "pred", "correct"])
        for (s, c), t, p in zip(ids, y_true, y_pred):
            w.writerow([protocol, fold, model_name, s, c, class_names[t], class_names[p], int(t == p)])
    song_ids = [s for s, _ in ids]
    votes = song_votes(song_ids, probs)
    truth = {}
    for s, t in zip(song_ids, y_true):
        assert truth.setdefault(s, t) == t
    with open(os.path.join(jd, "preds_songs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "fold", "model", "song_id", "true", "pred", "correct"])
        for s in sorted(votes):
            w.writerow([protocol, fold, model_name, s, class_names[truth[s]],
                        class_names[votes[s]], int(truth[s] == votes[s])])
    m = clip_metrics(y_true, y_pred)
    m["test_song_acc"] = float(np.mean([truth[s] == votes[s] for s in votes]))
    m["n_test_clips"] = int(len(y_true))
    m["n_test_songs"] = len(votes)
    return m


def history_info(hist, es):
    best = int(es.best_epoch)
    h = {k: [float(v) for v in vs] for k, vs in hist.history.items()}
    return best, h


# ---------------------------------------------------------------- song-disjoint job
def run_disjoint_job(protocol, fold, base, kind, thaat, class_names):
    """Train one fresh model on base/train (+val), evaluate on base/test. base = split root."""
    model_name = "thaat" if kind == "thaat" else f"raga:{thaat}"
    sub = "" if kind == "thaat" else thaat
    roots = {s: os.path.join(base, s, sub) for s in ("train", "val", "test")}
    set_seed()
    tr, tr_paths, map_tr = load_dir(roots["train"], class_names, shuffle=True)
    va, va_paths, map_va = load_dir(roots["val"], class_names, shuffle=False)
    te, te_paths, map_te = load_dir(roots["test"], class_names, shuffle=False)
    tr_eval, _, _ = load_dir(roots["train"], class_names, shuffle=False)

    # Check 1a: identical class->index mappings, equal to the fixed list.
    fixed = {n: i for i, n in enumerate(class_names)}
    assert map_tr == map_va == map_te == fixed, (map_tr, map_va, map_te)
    n_checked = check_test_labels(te, te_paths, roots["test"], class_names)
    check_test_labels(va, va_paths, roots["val"], class_names)

    y_tr = np.array([label_from_path(p, roots["train"], class_names) for p in tr_paths])
    cls = np.unique(y_tr)
    cw = dict(zip(cls.tolist(), compute_class_weight("balanced", classes=cls, y=y_tr).tolist()))

    model = build_model(kind, len(class_names))
    es = early_stopping()
    hist = model.fit(tr, validation_data=va, epochs=CFG["max_epochs"], class_weight=cw,
                     callbacks=[es], verbose=2)
    best, h = history_info(hist, es)
    train_acc = float(model.evaluate(tr_eval, verbose=0)[1])
    probs = model.predict(te, verbose=0)
    y_te = np.concatenate([y.numpy() for _, y in te])

    jd = job_dir(protocol, fold, model_name)
    m = write_predictions(jd, protocol, fold, model_name, class_names, te_paths, y_te, probs)
    summary = {"protocol": protocol, "fold": fold, "model": model_name,
               "train_acc": train_acc, "val_acc": h["val_accuracy"][best], **m,
               "stop_epoch": best + 1, "epochs_run": len(h["loss"]),
               "n_classes": len(class_names), "n_train_clips": len(tr_paths),
               "n_val_clips": len(va_paths), "class_weight": cw, "history": h,
               "mapping": {"train": map_tr, "val": map_va, "test": map_te},
               "check1_test_labels_verified": n_checked,
               "train_songs": sorted({parse_image_name(p)[0] for p in tr_paths}),
               "val_songs": sorted({parse_image_name(p)[0] for p in va_paths}),
               "test_songs": sorted({parse_image_name(p)[0] for p in te_paths})}
    with open(os.path.join(jd, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    os.makedirs(os.path.join(MODELS, protocol, str(fold)), exist_ok=True)
    model.save(os.path.join(MODELS, protocol, str(fold), safe(model_name) + ".keras"))
    print(f"[{protocol} {fold} {model_name}] train {train_acc:.4f} val {summary['val_acc']:.4f} "
          f"test {m['test_clip_acc']:.4f} song {m['test_song_acc']:.4f} stop {best + 1}", flush=True)
    tf.keras.backend.clear_session()
    return summary


def evaluate_saved(protocol, fold, model_name, test_root, class_names):
    """Evaluate a saved model on a directory via the same test loader (used by check 2)."""
    model = tf.keras.models.load_model(
        os.path.join(MODELS, protocol, str(fold), safe(model_name) + ".keras"))
    te, paths, mapping = load_dir(test_root, class_names, shuffle=False)
    assert mapping == {n: i for i, n in enumerate(class_names)}
    check_test_labels(te, paths, test_root, class_names)
    probs = model.predict(te, verbose=0)
    y = np.concatenate([yy.numpy() for _, yy in te])
    acc = float(accuracy_score(y, probs.argmax(1)))
    tf.keras.backend.clear_session()
    return acc, len(y)
