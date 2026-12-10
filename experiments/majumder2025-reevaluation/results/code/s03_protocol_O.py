"""Protocol O: the notebook's original split (reproduces the take(n) bug), with yield logging.

Loader = Keras image_dataset_from_directory(shuffle=True, no seed argument), rebuilt from Keras' own
internal functions so that every element also carries its file index. Nothing else is changed:
same NumPy pre-shuffle of the file list, same ds.shuffle(buffer=batch*8, seed) that reshuffles on
every pass, same decode/resize, batch(32), prefetch, then x/255 and the notebook's take() calls.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import CFG, IMAGES, LOGS, MODELS, gpu_memory_growth, parse_image_name, \
    raga_names, read_song_list, set_seed, thaat_names
import tensorflow as tf
from keras.src.utils import dataset_utils, image_dataset_utils
from sklearn.utils.class_weight import compute_class_weight

import trainlib
from trainlib import BS, IMG, build_model, early_stopping, history_info, job_dir, safe

CACHE = os.environ.get("TRF_CACHE", "1") == "1"
STATE = {"phase": None}
LOG = []          # (phase, file_index)


def notebook_dataset(directory):
    """= tf.keras.utils.image_dataset_from_directory(directory, shuffle=True) + a file index."""
    seed = np.random.randint(1e6)                       # what Keras does when seed=None
    paths, labels, class_names = dataset_utils.index_directory(
        directory, labels="inferred", formats=(".png", ".jpg", ".jpeg", ".bmp", ".gif"),
        class_names=None, shuffle=True, seed=seed, follow_links=False)
    ds = tf.data.Dataset.zip((tf.data.Dataset.from_tensor_slices(paths),
                              tf.data.Dataset.from_tensor_slices(np.asarray(labels, "int32")),
                              tf.data.Dataset.range(len(paths))))
    # Keras order is shuffle -> load. We load -> cache (RAM) -> shuffle: the shuffle's permutation depends
    # only on seed and element count, so the yielded sequence is identical (verified, see DEVIATIONS.md),
    # while each PNG is decoded once instead of every pass.
    ds = ds.map(lambda p, y, i: (image_dataset_utils._load_image_tf(
        p, IMG, 3, "bilinear", "channels_last"), y, i), num_parallel_calls=tf.data.AUTOTUNE)
    if CACHE:
        ds = ds.cache()
        ds = ds.shuffle(buffer_size=BS * 8, seed=seed)
    else:   # Keras' original order, kept for the equivalence test
        ds = tf.data.Dataset.zip((tf.data.Dataset.from_tensor_slices(paths),
                                  tf.data.Dataset.from_tensor_slices(np.asarray(labels, "int32")),
                                  tf.data.Dataset.range(len(paths)))).shuffle(buffer_size=BS * 8, seed=seed)
        ds = ds.map(lambda p, y, i: (image_dataset_utils._load_image_tf(
            p, IMG, 3, "bilinear", "channels_last"), y, i), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BS).prefetch(tf.data.AUTOTUNE)
    return ds, paths, class_names


def _log(idx):
    LOG.extend((STATE["phase"], int(i)) for i in idx.numpy())
    return np.int32(0)


def logged(x, y, i):
    d = tf.py_function(_log, [i], tf.int32)
    with tf.control_dependencies([d]):
        x = tf.identity(x)
    return x, y


class Phase(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        STATE["phase"] = f"fit_epoch_{epoch}"

    def on_train_end(self, logs=None):
        STATE["phase"] = None


def run(kind, directory, expected_classes, thaat=None):
    model_name = "thaat" if kind == "thaat" else f"raga:{thaat}"
    LOG.clear()
    set_seed()
    raw, paths, class_names = notebook_dataset(directory)
    assert class_names == expected_classes, (class_names, expected_classes)
    data = raw.map(lambda x, y, i: (x / 255, y, i))
    n = len(data)
    n_tr, n_va, n_te = int(n * .8), int(n * .1) + 1, int(n * .1) + 1
    train = data.take(n_tr).map(logged)
    val = data.take(n_va).map(lambda x, y, i: (x, y))
    test = data.take(n_te)

    # class weights from one pass over train (as the notebook does)
    STATE["phase"] = "class_weight_pass"
    labels = np.concatenate([y.numpy() for _, y in train])
    cls = np.unique(labels)
    cw = dict(zip(cls.tolist(), compute_class_weight("balanced", classes=cls, y=labels).tolist()))

    model = build_model(kind, len(class_names))
    es = early_stopping()
    hist = model.fit(train, validation_data=val, epochs=CFG["max_epochs"], class_weight=cw,
                     callbacks=[Phase(), es], verbose=2)
    best, h = history_info(hist, es)

    STATE["phase"] = "train_eval_pass"
    train_acc = float(model.evaluate(train, verbose=0)[1])
    STATE["phase"] = None

    # one pass over test: predictions + file identity of every yielded image
    te_idx, te_y, te_p = [], [], []
    for x, y, i in test:
        te_p.append(model.predict_on_batch(x))
        te_y.append(y.numpy())
        te_idx.append(i.numpy())
    te_idx, te_y, probs = np.concatenate(te_idx), np.concatenate(te_y), np.concatenate(te_p)

    seen = {i for ph, i in LOG if ph and ph.startswith("fit_epoch_")}
    te_paths = [paths[i] for i in te_idx]
    jd = job_dir("O", "x", model_name)
    m = trainlib.write_predictions(jd, "O", "x", model_name, class_names, te_paths, te_y, probs)
    with open(os.path.join(jd, "overlap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "song_id", "clip_id", "image", "seen_in_training"])
        for i in te_idx:
            s, c = parse_image_name(paths[i])
            w.writerow([model_name, s, c, os.path.relpath(paths[i], directory),
                        "yes" if i in seen else "no"])
    with open(os.path.join(jd, "yield_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "image"])
        w.writerows([(ph, os.path.relpath(paths[i], directory)) for ph, i in LOG])
    pct_seen = 100.0 * float(np.mean([i in seen for i in te_idx]))
    test_songs = sorted({parse_image_name(p)[0] for p in te_paths})
    summary = {"protocol": "O", "fold": "x", "model": model_name, "train_acc": train_acc,
               "val_acc": h["val_accuracy"][best], **m, "stop_epoch": best + 1,
               "epochs_run": len(h["loss"]), "n_classes": len(class_names),
               "n_images": len(paths), "n_batches": n, "take_batches": [n_tr, n_va, n_te],
               "pct_test_images_seen_in_training": pct_seen,
               "n_distinct_train_images_seen": len(seen),
               "n_test_songs": len(test_songs), "class_weight": cw, "history": h,
               "class_names": class_names}
    with open(os.path.join(jd, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    os.makedirs(os.path.join(MODELS, "O", "x"), exist_ok=True)
    model.save(os.path.join(MODELS, "O", "x", safe(model_name) + ".keras"))
    print(f"[O {model_name}] train {train_acc:.4f} val {summary['val_acc']:.4f} "
          f"test {m['test_clip_acc']:.4f} seen {pct_seen:.1f}% stop {best + 1}", flush=True)
    tf.keras.backend.clear_session()
    return summary


def main():
    gpu_memory_growth()
    rows = read_song_list()
    root = os.path.join(IMAGES, "O", "x", "all")
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "thaat"):
        run("thaat", root, thaat_names(rows))
    if which in ("all", "raga"):
        for t in thaat_names(rows):
            run("raga", os.path.join(root, t), raga_names(rows, t), thaat=t)


if __name__ == "__main__":
    main()
