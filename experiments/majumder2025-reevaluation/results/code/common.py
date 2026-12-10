"""Shared settings and helpers for the Majumder & Bhattacharya (2025) re-evaluation.

Settings marked NB come from the authors' notebook
(github.com/SuryaMajumder/Thaat_and_Raga_Identification, Thaat_and_Raga_Identification.ipynb,
commit ad2dcbf). Settings marked protocol come from the evaluation protocol. Settings marked OWN are our
choices; all of these are listed in results/DEVIATIONS.md.
"""
import csv
import json
import os
import random

import numpy as np

# ---------------------------------------------------------------- paths
PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(PKG, "results")
WORK = os.environ.get("TRF_WORK", os.path.join(PKG, "work"))
AUDIO_SRC = os.path.join(WORK, "audio_src")          # downloaded TRF songs (sampled only)
IMAGES = os.path.join(WORK, "images")                 # rendered PNGs per protocol/fold/split
MODELS = os.path.join(WORK, "models")                 # trained weights
LOGS = os.path.join(WORK, "logs")                     # training logs, histories, yield logs
TMP = os.path.expanduser("~/trf_tmp")                 # transient WAVs (WSL ext4, deleted after use)
KAGGLE_SLUG = "suryamajumder/thaat-and-raga-forest-trf-dataset"
KAGGLE_ROOT = "Thaat and Raga Forest (TRF) Dataset"
SONG_LIST = os.path.join(RES, "song_list.csv")

# ---------------------------------------------------------------- settings
CFG = {
    "seed": 42,                                   # protocol
    "songs_per_raga": 5,                          # protocol
    "sampling": "per raga: sorted(file names), random.Random(42).sample(k=5); song_index = draw order",
    "clip_seconds": 30,                           # NB (min_per_split=0.5) / protocol
    "clips_per_song": 5,                          # protocol (team decision 2026-12-03; NB uses all clips)
    "discard_short_final_clip": True,             # protocol (NB keeps it; irrelevant with first-5 rule)
    "wav_format": "ffmpeg -c:a pcm_s16le (channels and sample rate of source kept)",  # protocol
    "sr": 22050,                                  # NB librosa.load default / protocol
    "figure_width_in": 20,                        # NB fig.set_figwidth(20)
    "figure_height_in": 10,                       # NB fig.set_figheight(10)
    "figure_dpi": 100,                            # NB uses matplotlib default (100); fixed explicitly here
    "matplotlib_backend": "Agg",                  # protocol
    "colorbars": False,                           # NB draws none (protocol says include; NB has priority)
    "specshow": {"stft": "x_axis=time, y_axis=log", "mel": "x_axis=time, y_axis=mel",
                 "chroma": "x_axis=time, y_axis=chroma, key=Eb:maj"},  # NB
    "image_size": [256, 256],                     # NB image_dataset_from_directory default / protocol
    "resize_interpolation": "bilinear",           # Keras default (NB)
    "pixel_scaling": "x/255",                     # NB
    "batch_size": 32,                             # NB (image_dataset_from_directory default)
    "crnn": {"filters": [64, 128, 128, 128], "kernel": [3, 3], "activation": "elu",
             "pool": [[2, 2], [4, 2], [4, 2], [4, 2]], "conv_dropout": 0.1,
             "input_batchnorm_axis": 1, "gru_units": [32, 32], "final_dropout": 0.3},  # NB
    "densenet": {"backbone": "DenseNet201 imagenet include_top=False, frozen, called with training=False",
                 "head_dropout": 0.2, "dense_units": 256, "dense_activation": "relu",
                 "input": "0-1 scaled pixels, no densenet.preprocess_input"},  # NB
    "optimizer": "Adam (Keras default lr=0.001)",  # NB 'Adam'
    "loss": "sparse_categorical_crossentropy",
    "class_weight": "sklearn compute_class_weight('balanced') on training labels",
    "max_epochs": 60,                             # NB
    "early_stopping": {"monitor": "val_accuracy", "mode": "max", "min_delta": 0.001,
                       "patience": 5, "start_from_epoch": 5, "restore_best_weights": True},  # NB
    "split_O": "NB: one shuffled dataset (shuffle=True, no seed arg; global seed 42), "
               "train=take(int(0.8*n_batches)), val=take(int(0.1*n_batches)+1), test=take(int(0.1*n_batches)+1)",
    "S4_val": "random 10% of training clips per rotation (np.random.RandomState(42 + k))",
    "train_acc_definition": "accuracy of the restored model on its training set, inference mode (model.evaluate)",
    "val_acc_definition": "val_accuracy at the restored (best) epoch from the Keras history",
    "precision": "float32",
}


def save_config():
    with open(os.path.join(RES, "config.json"), "w") as f:
        json.dump(CFG, f, indent=2)


def set_seed(seed=CFG["seed"]):
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def gpu_memory_growth():
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)


# ---------------------------------------------------------------- song list
def read_song_list():
    with open(SONG_LIST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["song_index"] = int(r["song_index"])
        r["n_clips"] = int(r["n_clips"]) if r.get("n_clips") not in (None, "") else None
    return rows


def thaat_names(rows):
    return sorted({r["thaat"] for r in rows})


def raga_names(rows, thaat):
    return sorted({r["raga"] for r in rows if r["thaat"] == thaat})


def src_path(row):
    return os.path.join(AUDIO_SRC, row["thaat"], row["raga"], row["song_file"])


def image_name(song_id, clip_id):
    return f"{song_id}__clip{clip_id}.png"


def parse_image_name(path):
    base = os.path.basename(path)[:-4]
    song_id, clip = base.split("__clip")
    return song_id, int(clip)
