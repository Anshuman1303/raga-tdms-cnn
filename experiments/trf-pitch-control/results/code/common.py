"""Shared paths and settings for the TRF pitch-based control (TDMS on the Majumder S4 clips).

Runs inside WSL2 (env ~/envs/trfpitch). Settings marked protocol come from the evaluation protocol; settings marked
REF come from reference_code/ (used unchanged); settings marked OWN are listed in DEVIATIONS.md.
"""
import csv
import os
import sys

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(PKG, "results")
REF_RES = os.path.join(PKG, "reference_results", "majumder")
REF_TDMS = os.path.join(PKG, "reference_code", "tdms")
SONG_LIST = os.path.join(REF_RES, "song_list.csv")
MAJ_PRED = os.path.join(REF_RES, "predictions_clips.csv")
MAJ_SUMMARY = os.path.join(REF_RES, "summary.csv")
TRF_WORK = os.environ.get("TRF_WORK", os.path.join(PKG, "..", "majumder2025-reevaluation", "work"))
AUDIO_SRC = os.path.join(TRF_WORK, "audio_src")      # protocol
KAGGLE_LIST = os.path.join(TRF_WORK, "meta", "kaggle_file_list.csv")
PITCH_DIR = os.path.join(PKG, "pitch")            # protocol: pitch/<song_id>.npy (not in results/)
TONICS_ROOT = os.path.join(PKG, "tonics.csv")     # protocol (copied to results/tonics.csv)
CACHE = os.path.join(PKG, "cache")                # distance matrices etc. (not in results/)
TMP = os.path.expanduser("~/trfpitch_tmp")        # transient WAVs on WSL ext4, deleted after use
LOGS = os.path.join(PKG, "logs")

CFG = {
    "clip_seconds": 30,           # protocol / Majumder CFG
    "sr": 44100,                  # protocol (MonoLoader sampleRate)
    "frame_size": 2048,           # protocol
    "hop_size": 196,              # protocol
    "min_pitch_hz": 60,           # REF tdms_common.MIN_PITCH_HZ
    "seed": 42,                   # REF tdms_common.SEED (1-NN tie rule of 03_evaluate.py)
    "voiced_flag_below": 0.20,    # protocol
    "tonic_range_hz": (80, 400),  # protocol
}

sys.path.insert(0, REF_TDMS)


def read_song_list():
    with open(SONG_LIST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["song_index"] = int(r["song_index"])
        r["n_clips"] = int(r["n_clips"])
    return rows


def src_path(row):
    return os.path.join(AUDIO_SRC, row["thaat"], row["raga"], row["song_file"])
