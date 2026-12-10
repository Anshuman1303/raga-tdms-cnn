"""Protocols S4 / S3: one rotation = one fresh thaat CRNN + one fresh DenseNet201 per thaat.

Usage: python s04_protocol_S.py <S4|S3> <fold>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import IMAGES, gpu_memory_growth, raga_names, read_song_list, thaat_names
from trainlib import run_disjoint_job


def main():
    protocol, fold = sys.argv[1], int(sys.argv[2])
    gpu_memory_growth()
    rows = read_song_list()
    base = os.path.join(IMAGES, protocol, f"k{fold}")
    run_disjoint_job(protocol, fold, base, "thaat", None, thaat_names(rows))
    for t in thaat_names(rows):
        run_disjoint_job(protocol, fold, base, "raga", t, raga_names(rows, t))


if __name__ == "__main__":
    main()
