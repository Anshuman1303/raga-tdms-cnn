"""Step 2: audio -> WAV -> 30 s clips -> stacked STFT/Mel/Chroma PNG, per split directory.

Usage: python s02_images.py <O|S4|S3|PC> [fold]
Output: work/images/<protocol>/<fold or 'x'>/<split>/<thaat>/<raga>/<song_id>__clip<c>.png
Every split (train, val, test, positive control) goes through the same function, process_song().
"""
import csv
import os
import shutil
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib

matplotlib.use("Agg")
import librosa
import librosa.display
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from pydub import AudioSegment

from common import CFG, IMAGES, TMP, image_name, read_song_list, src_path
from splits import get_splits

plt.rcParams["figure.dpi"] = CFG["figure_dpi"]
plt.rcParams["savefig.dpi"] = "figure"
N_WORKERS = int(os.environ.get("RENDER_WORKERS", "10"))   # use ~4 while a training job runs (RAM)


def render_clip(clip_wav, out_png):
    """Image construction, as in the notebook's 'Data Extraction' cell."""
    y, sr = librosa.load(clip_wav, sr=CFG["sr"])
    D = librosa.stft(y)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    M = librosa.feature.melspectrogram(y=y, sr=sr)
    M_db = librosa.power_to_db(M, ref=np.max)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    fig, ax = plt.subplots(nrows=3, ncols=1, sharex=True)
    librosa.display.specshow(S_db, x_axis="time", y_axis="log", ax=ax[0])
    ax[0].set(title="STFT (log scale)")
    librosa.display.specshow(M_db, x_axis="time", y_axis="mel", ax=ax[1])
    ax[1].set(title="Mel Spectrogram")
    librosa.display.specshow(chroma, x_axis="time", y_axis="chroma", key="Eb:maj", ax=ax[2])
    ax[2].set(title="Chromagram")
    for ax_i in ax:
        ax_i.label_outer()
    fig.set_figwidth(CFG["figure_width_in"])
    fig.set_figheight(CFG["figure_height_in"])
    plt.subplots_adjust()
    fig.savefig(out_png)
    plt.close(fig)


def process_song(job):
    """Convert one song, cut its requested clips, render each clip into split_dir."""
    row, clip_ids, split_dir = job
    work = os.path.join(TMP, f"{os.getpid()}_{row['song_id']}")
    os.makedirs(work, exist_ok=True)
    full_wav = os.path.join(work, "full.wav")
    import subprocess
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src_path(row),
                    "-c:a", "pcm_s16le", full_wav], check=True)
    audio = AudioSegment.from_wav(full_wav)
    clip_ms = CFG["clip_seconds"] * 1000
    out_dir = os.path.join(split_dir, row["thaat"], row["raga"])
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for c in clip_ids:
        seg = audio[c * clip_ms:(c + 1) * clip_ms]
        if len(seg) < clip_ms:          # short final clip: discarded
            continue
        clip_wav = os.path.join(work, f"clip{c}.wav")
        seg.export(clip_wav, format="wav")
        out_png = os.path.join(out_dir, image_name(row["song_id"], c))
        render_clip(clip_wav, out_png)
        os.remove(clip_wav)
        made.append(out_png)
    shutil.rmtree(work, ignore_errors=True)
    return made


def cleanse(split_dir):
    """Open every PNG; delete unreadable ones; return the deleted paths."""
    bad = []
    for d, _, files in os.walk(split_dir):
        for f in files:
            p = os.path.join(d, f)
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    im.load()
                assert im.format == "PNG"
            except Exception:
                bad.append(p)
                os.remove(p)
    return bad


def build(protocol, fold=None):
    rows = read_song_list()
    splits = get_splits(rows, protocol, fold)
    base = os.path.join(IMAGES, protocol, "x" if fold is None else f"k{fold}")
    report = {}
    for split, items in splits.items():
        split_dir = os.path.join(base, split)
        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)
        t = time.time()
        jobs = [(r, clips, split_dir) for r, clips in items]
        with Pool(N_WORKERS, maxtasksperchild=4) as pool:
            made = [p for ps in pool.imap_unordered(process_song, jobs) for p in ps]
        bad = cleanse(split_dir)
        expected = sum(len(c) for _, c in items)
        with open(os.path.join(split_dir, "manifest.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path"])
            w.writerows([[os.path.relpath(p, split_dir)] for p in sorted(made) if p not in bad])
        report[split] = (len(made), expected, bad, round(time.time() - t))
        print(f"{protocol} {fold} {split}: {len(made)}/{expected} images, "
              f"{len(bad)} unreadable deleted, {report[split][3]} s", flush=True)
        for b in bad:
            print("  UNREADABLE (deleted):", b)
    return report


if __name__ == "__main__":
    prot = sys.argv[1]
    fold = int(sys.argv[2]) if len(sys.argv) > 2 else None
    build(prot, fold)
