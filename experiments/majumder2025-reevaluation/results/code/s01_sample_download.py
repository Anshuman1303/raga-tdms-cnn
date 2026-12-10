"""Step 1: list TRF on Kaggle, sample 5 songs per raga, download them, hash them, count clips.

Writes results/song_list.csv and work/meta/kaggle_file_list.csv.
Needs KAGGLE_CONFIG_DIR pointing at the folder holding kaggle.json (the token is never read here).
"""
import collections
import csv
import hashlib
import os
import random
import shutil
import subprocess
import sys
import wave
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (AUDIO_SRC, CFG, KAGGLE_ROOT, KAGGLE_SLUG, SONG_LIST, TMP, WORK,
                    save_config)


def list_files(api):
    rows, tok = [], None
    while True:
        r = api.dataset_list_files(KAGGLE_SLUG, page_token=tok, page_size=200)
        rows += [(f.name, f.total_bytes) for f in r.files]
        tok = r.next_page_token
        if not tok:
            return rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_wav(src, dst):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src,
                    "-c:a", "pcm_s16le", dst], check=True)


def probe(src):
    n, dur = n_full_clips(src)
    return n, dur, sha256(src)


def n_full_clips(src):
    os.makedirs(TMP, exist_ok=True)
    tmp = os.path.join(TMP, f"probe_{os.getpid()}.wav")
    to_wav(src, tmp)
    with wave.open(tmp) as w:
        dur_ms = w.getnframes() * 1000 // w.getframerate()
    os.remove(tmp)
    full = dur_ms // (CFG["clip_seconds"] * 1000)
    return min(full, CFG["clips_per_song"]), dur_ms / 1000


def download(api, rel_name, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    fname = os.path.basename(rel_name)
    final = os.path.join(dest_dir, fname)
    if os.path.exists(final):
        return final
    tmp_dir = os.path.join(dest_dir, f".dl_{fname}")        # one private folder per file
    shutil.rmtree(tmp_dir, ignore_errors=True)
    api.dataset_download_file(KAGGLE_SLUG, rel_name, path=tmp_dir, force=True, quiet=True)
    nested = os.path.join(tmp_dir, *rel_name.split("/"))    # the CLI keeps the dataset-relative path
    for cand in (nested, os.path.join(tmp_dir, fname)):
        if os.path.exists(cand):
            os.replace(cand, final)
            break
    else:
        for z in (nested + ".zip", os.path.join(tmp_dir, fname + ".zip")):
            if os.path.exists(z):
                with zipfile.ZipFile(z) as zf:
                    zf.extract(zf.namelist()[0], tmp_dir)
                    os.replace(os.path.join(tmp_dir, zf.namelist()[0]), final)
                break
    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not os.path.exists(final):
        raise RuntimeError(f"download failed: {rel_name}")
    return final


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    save_config()

    files = list_files(api)
    os.makedirs(os.path.join(WORK, "meta"), exist_ok=True)
    with open(os.path.join(WORK, "meta", "kaggle_file_list.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes"])
        w.writerows(files)

    per_raga = collections.defaultdict(list)
    for name, _ in files:
        parts = name.split("/")
        assert len(parts) == 4 and parts[0] == KAGGLE_ROOT, name
        per_raga[(parts[1], parts[2])].append(parts[3])

    thaats = sorted({t for t, _ in per_raga})
    short = [(k, len(v)) for k, v in per_raga.items() if len(v) < CFG["songs_per_raga"]]
    if short:
        sys.exit(f"STOP: ragas with fewer than {CFG['songs_per_raga']} songs: {short}")

    out = []
    for ti, thaat in enumerate(thaats):
        ragas = sorted(r for t, r in per_raga if t == thaat)
        for ri, raga in enumerate(ragas):
            pool = sorted(per_raga[(thaat, raga)])
            picked = random.Random(CFG["seed"]).sample(pool, CFG["songs_per_raga"])
            for si, song_file in enumerate(picked):
                out.append({"thaat": thaat, "raga": raga, "song_index": si, "song_file": song_file,
                            "song_id": f"t{ti:02d}r{ri:02d}s{si}"})

    # download in parallel (one API client per thread), then probe + hash in parallel
    import threading
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    local_api = threading.local()

    def fetch(r):
        if not hasattr(local_api, "api"):
            local_api.api = KaggleApi()
            local_api.api.authenticate()
        rel = "/".join([KAGGLE_ROOT, r["thaat"], r["raga"], r["song_file"]])
        p = download(local_api.api, rel, os.path.join(AUDIO_SRC, r["thaat"], r["raga"]))
        print("downloaded", r["song_id"], flush=True)
        return p

    with ThreadPoolExecutor(8) as ex:
        locals_ = list(ex.map(fetch, out))
    with ProcessPoolExecutor(8) as ex:
        probes = list(ex.map(probe, locals_))
    for r, (n, dur, digest) in zip(out, probes):
        r.update({"n_clips": n, "duration_s": round(dur, 2), "sha256": digest})
        print(r["song_id"], r["thaat"], r["raga"], r["song_file"], n, flush=True)

    with open(SONG_LIST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["thaat", "raga", "song_index", "song_file", "song_id",
                                          "n_clips", "duration_s", "sha256"])
        w.writeheader()
        w.writerows(out)
    print("songs:", len(out), "short songs (<5 clips):",
          [(r["song_id"], r["n_clips"]) for r in out if r["n_clips"] < CFG["clips_per_song"]])


if __name__ == "__main__":
    main()
