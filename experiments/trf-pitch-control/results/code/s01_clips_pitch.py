"""Step 1: verify hashes, re-create the Majumder clips, extract predominant pitch and tonic per song.

Usage: python s01_clips_pitch.py [n_workers] [song_id ...]
  - SHA-256 of every source file is checked against song_list.csv first; any mismatch stops the run.
  - Each song: ffmpeg -> 16-bit PCM WAV (same command as reference_code/majumder), pydub slicing of
    clips c = 0..4 exactly as s02_images.py (short clips discarded, only c < n_clips kept), then
    Essentia MonoLoader(44100) -> EqualLoudness -> PredominantPitchMelodia(2048, 196) on the full song,
    and TonicIndianArtMusic (defaults) on the full song.
Writes pitch/<song_id>.npy ([time_s, f0_hz], float64), cache/song_meta/<song_id>.json; after all songs,
tonics.csv (experiment folder and results/) and cache/clips_audio.csv. Resumable: finished songs are skipped.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from common import CACHE, CFG, PITCH_DIR, RES, TMP, TONICS_ROOT, read_song_list, src_path

META_DIR = os.path.join(CACHE, "song_meta")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_song(row):
    import essentia
    import essentia.standard as es
    from pydub import AudioSegment

    essentia.log.infoActive = False
    t0 = time.time()
    sid = row["song_id"]
    work = os.path.join(TMP, f"{os.getpid()}_{sid}")
    os.makedirs(work, exist_ok=True)
    full_wav = os.path.join(work, "full.wav")
    # identical to reference_code/majumder/s02_images.py process_song()
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src_path(row),
                    "-c:a", "pcm_s16le", full_wav], check=True)
    with wave.open(full_wav) as w:
        wav_sr, wav_ch, wav_frames = w.getframerate(), w.getnchannels(), w.getnframes()

    # ---- clips, exactly as s02_images.py (pydub slicing in ms; short clips discarded)
    audio = AudioSegment.from_wav(full_wav)
    clip_ms = CFG["clip_seconds"] * 1000
    clips, full_clip_ids = [], []
    for c in range(5):
        seg = audio[c * clip_ms:(c + 1) * clip_ms]
        if len(seg) < clip_ms:
            continue
        full_clip_ids.append(c)
        if c < row["n_clips"]:
            clips.append({"song_id": sid, "clip_id": c, "clip_ms": len(seg),
                          "clip_frames": int(seg.frame_count()),
                          "clip_pcm_md5": hashlib.md5(seg.raw_data).hexdigest()})
    del audio

    # ---- pitch and tonic on the full song
    x = es.MonoLoader(filename=full_wav, sampleRate=CFG["sr"])()
    shutil.rmtree(work, ignore_errors=True)
    x_eq = es.EqualLoudness(sampleRate=CFG["sr"])(x)
    f0, conf = es.PredominantPitchMelodia(frameSize=CFG["frame_size"], hopSize=CFG["hop_size"],
                                          sampleRate=CFG["sr"])(x_eq)
    del x_eq
    tonic = float(es.TonicIndianArtMusic(sampleRate=CFG["sr"])(x))
    f0 = np.asarray(f0, dtype=np.float64)
    t = np.arange(len(f0), dtype=np.float64) * CFG["hop_size"] / CFG["sr"]
    os.makedirs(PITCH_DIR, exist_ok=True)
    np.save(os.path.join(PITCH_DIR, f"{sid}.npy"), np.column_stack([t, f0]))

    meta = {"song_id": sid, "tonic_hz": tonic, "n_frames": int(len(f0)),
            "n_voiced_frames": int((f0 >= CFG["min_pitch_hz"]).sum()),
            "voiced_fraction": float((f0 >= CFG["min_pitch_hz"]).mean()),
            "n_samples_44k": int(len(x)), "wav_sr": wav_sr, "wav_channels": wav_ch,
            "wav_frames": wav_frames, "full_clip_ids": full_clip_ids, "n_clips_listed": row["n_clips"],
            "clips": clips, "runtime_s": round(time.time() - t0, 1)}
    os.makedirs(META_DIR, exist_ok=True)
    with open(os.path.join(META_DIR, f"{sid}.json"), "w") as f:
        json.dump(meta, f)
    return sid, meta["runtime_s"]


def main():
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    only = set(sys.argv[2:])
    rows = read_song_list()
    assert len(rows) == 305, len(rows)

    # ---- hash check: stop on any mismatch
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        digests = list(ex.map(sha256, [src_path(r) for r in rows]))
    bad = [(r["song_id"], src_path(r)) for r, d in zip(rows, digests) if d != r["sha256"]]
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, "hash_check.json"), "w") as f:
        json.dump({"n_files": len(rows), "n_match": len(rows) - len(bad), "mismatches": bad,
                   "runtime_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"hash check: {len(rows) - len(bad)}/{len(rows)} match ({time.time() - t0:.0f}s)", flush=True)
    if bad:
        sys.exit(f"STOP: SHA-256 mismatch: {bad}")

    todo = [r for r in rows if (not only or r["song_id"] in only)
            and not os.path.exists(os.path.join(META_DIR, f"{r['song_id']}.json"))]
    todo.sort(key=lambda r: -float(r["duration_s"]))      # longest first (memory/scheduling)
    print(f"{len(todo)} songs to process with {n_workers} workers", flush=True)
    t1 = time.time()
    # multiprocessing.Pool replaces retired workers; ProcessPoolExecutor(max_tasks_per_child=4) deadlocked
    # once every worker had retired (runs of 2026-12-03 stopped after exactly n_workers*4 songs).
    with Pool(n_workers, maxtasksperchild=4) as pool:
        for i, (sid, rt) in enumerate(pool.imap_unordered(process_song, todo), 1):
            print(f"{i}/{len(todo)} {sid} {rt}s  elapsed {time.time() - t1:.0f}s", flush=True)
    if only:
        return

    # ---- collect: tonics.csv and the clip index
    metas = [json.load(open(os.path.join(META_DIR, f"{r['song_id']}.json"))) for r in rows]
    for path in (TONICS_ROOT, os.path.join(RES, "tonics.csv")):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["song_id", "tonic_hz", "voiced_fraction"])
            for m in metas:
                w.writerow([m["song_id"], repr(m["tonic_hz"]), repr(m["voiced_fraction"])])
    clips = [c for m in metas for c in m["clips"]]
    with open(os.path.join(CACHE, "clips_audio.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(clips[0]))
        w.writeheader()
        w.writerows(clips)
    mism = [(m["song_id"], len(m["full_clip_ids"]), m["n_clips_listed"]) for m in metas
            if min(len(m["full_clip_ids"]), 5) != m["n_clips_listed"]]
    print("clips:", len(clips), "| songs whose full-clip count differs from song_list n_clips:", mism)
    if len(clips) != 1488:
        sys.exit(f"STOP: clip count {len(clips)} != 1488")


if __name__ == "__main__":
    main()
