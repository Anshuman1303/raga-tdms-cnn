"""01 - Feature extraction.

Reads the CompMusic raga dataset via mirdata, cuts each recording into
non-overlapping 30 s chunks (final partial chunk dropped, opening kept), and
writes one array per recording:

    features/{tradition}/{feature}/{mbid}.npy        (n_chunks, F, 256) float32
    features/{tradition}/{feature}/{mbid}_meta.json

feature = "mel"   -> F = 128  (phase 1)
feature = "pitch" -> F = 120  (phase 2, tonic-normalised 10-cent pitch-class x time)

mirdata API notes (verified against mirdata 1.0.0, compmusic_raga). NOTE: its track
index yields no Hindustani tracks, so tracks are read from the dataset's own
_info_/path_mbid_ragaid.json instead; mirdata is used for download + load_pitch:
  * track_id is "<artist>.<recording>", NOT the MBID -> use track.mbid
  * track.ragaid is a Dunya UUID string (mapped to ints in 02)
  * track.tradition is "hindustani" / "carnatic" (one loader, both traditions)
  * track.tonic_fine_tuned (manually corrected) is preferred over track.tonic
  * track.audio would load at 44.1 kHz stereo -> we call librosa.load ourselves
  * .download() only fetches metadata + features; audio is access-restricted
    (request it at https://zenodo.org/record/7278511, then place it as described
    in directory_structure.txt inside data_home).

Saraga 1.5 (open access, used when the CompMusic audio isn't available):
    python 00_download.py
    python 01_extract_features.py --tradition saraga_carnatic --data-home ~/mir_datasets/saraga_carnatic

Without the audio (open features package only, see 00_download.py):
    python 01_extract_features.py --data-home ~/mir_datasets/compmusic_raga --feature pitch --pitch-source dataset

Usage:
    python 01_extract_features.py --data-home ~/mir_datasets/compmusic_raga --feature mel
    python 01_extract_features.py --data-home ... --feature pitch            # one worker per physical core
"""

import os

# Parallelism comes from one process per core; stop each worker's numeric
# libraries from spawning their own thread pools on top (set before importing
# numpy so spawned workers inherit it).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

SR = 22050
CHUNK_SEC = 30
CHUNK_LEN = SR * CHUNK_SEC
N_TIME = 256

# mel
N_FFT = 2048
MEL_HOP = 1024
N_MELS = 128

# pitch
PYIN_HOP = 256
FMIN, FMAX = 65, 1000
CENTS_PER_BIN = 10
N_PITCH_BINS = 1200 // CENTS_PER_BIN  # 120


def time_pool(X, n_out=N_TIME):
    """Average-pool the time axis (axis 1) of X into n_out near-equal contiguous segments.

    Generalises X.reshape(F, n_out, -1).mean(2) to frame counts that are not a
    multiple of n_out (e.g. 646 mel frames -> 256).
    """
    T = X.shape[1]
    if T < n_out:
        raise ValueError(f"cannot pool {T} frames into {n_out}")
    edges = np.linspace(0, T, n_out + 1).round().astype(int)
    sums = np.add.reduceat(X, edges[:-1], axis=1)
    return sums / np.diff(edges)[None, :]


def mel_chunk(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=MEL_HOP, n_mels=N_MELS
    )
    X = librosa.power_to_db(mel)  # (128, 646)
    X = time_pool(X)
    return (X - X.mean()) / (X.std() + 1e-8)


def pitch_matrix(f0_hz, voiced, tonic_hz):
    """f0 track -> (120, T) one-hot pitch-class matrix -> time-pooled (120, 256).

    Unvoiced frames are all-zero columns, so after pooling each column holds the
    fraction of frames in that segment spent in each 10-cent bin (soft occupancy).
    """
    T = len(f0_hz)
    M = np.zeros((N_PITCH_BINS, T), dtype=np.float32)
    ok = voiced & np.isfinite(f0_hz) & (f0_hz > 0)
    cents = 1200 * np.log2(f0_hz[ok] / tonic_hz)
    cents = np.mod(cents, 1200)  # fold to one octave
    bins = np.clip(np.floor(cents / CENTS_PER_BIN).astype(int), 0, N_PITCH_BINS - 1)
    M[bins, np.flatnonzero(ok)] = 1.0
    return time_pool(M)


def pitch_chunk_pyin(y, tonic_hz):
    f0, voiced, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, hop_length=PYIN_HOP)
    return pitch_matrix(f0, voiced, tonic_hz)


def exists(path):
    return path is not None and os.path.exists(path)


def audio_duration(path):
    try:
        return sf.info(path).duration
    except Exception:
        return librosa.get_duration(path=path)


def iter_audio_chunks(path):
    """Yield consecutive full 30 s mono chunks at SR; the final partial chunk is dropped.

    Streams from disk one chunk at a time, so peak memory is ~70 MB regardless of
    recording length (loading a 60-min 44.1 kHz stereo mp3 whole peaks at ~2.6 GB,
    which multiplied by one worker per core exhausts 16 GB of RAM).
    """
    try:
        f = sf.SoundFile(path)
    except Exception:  # format libsndfile can't read -> fall back to a whole-file load
        y, _ = librosa.load(path, sr=SR, mono=True)
        for i in range(len(y) // CHUNK_LEN):
            yield y[i * CHUNK_LEN:(i + 1) * CHUNK_LEN]
        return
    with f:
        block = f.samplerate * CHUNK_SEC
        while True:
            x = f.read(block, dtype="float32", always_2d=True)
            if len(x) < block:
                return
            y = x.mean(axis=1)
            if f.samplerate != SR:
                y = librosa.resample(y, orig_sr=f.samplerate, target_sr=SR, res_type="soxr_hq")
            yield librosa.util.fix_length(y, size=CHUNK_LEN)


def process_track(task, out_dir, feature, pitch_source, overwrite):
    mbid = task["mbid"]
    npy_path = os.path.join(out_dir, f"{mbid}.npy")
    meta_path = os.path.join(out_dir, f"{mbid}_meta.json")
    if not overwrite and os.path.exists(npy_path) and os.path.exists(meta_path):
        return mbid, "skipped"

    have_audio = exists(task["audio_path"])
    duration = audio_duration(task["audio_path"]) if have_audio else None
    feats = []
    if feature == "mel":
        for y in iter_audio_chunks(task["audio_path"]):
            feats.append(mel_chunk(y))
    elif pitch_source == "pyin":
        for y in iter_audio_chunks(task["audio_path"]):
            feats.append(pitch_chunk_pyin(y, task["tonic_hz"]))
    else:  # dataset-provided predominant pitch (Melodia-style, handles accompaniment)
        import importlib
        f0 = importlib.import_module(f"mirdata.datasets.{task['loader']}").load_pitch(task["pitch_path"])
        times, freqs = f0.times, f0.frequencies
        if duration is None:  # features-only mode: the pitch track spans the whole recording
            duration = float(times[-1] + (times[1] - times[0]))
        for i in range(int(duration // CHUNK_SEC)):  # drop final partial chunk
            m = (times >= i * CHUNK_SEC) & (times < (i + 1) * CHUNK_SEC)
            feats.append(pitch_matrix(freqs[m], freqs[m] > 0, task["tonic_hz"]))

    if not feats:
        return mbid, "too short"
    starts = [i * CHUNK_SEC for i in range(len(feats))]
    X = np.stack(feats).astype(np.float32)
    np.save(npy_path, X)
    meta = {
        "mbid": mbid,
        "track_id": task["track_id"],
        "raga_id": task["raga_id"],
        "raga_name": task["raga_name"],
        "tradition": task["tradition"],
        "tonic_hz": task["tonic_hz"],
        "duration": duration,
        "chunk_sec": CHUNK_SEC,
        "chunk_start_times": starts,
        "audio_path": task["audio_path"] if have_audio else None,
        "feature": feature,
        "pitch_source": pitch_source if feature == "pitch" else None,
        "shape": list(X.shape),
        "artist": task.get("artist"),
        "album": task.get("album"),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    return mbid, f"ok {X.shape}"


def physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or 1
    except ImportError:
        return max(1, (os.cpu_count() or 2) // 2)


def safe_process(*args):
    try:
        return process_track(*args)
    except Exception:
        return args[0]["mbid"], "ERROR\n" + traceback.format_exc()


SARAGA = ("saraga_carnatic", "saraga_hindustani")


def build_tasks_saraga(data_home, corpus, feature, pitch_source):
    """Saraga 1.5 (open access). Rāga labels live in each track's metadata json
    ('raaga' for Carnatic, 'raags' for Hindustani). Tracks with more than one rāga
    (e.g. rāgamālikā) or no tonic annotation are skipped, so the mel and pitch runs
    use exactly the same recordings."""
    import mirdata

    ds = mirdata.initialize(corpus, data_home=data_home)
    tradition = corpus.split("_")[1]
    tasks, missing = [], []
    for tid, tr in ds.load_tracks().items():
        if not exists(tr.audio_path):
            missing.append((tid, "audio"))
            continue
        if not exists(tr.ctonic_path):
            missing.append((tid, "tonic"))
            continue
        if feature == "pitch" and pitch_source == "dataset" and not exists(tr.pitch_path):
            missing.append((tid, "pitch"))
            continue
        meta = tr.metadata or {}
        ragas = meta.get("raaga") or meta.get("raags") or []
        ids = {r.get("uuid") or r.get("name") for r in ragas}
        if len(ids) != 1:
            missing.append((tid, f"{len(ids)} ragas"))
            continue
        r = ragas[0]
        tasks.append({
            "track_id": tid,
            "mbid": meta.get("mbid") or tid,
            "raga_id": r.get("uuid") or r.get("name"),
            "raga_name": r.get("common_name") or r.get("name"),
            "tradition": tradition,
            "tonic_hz": float(tr.tonic),
            "audio_path": tr.audio_path,
            "pitch_path": tr.pitch_path,
            "loader": corpus,
            "artist": ((meta.get("album_artists") or meta.get("artists") or [{}])[0].get("name")
                       or tid.split("_")[0]),
            "album": ((meta.get("concert") or meta.get("release") or [{}])[0].get("title")
                      or os.path.basename(os.path.dirname(os.path.dirname(tr.audio_path)))),
        })
    return tasks, missing


def build_tasks(data_home, tradition, feature, pitch_source):
    import mirdata

    if tradition in SARAGA:
        return build_tasks_saraga(data_home, tradition, feature, pitch_source)
    return build_tasks_compmusic(data_home, tradition, feature, pitch_source)


def resolve(root, rel, ext):
    """Locate root/rel+ext on disk. Archive paths may contain ':' etc., which get
    replaced by '_' when unzipped on Windows (only sanitise rel, never the drive
    letter in root); fall back to searching the raga dir by file name."""
    import glob
    import re
    for cand in (rel, re.sub(r'[:*?"<>|]', "_", rel)):
        if os.path.exists(os.path.join(root, cand + ext)):
            return os.path.join(root, cand + ext)
    parts = rel.split("/")
    hits = glob.glob(os.path.join(root, *parts[:4], "**", glob.escape(parts[-1]) + ext), recursive=True)
    return hits[0] if len(hits) == 1 else None


def build_tasks_compmusic(data_home, tradition, feature, pitch_source):
    """Read the dataset's own _info_/path_mbid_ragaid.json rather than mirdata's
    track index: mirdata 1.0.0's index only yields 477 Carnatic tracks and no
    Hindustani ones (verified), while _info_ lists all 300 + 480 recordings."""
    info = os.path.join(data_home, "RagaDataset", tradition.capitalize(), "_info_")
    with open(os.path.join(info, "path_mbid_ragaid.json"), encoding="utf-8") as f:
        recs = json.load(f)
    with open(os.path.join(info, "ragaId_to_ragaName_mapping.json"), encoding="utf-8") as f:
        raga_names = json.load(f)

    features_only = feature == "pitch" and pitch_source == "dataset"
    tasks, missing = [], []
    for rec in recs.values():
        rel = rec["path"]  # RagaDataset/<Trad>/audio/<ragaid>/<artist>/<album>/<name>
        feat_rel = rel.replace("/audio/", "/features/", 1)
        audio = resolve(data_home, rel, ".mp3")
        tonic_path = resolve(data_home, feat_rel, ".tonicFine") or resolve(data_home, feat_rel, ".tonic")
        pitch_path = resolve(data_home, feat_rel, ".pitchSilIntrpPP")
        tid = rec["mbid"]
        if audio is None and not features_only:
            missing.append((tid, "audio"))
            continue
        if feature == "pitch" and tonic_path is None:
            missing.append((tid, "tonic"))
            continue
        if features_only and pitch_path is None:
            missing.append((tid, "pitchSilIntrpPP"))
            continue
        with open(tonic_path) as f:
            tonic = float(f.read().split()[0])
        tasks.append({
            "track_id": tid,
            "mbid": rec["mbid"],
            "raga_id": rec["ragaid"],
            "raga_name": raga_names[rec["ragaid"]],
            "tradition": tradition,
            "tonic_hz": tonic,
            "audio_path": audio,
            "pitch_path": pitch_path,
            "loader": "compmusic_raga",
            "artist": rel.split("/")[4],
            "album": rel.split("/")[4] + "/" + rel.split("/")[5],  # release; best proxy for a session
        })
    return tasks, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-home", required=True, help="mirdata data_home of the chosen corpus")
    ap.add_argument("--tradition", default="hindustani",
                    choices=["hindustani", "carnatic", "saraga_carnatic", "saraga_hindustani"],
                    help="hindustani/carnatic: CompMusic raga dataset (audio on request); "
                         "saraga_*: Saraga 1.5 (open access, fetch with 00_download.py)")
    ap.add_argument("--feature", default="mel", choices=["mel", "pitch"])
    ap.add_argument("--pitch-source", default="pyin", choices=["pyin", "dataset"],
                    help="pyin: run librosa.pyin on audio (slow, monophonic tracker). "
                         "dataset: use the dataset's post-processed predominant pitch.")
    ap.add_argument("--out", default="features")
    ap.add_argument("--workers", type=int, default=physical_cores(),
                    help="default: physical cores (hyperthreads give no extra pyin throughput)")
    ap.add_argument("--download", action="store_true",
                    help="download metadata/features (audio must be requested separately)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="process only N tracks (smoke test)")
    args = ap.parse_args()

    if args.download:
        import mirdata
        name = args.tradition if args.tradition in SARAGA else "compmusic_raga"
        mirdata.initialize(name, data_home=args.data_home).download()

    out_dir = os.path.join(args.out, args.tradition, args.feature)
    os.makedirs(out_dir, exist_ok=True)

    tasks, missing = build_tasks(args.data_home, args.tradition, args.feature, args.pitch_source)
    print(f"{len(tasks)} {args.tradition} tracks to process, {len(missing)} skipped for missing files")
    for tid, what in missing[:10]:
        print(f"  missing {what}: {tid}")
    if len(missing) > 10:
        print(f"  ... and {len(missing) - 10} more")
    if args.limit:
        tasks = tasks[:args.limit]
    # longest recordings first, so a 90-min recording doesn't start last and
    # leave every other core idle while it finishes
    tasks.sort(key=lambda t: os.path.getsize(t["audio_path"] if exists(t["audio_path"]) else t["pitch_path"]),
               reverse=True)
    print(f"{args.workers} workers")

    errors = []
    job = (out_dir, args.feature, args.pitch_source, args.overwrite)
    if args.workers <= 1:
        results = (safe_process(t, *job) for t in tasks)
        for mbid, status in tqdm(results, total=len(tasks)):
            if status.startswith("ERROR") or status == "too short":
                errors.append((mbid, status))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(safe_process, t, *job) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs)):
                mbid, status = fut.result()
                if status.startswith("ERROR") or status == "too short":
                    errors.append((mbid, status))

    for mbid, status in errors:
        print(f"[{mbid}] {status}")
    print(f"done: {len(tasks) - len(errors)} ok/skipped, {len(errors)} failed -> {out_dir}")


if __name__ == "__main__":
    main()
