"""00 - Fast, resumable download of the open-access data.

  compmusic_features  CompMusic raga dataset, features package (3.6 GB, CC BY 4.0):
                      pitch tracks + manually fine-tuned tonics for all 300 Hindustani
                      and 480 Carnatic recordings. Enough for the pitch arm (phase 2)
                      without the access-restricted audio.
  saraga_carnatic     Saraga 1.5 Carnatic (14.4 GB, CC BY-NC-SA 4.0). Too few recordings
                      per raga for 5-fold MIL (96 ragas / 184 tracks), kept for reference.

Zenodo throttles each connection to ~1.2 MB/s but serves byte ranges, so the
zip is fetched in N parallel ranges (~15-20 min instead of 3+ h). Parts are
resumable: re-running continues where it stopped. The assembled zip is checked
against the md5 in mirdata's loader, then mirdata unpacks it and fetches the index.

Usage:
    python 00_download.py                       # CompMusic features package
"""

import argparse
import hashlib
import os
import sys
import threading
import time
import urllib.request

CORPORA = {
    "compmusic_features": dict(
        loader="compmusic_raga", partial=["features"],
        url="https://zenodo.org/records/7278506/files/Indian%20Art%20Music%20Raga%20Recognition%20Dataset%20%28features%29.zip?download=1",
        fname="Indian Art Music Raga Recognition Dataset (features).zip",
        md5="5dfc26dd1c2652ab75a62faec7f45f08", unpacked="RagaDataset",
        home="~/mir_datasets/compmusic_raga"),
    "saraga_carnatic": dict(
        loader="saraga_carnatic", partial=None,
        url="https://zenodo.org/records/4301737/files/saraga1.5_carnatic.zip?download=1",
        fname="saraga1.5_carnatic.zip",
        md5="e4fcd380b4f6d025964cd16aee00273d", unpacked="saraga1.5_carnatic",
        home="~/mir_datasets/saraga_carnatic"),
}


def total_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, start, end, part, progress, idx):
    """Download bytes [start, end] into `part`, resuming from its current size."""
    for attempt in range(20):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        progress[idx] = have
        if start + have > end:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
                    progress[idx] += len(buf)
        except Exception as e:
            print(f"  part {idx}: {e!r}, retrying ({attempt + 1})", flush=True)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"part {idx} failed repeatedly")


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 24), b""):
            h.update(buf)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="compmusic_features", choices=list(CORPORA))
    ap.add_argument("--data-home", default=None, help="default: ~/mir_datasets/<loader>")
    ap.add_argument("--connections", type=int, default=16)
    args = ap.parse_args()
    c = CORPORA[args.corpus]
    URL, MD5 = c["url"], c["md5"]
    args.data_home = os.path.expanduser(args.data_home or c["home"])
    os.makedirs(args.data_home, exist_ok=True)
    zpath = os.path.join(args.data_home, c["fname"])
    unpacked = os.path.join(args.data_home, c["unpacked"])

    if not os.path.isdir(unpacked):
        if not (os.path.exists(zpath) and os.path.getsize(zpath) == total_size(URL)):
            size = total_size(URL)
            n = args.connections
            bounds = [(i * size // n, (i + 1) * size // n - 1) for i in range(n)]
            parts = [f"{zpath}.part{i}" for i in range(n)]
            progress = [0] * n
            threads = [threading.Thread(target=fetch_range, args=(URL, s, e, p, progress, i), daemon=True)
                       for i, ((s, e), p) in enumerate(zip(bounds, parts))]
            print(f"downloading {size / 1e9:.1f} GB over {n} connections", flush=True)
            for t in threads:
                t.start()
            t0, last = time.time(), sum(progress)
            while any(t.is_alive() for t in threads):
                time.sleep(30)
                done = sum(progress)
                rate = (done - last) / 30
                last = done
                eta = (size - done) / rate / 60 if rate > 0 else float("inf")
                print(f"  {done / 1e9:5.2f}/{size / 1e9:.2f} GB  {rate / 1e6:5.1f} MB/s  eta {eta:5.1f} min",
                      flush=True)
            for (s, e), p in zip(bounds, parts):
                if os.path.getsize(p) != e - s + 1:
                    sys.exit(f"incomplete part {p}; re-run to resume")
            with open(zpath, "wb") as out:
                for p in parts:
                    with open(p, "rb") as f:
                        while buf := f.read(1 << 24):
                            out.write(buf)
            for p in parts:
                os.remove(p)
            print(f"assembled in {(time.time() - t0) / 60:.1f} min", flush=True)

        print("verifying md5 ...", flush=True)
        got = md5sum(zpath)
        if got != MD5:
            sys.exit(f"md5 mismatch ({got} != {MD5}); delete {zpath} and re-run")

    # mirdata finds the verified zip, skips the download, unpacks it and fetches the index
    import mirdata
    ds = mirdata.initialize(c["loader"], data_home=args.data_home)
    ds.download(partial_download=c["partial"], cleanup=True)
    print(f"DOWNLOAD_DONE -> {args.data_home}", flush=True)


if __name__ == "__main__":
    main()
