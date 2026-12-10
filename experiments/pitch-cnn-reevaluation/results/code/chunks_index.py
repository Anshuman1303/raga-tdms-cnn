"""Write results/chunks_index.csv (dataset, mbid, n_chunks) from the built chunk
files, in fold-file order, and print per-dataset totals and zero-chunk recordings.
Usage: python chunks_index.py
"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
rows = []
for ds, trad in (("hmd", "hindustani"), ("cmd", "carnatic")):
    with open(os.path.join(ROOT, "reference_folds", f"folds_{ds}.csv"), encoding="utf-8") as f:
        mbids = [r["mbid"] for r in csv.DictReader(f)]
    counts = []
    for m in mbids:
        p = os.path.join(ROOT, "work", "features", trad, "pitch", f"{m}_meta.json")
        n = json.load(open(p))["shape"][0] if os.path.exists(p) else 0
        counts.append(n)
        rows.append([ds, m, n])
    zero = [m for m, n in zip(mbids, counts) if n == 0]
    print(f"{ds}: {len(mbids)} recordings, {sum(counts)} chunks, min {min(counts)} max {max(counts)}, zero-chunk {len(zero)} {zero}")
with open(os.path.join(ROOT, "results", "chunks_index.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dataset", "mbid", "n_chunks"]); w.writerows(rows)
