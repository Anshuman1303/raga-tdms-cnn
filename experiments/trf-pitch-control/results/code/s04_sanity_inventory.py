"""Step 4: sanity statistics and the factual label inventory.

Writes sanity_distribution.csv, sanity_flagged_songs.csv, no_tdms_clips.csv, label_inventory.csv,
label_name_overlaps.csv, duplicates.csv, clip_check.csv.
"""
import collections
import csv
import itertools
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from common import CACHE, CFG, KAGGLE_LIST, RES, read_song_list

rows = read_song_list()
songs = pd.DataFrame(rows)
ton = pd.read_csv(os.path.join(RES, "tonics.csv"))
songs = songs.merge(ton, on="song_id")
assert len(songs) == 305

# ---------------- distributions
q = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
dist = []
for col in ("tonic_hz", "voiced_fraction"):
    x = songs[col].values
    dist.append({"quantity": col, "n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                 **{f"q{int(p * 100):02d}": float(np.quantile(x, p)) for p in q}})
pd.DataFrame(dist).to_csv(os.path.join(RES, "sanity_distribution.csv"), index=False)

lo, hi = CFG["tonic_range_hz"]
flag = songs[(songs.voiced_fraction < CFG["voiced_flag_below"]) | (songs.tonic_hz < lo) | (songs.tonic_hz > hi)].copy()
flag["reason"] = [";".join(([f"voiced_fraction<{CFG['voiced_flag_below']}"] if vf < CFG["voiced_flag_below"] else [])
                           + ([f"tonic outside {lo}-{hi} Hz"] if (t < lo or t > hi) else []))
                  for vf, t in zip(flag.voiced_fraction, flag.tonic_hz)]
flag[["song_id", "thaat", "raga", "song_file", "tonic_hz", "voiced_fraction", "reason"]].to_csv(
    os.path.join(RES, "sanity_flagged_songs.csv"), index=False)

idx = pd.read_csv(os.path.join(RES, "clips_index.csv"))
info = pd.read_csv(os.path.join(RES, "tdms_clip_info.csv"))
bad = idx[idx.tdms_ok == 0].merge(info[["song_id", "clip_id", "n_pairs_kept"]], on=["song_id", "clip_id"])
bad.to_csv(os.path.join(RES, "no_tdms_clips.csv"), index=False)

# ---------------- clip re-creation check (count, lengths) from step 1
ca = pd.read_csv(os.path.join(CACHE, "clips_audio.csv"))
hc = json.load(open(os.path.join(CACHE, "hash_check.json")))
metas = [json.load(open(os.path.join(CACHE, "song_meta", f"{r['song_id']}.json"))) for r in rows]
mism = [m["song_id"] for m in metas if min(len(m["full_clip_ids"]), 5) != m["n_clips_listed"]]
pd.DataFrame([{"n_songs": len(rows), "n_sha256_match": hc["n_files"] - len(hc["mismatches"]),
               "n_clips": len(ca), "n_clips_expected": 1488, "all_clips_30000_ms": bool((ca.clip_ms == 30000).all()),
               "n_songs_fullclip_count_differs_from_song_list": len(mism),
               "n_songs_resampled_to_44100": int(sum(m["wav_sr"] != 44100 for m in metas)),
               "wav_sample_rates": ";".join(sorted({str(m["wav_sr"]) for m in metas})),
               "wav_channel_counts": ";".join(sorted({str(m["wav_channels"]) for m in metas}))}]).to_csv(
    os.path.join(RES, "clip_check.csv"), index=False)

# ---------------- label inventory from the full Kaggle listing
kl = pd.read_csv(KAGGLE_LIST)
parts = kl.path.str.split("/", expand=True)
assert parts.shape[1] == 4
kl["thaat"], kl["raga"] = parts[1], parts[2]
inv = kl.groupby(["thaat", "raga"]).size().rename("n_songs").reset_index()
samp = songs.groupby(["thaat", "raga"]).size().rename("n_sampled").reset_index()
inv = inv.merge(samp, on=["thaat", "raga"], how="left").fillna({"n_sampled": 0})
inv["n_sampled"] = inv.n_sampled.astype(int)
inv.to_csv(os.path.join(RES, "label_inventory.csv"), index=False)


def words(name):
    return set(re.sub(r"[^\w\s]", " ", name.lower()).split())


ov = []
for th, g in inv.groupby("thaat"):
    for a, b in itertools.combinations(sorted(g.raga), 2):
        shared = words(a) & words(b)
        if shared:
            ov.append({"thaat": th, "raga_a": a, "raga_b": b, "shared_words": " ".join(sorted(shared))})
pd.DataFrame(ov, columns=["thaat", "raga_a", "raga_b", "shared_words"]).to_csv(
    os.path.join(RES, "label_name_overlaps.csv"), index=False)

# exact duplicates among the sampled files (SHA-256 from song_list.csv; the Majumder run's check)
groups = collections.defaultdict(list)
for r in rows:
    groups[r["sha256"]].append(r)
dup = [{"group": gi, "song_id": r["song_id"], "path": f"{r['thaat']}/{r['raga']}/{r['song_file']}",
        "song_index": r["song_index"], "sha256": h}
       for gi, (h, g) in enumerate((h, g) for h, g in groups.items() if len(g) > 1) for r in g]
pd.DataFrame(dup).to_csv(os.path.join(RES, "duplicates.csv"), index=False)
print("flagged:", len(flag), "| no-TDMS clips:", len(bad), "| inventory rows:", len(inv),
      "| overlaps:", len(ov), "| duplicate groups:", len({d['group'] for d in dup}))
