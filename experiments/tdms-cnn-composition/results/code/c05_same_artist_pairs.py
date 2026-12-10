"""Pairs of recordings by the same artist that share a composition key (definition mb_title_reviewed), with
their MusicBrainz recording lengths, to flag possible re-releases of one performance."""
import argparse, itertools, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c03_overlap_accuracy as c3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--works", required=True)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--equivalences", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = pd.read_csv(a.works, dtype=str, keep_default_na=False)
    c3.load_equivalences(a.equivalences, w)
    ext = json.load(open(a.extract, encoding="utf-8"))["recordings"]
    keys = {r.mbid: c3.keyset(r, "mb_title_reviewed") for r in w.itertuples()}
    w = w.set_index("mbid")
    rows = []
    for (ds, artist), g in w.groupby(["dataset", "artist_id"]):
        for x, y in itertools.combinations(sorted(g.index), 2):
            shared = keys[x] & keys[y]
            if not shared:
                continue
            lx, ly = ext[x].get("length_ms"), ext[y].get("length_ms")
            rows.append(dict(dataset=ds, artist_id=artist, raga_name=g.loc[x, "raga_name"], mbid_1=x, mbid_2=y,
                             album_1=g.loc[x, "album_id"], album_2=g.loc[y, "album_id"],
                             title_1=g.loc[x, "folder_title"], title_2=g.loc[y, "folder_title"],
                             length_ms_1=lx, length_ms_2=ly,
                             length_ratio=(min(lx, ly) / max(lx, ly)) if lx and ly else None,
                             shared_keys=";".join(sorted(shared))))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "same_artist_composition_pairs.csv"), index=False)
    print(len(rows), "pairs")


if __name__ == "__main__":
    main()
