"""Composition identity for every HMD and CMD recording.

Inputs
  - the dataset index (_info_/path_mbid_ragaid.json, ragaId_to_ragaName_mapping.json) of each tradition;
  - the cached MusicBrainz responses written by c01_fetch_musicbrainz.py (or the compact extract
    musicbrainz_extract.json written by this script, for offline re-runs).

Composition keys per recording
  - "mb:<work mbid>" for every work linked to the recording on MusicBrainz (any recording-work relation),
    except works whose title is generic (see below);
  - title keys, scoped to the raga: the folder title of the recording and the title of every linked work
    are split into segments (" and ", "__", " - ", ",", ":" and brackets), each segment is normalised and
    generic segments (raga names, form and tala words, track numbers, "Alap", "Tarana", "Varnam",
    "Tillana", "Ragam Tanam Pallavi" and so on) are dropped. Two normalisation levels are kept:
      strict   - lower case, diacritics stripped, every non-letter removed (so spacing and punctuation
                 do not matter);
    In HMD, raga-name words are also removed from the key (titles routinely carry the raga name).
      phonetic - strict, then the letter h removed, doubled letters collapsed, ee->i, oo->u, w->v,
                 z->j, q->k, and a word-final a removed (common transliteration variants).
Outputs (written to --out)
  recording_works.csv, title_matches_for_review.csv, near_title_candidates.csv,
  musicbrainz_extract.json (when built from the cache).
"""
import argparse, difflib, glob, itertools, json, os, re, unicodedata
import pandas as pd

TRADS = {"hmd": "Hindustani", "cmd": "Carnatic"}

# Words that describe form, tempo, tala, section or track and do not name a composition.
FORM_WORDS = """
raga raag rag ragam raagam raga khayal khyal kheyal bandish bandishes drut vilambit vilambhit vlambit viambit
madhya madhyalaya laya teental teentaal tintal teen taal tal tala ektal ektaal ek iaal jhaptal jhaptaal
chaartal chautal dhamar sitarkhani alap alaap aalap aochar bada chhota in and of the with tarana tirwat stuti
bonus track varnam varnnam tillana thillana viruttam shlokam slokam sloka tanam pallavi rtp vocal violin
special note by followed roop part dhrupad thumri bhajan instrumental live concert
""".split()

# Alternative spellings of the raga names of both datasets, as they occur in folder titles.
RAGA_ALIASES = """
ahir bhairav bhairon aahir alahiya alhaiya alahaiya bilawal bilaval bairagi basant vasant bhairav bhoop bhup
bhoopali bhopali bhupali bihag bilaskhani bilashkani bilasakhani todi bageshree bageshri bhageshri bagesri
darbari kanada kanhada kanrha des desh gaud malhar hamsadhwani hansdhwani hamsadhvani jog khamaj kedar
shudha shuddha shudh shuddh sudh lalit lalat madhukauns madhukaunse madhukosh madhuvanti madhuwanti mian
miyan ki malkauns marwa marva marubihag maru puriya pooriya dhanashree dhanashri dhanasri rageshri
raageshree rageshree ragesri miyan yaman kalyan abhogi abhogee shree shri sri sarang saarang
pantuvarali kamavardhani kamavardani kedaragaula kedaragowla
""".split()


def ascii_fold(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def words(s):
    return re.findall(r"[a-z]+", ascii_fold(s).replace("'", ""))


def phon_word(w):
    w = w.replace("h", "")
    w = w.replace("ee", "i").replace("oo", "u").replace("w", "v").replace("z", "j").replace("q", "k")
    w = re.sub(r"(.)\1+", r"\1", w)
    if len(w) > 3 and w.endswith("a"):
        w = w[:-1]
    return w


def split_segments(title):
    t = title.replace("_", " ")
    t = re.sub(r"\s+special\s+note\s+by\s+.*$", "", t, flags=re.I)  # "Balagopala Special Note by <artist>"
    t = re.sub(r"\s+followed\s+by\s+", " | ", t, flags=re.I)
    t = re.sub(r"\(|\)|\[|\]", " | ", t)
    parts = re.split(r"\s{2,}|\s+and\s+|\s+-\s*|\s*-\s+|,|:|\|", t, flags=re.I)
    return [p.strip() for p in parts if p and p.strip()]


class Normaliser:
    def __init__(self, raga_names, drop_raga_words):
        self.drop_raga_words = drop_raga_words
        self.generic = set(FORM_WORDS) | set(RAGA_ALIASES)
        for n in raga_names:
            self.generic |= set(words(n))
        self.generic_phon = {phon_word(w) for w in self.generic}

    def segment_keys(self, seg):
        ws = [w for w in words(seg) if not w.isdigit()]
        rest = [w for w in ws if w not in self.generic and phon_word(w) not in self.generic_phon]
        if not rest:
            return None  # generic segment
        # The key is the segment without form words. In HMD, folder titles routinely carry the raga name
        # ("Raga Basant Piya Sang Kheloon"), so raga-name words are dropped too; in CMD they are kept,
        # because kriti titles often contain words that are also raga names ("Sri", "Sama", "Kapi").
        if self.drop_raga_words:
            kept = rest
        else:
            kept = [w for w in ws if w not in FORM_WORDS]
        strict = "".join(kept)
        phon = "".join(phon_word(w) for w in kept)
        return strict, phon

    def title_keys(self, title):
        out = []
        for seg in split_segments(title):
            k = self.segment_keys(seg)
            if k:
                out.append((seg, k[0], k[1]))
        return out


def load_index(root, ds):
    info = os.path.join(root, TRADS[ds], "_info_")
    idx = json.load(open(os.path.join(info, "path_mbid_ragaid.json"), encoding="utf-8"))
    names = json.load(open(os.path.join(info, "ragaId_to_ragaName_mapping.json"), encoding="utf-8"))
    rows = []
    for k, v in idx.items():
        p = v["path"].split("/")
        if ds == "hmd":
            assert len(p) == 7 and p[6].endswith("_" + v["mbid"]), v["path"]
            title = p[6][: -(len(v["mbid"]) + 1)]
        else:
            assert len(p) == 8 and p[6] == p[7], v["path"]
            title = p[6]
        assert k == v["mbid"] and p[3] == v["ragaid"]
        rows.append(dict(mbid=v["mbid"], dataset=ds, raga_id=v["ragaid"], raga_name=names[v["ragaid"]],
                         artist_id=p[4], album_id=p[4] + "/" + p[5], folder_title=title))
    return pd.DataFrame(rows), names


def build_extract(cache, mbids):
    """Compact extract of the cached responses: recording title, status and linked works."""
    ext = {}
    for m in mbids:
        r = json.load(open(os.path.join(cache, m + ".json"), encoding="utf-8"))
        b = r["body"]
        works = []
        if r["status"] == 200:
            for rel in b.get("relations", []):
                if rel.get("target-type") == "work" and rel.get("work"):
                    w = rel["work"]
                    works.append(dict(work_id=w["id"], work_title=w["title"], work_type=w.get("type"),
                                      relation=rel.get("type"),
                                      attributes=rel.get("attributes", [])))
        ext[m] = dict(status=r["status"], fetched_utc=r["fetched_utc"], recording_title=b.get("title"),
                      length_ms=b.get("length"), works=works)
    wext = {}
    for f in sorted(glob.glob(os.path.join(cache, "work_*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        b = r["body"]
        wid = os.path.basename(f)[5:-5]
        attrs = [dict(type=a.get("type"), value=a.get("value")) for a in b.get("attributes", [])]
        comp = [dict(type=x.get("type"), artist=x.get("artist", {}).get("name"))
                for x in b.get("relations", []) if x.get("target-type") == "artist"]
        wext[wid] = dict(status=r["status"], title=b.get("title"), type=b.get("type"), attributes=attrs,
                         artist_relations=comp)
    return dict(recordings=ext, works=wext)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cache", help="work/mb_cache (raw responses)")
    ap.add_argument("--extract", help="musicbrainz_extract.json; used when --cache is not given")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frames, all_names = [], {}
    for ds in TRADS:
        df, names = load_index(a.data_root, ds)
        frames.append(df)
        all_names[ds] = names
    rec = pd.concat(frames).sort_values(["dataset", "mbid"]).reset_index(drop=True)

    if a.cache:
        ext = build_extract(a.cache, rec.mbid.tolist())
    else:
        ext = json.load(open(a.extract, encoding="utf-8"))
    json.dump(ext, open(os.path.join(a.out, "musicbrainz_extract.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, sort_keys=True)

    rows = []
    for ds in TRADS:
        norm = Normaliser(all_names[ds].values(), drop_raga_words=(ds == "hmd"))
        for r in rec[rec.dataset == ds].itertuples():
            e = ext["recordings"][r.mbid]
            works = e["works"]
            wids = [w["work_id"] for w in works]
            wtitles = [w["work_title"] for w in works]
            t_rec = norm.title_keys(r.folder_title)
            t_work = [k for wt in wtitles for k in norm.title_keys(wt)]
            generic_works = [w["work_title"] for w in works if not norm.title_keys(w["work_title"])]
            # works with a generic title ("Thillana", "Ragam Tanam Pallavi", "<raga> Ragam") do not identify
            # a composition and are not used as keys
            used = [w["work_id"] for w in works if norm.title_keys(w["work_title"])]
            if used:
                source = "musicbrainz"
            elif t_rec:
                source = "title"
            else:
                source = "none"
            strict = sorted({k[1] for k in t_rec + t_work})
            phon = sorted({k[2] for k in t_rec + t_work})
            rows.append(dict(
                mbid=r.mbid, dataset=ds, raga_id=r.raga_id, raga_name=r.raga_name, artist_id=r.artist_id,
                album_id=r.album_id, folder_title=r.folder_title, mb_status=e["status"],
                mb_recording_title=e["recording_title"], n_works=len(wids), work_ids=";".join(wids), work_ids_used=";".join(used),
                work_titles=" ; ".join(wtitles), generic_work_titles=" ; ".join(generic_works),
                source=source,
                title_segments=" ; ".join(k[0] for k in t_rec),
                title_keys_strict=";".join(strict), title_keys_phonetic=";".join(phon)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "recording_works.csv"), index=False, encoding="utf-8")

    # Pairs of recordings (same dataset, same raga) linked by a title key but not by a shared work ID:
    # these are the title-based matches, listed for manual checking.
    pairs, near = [], []
    for (ds, raga), g in out.groupby(["dataset", "raga_id"]):
        g = g.reset_index(drop=True)
        for i, j in itertools.combinations(range(len(g)), 2):
            x, y = g.loc[i], g.loc[j]
            wx = set(filter(None, x.work_ids_used.split(";")))
            wy = set(filter(None, y.work_ids_used.split(";")))
            sx = set(filter(None, x.title_keys_strict.split(";")))
            sy = set(filter(None, y.title_keys_strict.split(";")))
            px = set(filter(None, x.title_keys_phonetic.split(";")))
            py = set(filter(None, y.title_keys_phonetic.split(";")))
            shared_w, shared_s, shared_p = wx & wy, sx & sy, px & py
            if (shared_s or shared_p) and not shared_w:
                pairs.append(dict(dataset=ds, raga_name=x.raga_name, mbid_1=x.mbid, mbid_2=y.mbid,
                                  title_1=x.folder_title, title_2=y.folder_title,
                                  works_1=x.work_titles, works_2=y.work_titles,
                                  artist_1=x.artist_id, artist_2=y.artist_id,
                                  album_1=x.album_id, album_2=y.album_id,
                                  match_level="strict" if shared_s else "phonetic only",
                                  shared_keys=";".join(sorted(shared_s or shared_p)),
                                  both_have_work_links=bool(wx and wy)))
    # Candidate pairs of distinct phonetic title keys within a raga that may name the same composition
    # (similarity >= 0.6, or one key contained in the other with at least 6 letters), for manual review;
    # the pairs judged to be the same composition are listed in manual_equivalences.csv.
    for (ds, raga), g in out.groupby(["dataset", "raga_name"]):
        keys = {}
        for r in g.itertuples():
            for k in r.title_keys_phonetic.split(";"):
                if k:
                    keys.setdefault(k, set()).add(r.mbid)
        for ka, kb in itertools.combinations(sorted(keys), 2):
            if keys[ka] == keys[kb]:
                continue
            sim = difflib.SequenceMatcher(None, ka, kb).ratio()
            contained = (ka in kb or kb in ka) and min(len(ka), len(kb)) >= 6
            if sim >= 0.6 or contained:
                tt = lambda ms: " ; ".join(sorted(set(g.set_index("mbid").loc[sorted(ms), "folder_title"])))
                near.append(dict(dataset=ds, raga_name=raga, key_a=ka, key_b=kb, similarity=round(sim, 3),
                                 contained=contained, recordings_a=";".join(sorted(keys[ka])),
                                 recordings_b=";".join(sorted(keys[kb])), titles_a=tt(keys[ka]),
                                 titles_b=tt(keys[kb])))
    pd.DataFrame(pairs).to_csv(os.path.join(a.out, "title_matches_for_review.csv"), index=False,
                               encoding="utf-8")
    pd.DataFrame(near).to_csv(os.path.join(a.out, "near_title_candidates.csv"), index=False, encoding="utf-8")
    print(out.groupby("dataset").source.value_counts())
    print(len(pairs), "title-key pairs,", len(near), "near pairs")


if __name__ == "__main__":
    main()
