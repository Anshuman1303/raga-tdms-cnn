"""Fetch MusicBrainz recording records (with work relations) for every HMD and CMD recording.

One request per recording MBID: https://musicbrainz.org/ws/2/recording/<mbid>?inc=work-rels&fmt=json
At most one request per second. Every response (including 404 errors) is cached as JSON in
work/mb_cache/<mbid>.json; recordings already in the cache are skipped, so the run can be resumed.
Linked works are then fetched once each (work/mb_cache/work_<work_mbid>.json, inc=artist-rels) to
record the work title and its attributes.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error

UA = "raga-composition-check/1.0 ( research script )"
BASE = "https://musicbrainz.org/ws/2/"
_last = [0.0]


def get(url):
    wait = 1.1 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    for attempt in range(6):
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (503, 429):
                time.sleep(5 * (attempt + 1))
                continue
            body = e.read().decode("utf-8", "replace")
            try:
                body = json.loads(body)
            except Exception:
                body = {"raw": body}
            return e.code, body
        except Exception as e:  # network error: back off and retry
            time.sleep(5 * (attempt + 1))
            last_err = repr(e)
    raise RuntimeError(f"failed after retries: {url}")


def fetch(path, url):
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    status, body = get(url)
    rec = {"url": url, "status": status, "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "body": body}
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help=".../compmusic_raga/RagaDataset")
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    mbids = []
    for trad in ("Hindustani", "Carnatic"):
        idx = json.load(open(os.path.join(a.data_root, trad, "_info_", "path_mbid_ragaid.json"), encoding="utf-8"))
        mbids += sorted(idx)
    print(len(mbids), "recordings", flush=True)
    works = set()
    for i, m in enumerate(mbids):
        rec = fetch(os.path.join(a.cache, m + ".json"), f"{BASE}recording/{m}?inc=work-rels&fmt=json")
        if rec["status"] == 200:
            for rel in rec["body"].get("relations", []):
                if rel.get("target-type") == "work" and rel.get("work"):
                    works.add(rel["work"]["id"])
        if i % 50 == 0:
            print(i, m, rec["status"], flush=True)
    print(len(works), "linked works", flush=True)
    for w in sorted(works):
        fetch(os.path.join(a.cache, "work_" + w + ".json"), f"{BASE}work/{w}?inc=artist-rels&fmt=json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
