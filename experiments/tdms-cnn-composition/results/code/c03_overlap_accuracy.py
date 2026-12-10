"""Composition overlap between test and reference recordings, and accuracy on seen vs unseen compositions.

For dataset d, protocol P (D recording-disjoint, E album-grouped, F artist-disjoint) and test fold k, the
reference set is every recording outside fold k (training folds plus validation fold (k + 1) % 5; the
TDMS 1-NN baseline uses all four as its reference set, the trained models use three for training and one
for validation). A test recording is a "seen composition" if it shares a composition key with any
reference recording.

Definitions of a shared composition (all three are reported):
  mb_only          - a shared MusicBrainz work ID within the same raga;
  mb_title_strict  - a shared work ID, or a shared strict title key within the same raga (primary);
  mb_title_phon    - a shared work ID, or a shared phonetic title key within the same raga;
  mb_title_reviewed - as mb_title_phon, with the pairs of phonetic keys listed in manual_equivalences.csv
                     (spelling variants and shortened titles of the same composition, judged by reading
                     the candidate list near_title_candidates.csv) treated as one key.

Accuracy (per dataset, protocol, definition; seen vs not seen):
  - TDMS-CNN clip accuracy: per clip, the mean of `correct` over seeds 42, 142, 242; averaged over clips;
  - TDMS-CNN recording accuracy: "TDMS-CNN, clip majority vote", mean of `correct` over seeds;
  - TDMS 1-NN clip accuracy, MB and MKL (clips without a TDMS count as incorrect, as in the source files).
Comparisons: seen vs not seen (all other test recordings), and seen vs identified unseen (test recordings
with at least one composition key, none shared with the reference set).
Bootstrap: recordings resampled with replacement within each group (seen, not seen), 10,000 draws, a new
numpy.random.default_rng(0) for each (dataset, protocol, definition, metric); clip-level metrics are
recomputed as total correct / total clips of the resampled recordings. 95% percentile intervals.
"""
import argparse, os
import numpy as np
import pandas as pd

DEFS = ["mb_only", "mb_title_strict", "mb_title_phon", "mb_title_reviewed"]
CANON = {}  # (dataset, raga_name, phonetic key) -> canonical key, from manual_equivalences.csv


def load_equivalences(path, works):
    """Union-find over the reviewed pairs of phonetic title keys (same dataset and raga)."""
    known = {}
    for r in works.itertuples():
        for k in r.title_keys_phonetic.split(";"):
            if k:
                known.setdefault((r.dataset, r.raga_name), set()).add(k)
    eq = pd.read_csv(path)
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for r in eq.itertuples():
        for k in (r.key_a, r.key_b):
            assert k in known.get((r.dataset, r.raga_name), set()), (r.dataset, r.raga_name, k)
        a, b = find((r.dataset, r.raga_name, r.key_a)), find((r.dataset, r.raga_name, r.key_b))
        if a != b:
            parent[max(a, b)] = min(a, b)
    for x in list(parent):
        CANON[x] = find(x)
PROTO_COL = {"D": "fold_recording", "E": "fold_album", "F": "fold_artist"}
N_BOOT = 10000


def keyset(row, definition):
    # work IDs are scoped to the raga like the title keys: a composition performed in another raga
    # (one CMD work, "Ekkalathillum", is linked to recordings of two ragas) does not share the melody
    ks = {"mb:" + row.raga_id + ":" + w for w in str(row.work_ids_used).split(";") if w and w != "nan"}
    col = {"mb_title_strict": "title_keys_strict", "mb_title_phon": "title_keys_phonetic",
           "mb_title_reviewed": "title_keys_phonetic"}.get(definition)
    if col:
        tk = [k for k in str(getattr(row, col)).split(";") if k and k != "nan"]
        if definition == "mb_title_reviewed":
            tk = [CANON.get((row.dataset, row.raga_name, k), (None, None, k))[2] for k in tk]
        ks |= {"t:" + row.raga_id + ":" + k for k in tk}
    return ks


def seen_table(works, folds):
    rows = []
    for ds, f in folds.items():
        w = works[works.dataset == ds].set_index("mbid")
        f = f.set_index("mbid")
        assert set(w.index) == set(f.index), ds
        for definition in DEFS:
            keys = {m: keyset(r, definition) for m, r in w.iterrows()}
            for proto, col in PROTO_COL.items():
                for k in range(5):
                    test = f.index[f[col] == k]
                    ref = f.index[f[col] != k]
                    ref_keys = {}
                    for m in ref:
                        for key in keys[m]:
                            ref_keys.setdefault(key, []).append(m)
                    for m in test:
                        shared = sorted(key for key in keys[m] if key in ref_keys)
                        partners = sorted({p for key in shared for p in ref_keys[key]})
                        rows.append(dict(dataset=ds, definition=definition, protocol=proto, fold=k, mbid=m,
                                         identified=bool(keys[m]), seen=bool(shared),
                                         seen_by_work_id=any(s.startswith("mb:") for s in shared),
                                         n_ref_partners=len(partners),
                                         partner_same_artist=any(f.loc[p, "artist_id"] == f.loc[m, "artist_id"]
                                                                 for p in partners),
                                         shared_keys=";".join(shared), partners=";".join(partners)))
    return pd.DataFrame(rows)


def duplicate_works(works):
    """Distinct compositions occurring in more than one recording of a dataset."""
    rows = []
    for ds in ["hmd", "cmd"]:
        w = works[works.dataset == ds]
        for definition in DEFS:
            cnt = {}
            for r in w.itertuples():
                for key in keyset(r, definition):
                    cnt.setdefault(key, set()).add(r.mbid)
            multi = {k: v for k, v in cnt.items() if len(v) > 1}
            recs = set().union(*multi.values()) if multi else set()
            rows.append(dict(dataset=ds, definition=definition, n_keys=len(cnt),
                             n_keys_in_2plus_recordings=len(multi),
                             n_work_ids_in_2plus_recordings=sum(k.startswith("mb:") for k in multi),
                             n_title_keys_in_2plus_recordings=sum(k.startswith("t:") for k in multi),
                             n_recordings_sharing_a_key=len(recs), n_recordings=len(w)))
    return pd.DataFrame(rows)


def boot(S, N, rng):
    """S, N: per-recording correct sums and counts. Returns bootstrap accuracies (N_BOOT,)."""
    n = len(S)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    return S[idx].sum(1) / N[idx].sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--works", required=True)
    ap.add_argument("--folds-dir", required=True)
    ap.add_argument("--clips", required=True, help="tdms-cnn-robustness/predictions_clips.csv.gz")
    ap.add_argument("--recs", required=True, help="tdms-cnn-robustness/predictions_recordings.csv")
    ap.add_argument("--tdms", required=True, help="tdms-cnn-pilot/predictions_tdms.csv")
    ap.add_argument("--equivalences", required=True, help="manual_equivalences.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    works = pd.read_csv(a.works, dtype=str, keep_default_na=False)
    load_equivalences(a.equivalences, works)
    folds = {ds: pd.read_csv(os.path.join(a.folds_dir, f"folds_{ds}.csv")) for ds in ["hmd", "cmd"]}
    seen = seen_table(works, folds)
    seen.to_csv(os.path.join(a.out, "seen_by_recording.csv"), index=False)

    # overlap summary
    ov = (seen.groupby(["dataset", "definition", "protocol"])
          .agg(n_test=("mbid", "size"), n_identified=("identified", "sum"), n_seen=("seen", "sum"),
               n_seen_by_work_id=("seen_by_work_id", "sum"),
               n_seen_partner_same_artist=("partner_same_artist", "sum")).reset_index())
    ov["pct_identified"] = 100 * ov.n_identified / ov.n_test
    ov["pct_seen"] = 100 * ov.n_seen / ov.n_test
    ov["pct_seen_of_identified"] = 100 * ov.n_seen / ov.n_identified
    ov.to_csv(os.path.join(a.out, "overlap_by_protocol.csv"), index=False)
    duplicate_works(works).to_csv(os.path.join(a.out, "repeated_compositions.csv"), index=False)

    # predictions -> per (dataset, protocol, mbid): correct sum and count for each metric
    clips = pd.read_csv(a.clips)
    cnn = clips[(clips.method == "TDMS-CNN") & (clips.variant == "full")]
    assert sorted(cnn.seed.unique()) == [42, 142, 242]
    cc = cnn.groupby(["dataset", "protocol", "fold", "mbid", "chunk_index"]).correct.agg(["mean", "size"])
    assert (cc["size"] == 3).all()
    cc = cc["mean"].rename("correct").reset_index()
    per = {"TDMS-CNN clip (seed mean)": cc.groupby(["dataset", "protocol", "fold", "mbid"]).correct
           .agg(S="sum", N="size").reset_index()}
    recs = pd.read_csv(a.recs)
    rv = recs[recs.method == "TDMS-CNN, clip majority vote"]
    rv = rv.groupby(["dataset", "protocol", "fold", "mbid"]).correct.agg(["mean", "size"])
    assert (rv["size"] == 3).all()
    per["TDMS-CNN recording vote (seed mean)"] = rv["mean"].rename("S").reset_index().assign(N=1.0)
    td = pd.read_csv(a.tdms)
    for v in ["MB", "MKL"]:
        t = td[td.variant == v]
        per[f"TDMS 1-NN {v} clip"] = (t.groupby(["dataset", "protocol", "fold", "mbid"]).correct
                                      .agg(S="sum", N="size").reset_index())

    rows = []
    for metric, p in per.items():
        # inner join on the fold as well: every recording must appear with the fold given by the fold files
        m = p.merge(seen, on=["dataset", "protocol", "fold", "mbid"], how="inner")
        for (ds, definition, proto), g in m.groupby(["dataset", "definition", "protocol"]):
            assert len(g) == len(folds[ds]), (metric, ds, proto, len(g))
            S, N = g.S.to_numpy(float), g.N.to_numpy(float)
            sn = g.seen.to_numpy(bool)
            idf = g.identified.to_numpy(bool)
            full = S.sum() / N.sum()
            a_rm = S[~sn].sum() / N[~sn].sum()
            # comparison "not_seen": all other test recordings (identified but unseen, plus recordings whose
            # composition could not be identified); "identified_unseen": identified recordings only.
            for comp, un in [("not_seen", ~sn), ("identified_unseen", ~sn & idf)]:
                r = dict(dataset=ds, definition=definition, protocol=proto, metric=metric, comparison=comp,
                         n_rec_all=len(g), acc_all=100 * full, acc_seen_removed=100 * a_rm,
                         change_when_seen_removed=100 * (a_rm - full),
                         n_rec_seen=int(sn.sum()), n_rec_unseen=int(un.sum()))
                if "clip" in metric:
                    r.update(n_clips_all=int(N.sum()), n_clips_seen=int(N[sn].sum()),
                             n_clips_unseen=int(N[un].sum()))
                rng = np.random.default_rng(0)
                if sn.sum() > 0 and un.sum() > 0:
                    a_s, a_u = S[sn].sum() / N[sn].sum(), S[un].sum() / N[un].sum()
                    b_s, b_u = boot(S[sn], N[sn], rng), boot(S[un], N[un], rng)
                    d = b_s - b_u
                    r.update(acc_seen=100 * a_s, acc_unseen=100 * a_u,
                             diff_seen_minus_unseen=100 * (a_s - a_u),
                             diff_ci_low=100 * np.percentile(d, 2.5), diff_ci_high=100 * np.percentile(d, 97.5),
                             seen_ci_low=100 * np.percentile(b_s, 2.5),
                             seen_ci_high=100 * np.percentile(b_s, 97.5),
                             unseen_ci_low=100 * np.percentile(b_u, 2.5),
                             unseen_ci_high=100 * np.percentile(b_u, 97.5))
                rows.append(r)
    acc = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(per)}
    acc["_o"] = acc.metric.map(order)
    acc = acc.sort_values(["definition", "comparison", "dataset", "_o", "protocol"]).drop(columns="_o")
    acc.to_csv(os.path.join(a.out, "accuracy_seen_unseen.csv"), index=False)

    # consistency checks against the published pooled accuracies of the source files
    chk = []
    for metric, p in per.items():
        for (ds, proto), g in p.groupby(["dataset", "protocol"]):
            chk.append(dict(metric=metric, dataset=ds, protocol=proto, acc=100 * g.S.sum() / g.N.sum(),
                            n_rec=len(g), n=int(g.N.sum())))
    pd.DataFrame(chk).to_csv(os.path.join(a.out, "check_full_set_accuracy.csv"), index=False)
    print(ov.to_string())


if __name__ == "__main__":
    main()
