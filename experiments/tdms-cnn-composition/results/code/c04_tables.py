"""Print the Markdown tables of RESULTS.md from the result CSVs (no new computation)."""
import argparse, os, sys
import pandas as pd

DS = {"hmd": "HMD", "cmd": "CMD"}


def f1(x):
    return "" if pd.isna(x) else f"{x:.1f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    w = pd.read_csv(os.path.join(a.res, "recording_works.csv"), dtype=str, keep_default_na=False)
    ov = pd.read_csv(os.path.join(a.res, "overlap_by_protocol.csv"))
    acc = pd.read_csv(os.path.join(a.res, "accuracy_seen_unseen.csv"))
    rep = pd.read_csv(os.path.join(a.res, "repeated_compositions.csv"))

    print("## Coverage\n")
    print("| Dataset | Recordings | MusicBrainz work link | Title only (non-generic) | No composition identified |")
    print("|---|---|---|---|---|")
    for ds in DS:
        g = w[w.dataset == ds]
        n = len(g)
        c = g.source.value_counts()
        cell = lambda k: f"{c.get(k, 0)} ({100 * c.get(k, 0) / n:.1f}%)"
        print(f"| {DS[ds]} | {n} | {cell('musicbrainz')} | {cell('title')} | {cell('none')} |")

    print("\n## Repeated compositions\n")
    print("| Dataset | Definition | Distinct keys | Keys in 2+ recordings (work IDs / title keys) | Recordings sharing a key |")
    print("|---|---|---|---|---|")
    for r in rep.itertuples():
        print(f"| {DS[r.dataset]} | {r.definition} | {r.n_keys} | {r.n_keys_in_2plus_recordings} "
              f"({r.n_work_ids_in_2plus_recordings} / {r.n_title_keys_in_2plus_recordings}) | "
              f"{r.n_recordings_sharing_a_key} of {r.n_recordings} |")

    print("\n## Overlap\n")
    print("| Dataset | Definition | Protocol | Test recordings | Identified | Seen | Seen % (all) | Seen % (of identified) | Seen with a same-artist partner |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in ov.sort_values(["definition", "dataset", "protocol"]).itertuples():
        print(f"| {DS[r.dataset]} | {r.definition} | {r.protocol} | {r.n_test} | {r.n_identified} | {r.n_seen} | "
              f"{f1(r.pct_seen)} | {f1(r.pct_seen_of_identified)} | {r.n_seen_partner_same_artist} |")

    for d, comp in [(d, c) for d in ["mb_title_strict", "mb_title_reviewed", "mb_only", "mb_title_phon"]
                    for c in ["not_seen", "identified_unseen"]]:
        print(f"\n## Accuracy, definition {d}, seen vs {comp}\n")
        print("| Dataset | Protocol | Metric | n seen / unseen | Seen | Unseen | Seen − unseen [95% CI] | All | Seen removed |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in acc[(acc.definition == d) & (acc.comparison == comp)].itertuples():
            ci = "" if pd.isna(r.diff_ci_low) else f" [{r.diff_ci_low:.1f}, {r.diff_ci_high:.1f}]"
            print(f"| {DS[r.dataset]} | {r.protocol} | {r.metric} | {r.n_rec_seen} / {r.n_rec_unseen} | "
                  f"{f1(r.acc_seen)} | {f1(r.acc_unseen)} | {f1(r.diff_seen_minus_unseen)}{ci} | "
                  f"{f1(r.acc_all)} | {f1(r.acc_seen_removed)} |")


if __name__ == "__main__":
    main()
