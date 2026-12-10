"""04 - Attention analysis for arm C (test-fold predictions only, so every
recording appears exactly once across the 5 folds).

    1. attention_chunks.csv   (mbid, chunk_start_time, duration, alpha, predicted, true, ...)
    2. position plot          mean alpha per decile of pos = chunk_start / duration
    3. collapse check         normalised bag entropy H = -sum(a log a) / log(B)
    4. top-k audio            20 highest- and 20 lowest-attention chunks as .wav

Alpha is shown as alpha * B, so 1.0 = uniform attention (flat line = no
positional structure). Error bars treat the RECORDING as the unit (per-recording
decile means, then mean +/- 95% CI across recordings), because chunks from one
recording are not independent.

Optional control: --baseline-results points at arm A results; plots arm A's
chunk accuracy per decile. If openings are genuinely less informative, the
baseline should also be worse there, independent of attention.

Usage:
    python 04_analyze.py --feature pitch
    python 04_analyze.py --feature mel --baseline-results results/hindustani/mel/A --no-audio
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_DEC = 10


def load_chunks(res_dir):
    paths = sorted(glob.glob(os.path.join(res_dir, "fold*_chunks.csv")))
    if not paths:
        raise SystemExit(f"no fold*_chunks.csv in {res_dir}; run 03 first")
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        d["fold"] = int(os.path.basename(p)[4:].split("_")[0])
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["pos"] = df["chunk_start"] / df["duration"]
    df["decile"] = np.clip((df["pos"] * N_DEC).astype(int), 0, N_DEC - 1)
    return df, len(paths)


def per_recording_decile(df, col):
    """mean of col per (recording, decile), then mean / 95% CI across recordings."""
    rec = df.groupby(["mbid", "decile"])[col].mean().unstack()  # rows: recordings
    mean = rec.mean(axis=0)
    n = rec.notna().sum(axis=0)
    ci = 1.96 * rec.std(axis=0, ddof=1) / np.sqrt(n)
    return pd.DataFrame({"mean": mean, "ci95": ci, "n_recordings": n}).reindex(range(N_DEC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--features", default="features")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--tradition", default="hindustani", choices=["hindustani", "carnatic", "saraga_carnatic", "saraga_hindustani"])
    ap.add_argument("--feature", default="mel", choices=["mel", "pitch"])
    ap.add_argument("--arm", default="C")
    ap.add_argument("--protocol", default="none", choices=["none", "album", "artist"])
    ap.add_argument("--baseline-results", default=None, help="arm A results dir (optional control)")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-per-recording", type=int, default=2,
                    help="cap chunks per recording in top/bottom-k so one recording can't dominate")
    ap.add_argument("--correct-only", action="store_true",
                    help="top/bottom-k only from correctly classified recordings")
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()

    tag = args.tradition if args.protocol == "none" else f"{args.tradition}_{args.protocol}"
    res_dir = os.path.join(args.results, tag, args.feature, args.arm)
    out_dir = os.path.join(args.out, tag, args.feature, args.arm)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(args.splits, tag, "labels.json")) as f:
        labels = json.load(f)
    idx2name = {v["index"]: v["name"] for v in labels.values()}

    df, n_folds = load_chunks(res_dir)
    B = int(df.groupby(["mbid", "bag_idx"]).size().mode()[0])
    df["alpha_rel"] = df["alpha"] * B
    df["correct"] = df["rec_pred"] == df["true"]
    print(f"{len(df)} chunks, {df['mbid'].nunique()} recordings, "
          f"{df.groupby(['mbid', 'bag_idx']).ngroups} bags (B={B}), {n_folds} folds")

    # 1. per-chunk table (spec columns first)
    out = df.rename(columns={"chunk_start": "chunk_start_time", "rec_pred": "predicted"})
    out[["mbid", "chunk_start_time", "duration", "alpha", "predicted", "true",
         "chunk_idx", "bag_idx", "unit_pred", "fold", "pos", "decile"]].to_csv(
        os.path.join(out_dir, "attention_chunks.csv"), index=False)

    # 2. position plot
    pos_all = per_recording_decile(df, "alpha_rel")
    pos_ok = per_recording_decile(df[df["correct"]], "alpha_rel")
    x = (np.arange(N_DEC) + 0.5) / N_DEC
    ncols = 2 if args.baseline_results else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), squeeze=False)
    ax = axes[0, 0]
    ax.axhline(1.0, color="0.6", lw=1, ls="--", label="uniform (1/B)")
    ax.errorbar(x, pos_all["mean"], yerr=pos_all["ci95"], marker="o", capsize=3, label="all recordings")
    ax.errorbar(x + 0.008, pos_ok["mean"], yerr=pos_ok["ci95"], marker="s", capsize=3, alpha=0.7,
                label="correctly classified")
    ax.set_xlabel("position in recording (chunk_start / duration)")
    ax.set_ylabel("mean attention  (alpha x B)")
    ax.set_title(f"Arm {args.arm} attention by position — {args.tradition}/{args.feature}")
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.legend(frameon=False)

    pos_tables = {"all": pos_all, "correct": pos_ok}
    if args.baseline_results:
        base, _ = load_chunks(args.baseline_results)
        base["chunk_correct"] = (base["unit_pred"] == base["true"]).astype(float)
        base = base[base["mbid"].isin(df["mbid"].unique())]  # same evaluation set
        pos_base = per_recording_decile(base, "chunk_correct")
        pos_tables["baseline_chunk_acc"] = pos_base
        ax = axes[0, 1]
        ax.errorbar(x, pos_base["mean"], yerr=pos_base["ci95"], marker="o", capsize=3, color="C2")
        ax.set_xlabel("position in recording (chunk_start / duration)")
        ax.set_ylabel("arm A chunk accuracy")
        ax.set_title("Control: baseline chunk accuracy by position")
        ax.set_xticks(np.linspace(0, 1, 11))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "position_attention.png"), dpi=150)
    plt.close(fig)
    pd.concat(pos_tables, axis=1).to_csv(os.path.join(out_dir, "position_attention.csv"))

    # Spearman-free trend summary: slope of per-decile means
    slope = float(np.polyfit(np.arange(N_DEC), pos_all["mean"].values, 1)[0])

    # 3. collapse check
    def norm_entropy(a):
        a = np.clip(np.asarray(a, dtype=float), 1e-12, 1.0)
        return float(-(a * np.log(a)).sum() / np.log(len(a)))

    H = df.groupby(["mbid", "bag_idx"])["alpha"].apply(norm_entropy)
    max_alpha = df.groupby(["mbid", "bag_idx"])["alpha_rel"].max()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(H, bins=40, range=(min(0.5, H.min()), 1.0), color="C0")
    ax.axvline(H.mean(), color="k", ls="--", lw=1, label=f"mean H = {H.mean():.3f}")
    ax.set_xlabel("normalised attention entropy H  (1.0 = uniform = mean pooling)")
    ax.set_ylabel("bags")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attention_entropy.png"), dpi=150)
    plt.close(fig)

    # 4. top-k / bottom-k chunks
    pool = df[df["correct"]] if args.correct_only else df

    def pick(sorted_df):
        return sorted_df.groupby("mbid", sort=False).head(args.max_per_recording).head(args.top_k)

    top = pick(pool.sort_values("alpha", ascending=False))
    bot = pick(pool.sort_values("alpha", ascending=True))
    rows = []
    feat_dir = os.path.join(args.features, args.tradition, args.feature)
    meta_cache = {}
    for kind, sel in (("top", top), ("bottom", bot)):
        for rank, r in enumerate(sel.itertuples(), 1):
            if r.mbid not in meta_cache:
                with open(os.path.join(feat_dir, f"{r.mbid}_meta.json")) as f:
                    meta_cache[r.mbid] = json.load(f)
            meta = meta_cache[r.mbid]
            mm, ss = divmod(int(r.chunk_start), 60)
            fname = (f"{kind}_{rank:02d}_{meta['raga_name'].replace(' ', '-')}_{r.mbid[:8]}"
                     f"_{mm:02d}m{ss:02d}s_a{r.alpha_rel:.2f}.wav")
            rows.append({"kind": kind, "rank": rank, "file": fname, "mbid": r.mbid,
                         "raga": meta["raga_name"], "chunk_start": r.chunk_start, "pos": round(r.pos, 3),
                         "alpha": r.alpha, "alpha_x_B": r.alpha_rel,
                         "predicted": idx2name[r.rec_pred], "correct": bool(r.correct),
                         "audio_path": meta["audio_path"]})
    topk = pd.DataFrame(rows)
    topk.to_csv(os.path.join(out_dir, "topk_chunks.csv"), index=False)

    if not args.no_audio and not any(r["audio_path"] and os.path.exists(r["audio_path"]) for r in rows):
        print("no audio files available (features-only run) -> wrote topk_chunks.csv without clips")
    elif not args.no_audio:
        import librosa
        import soundfile as sf
        audio_dir = os.path.join(out_dir, "topk_audio")
        os.makedirs(audio_dir, exist_ok=True)
        for r in rows:
            try:
                y, sr = librosa.load(r["audio_path"], sr=None, mono=True,
                                     offset=float(r["chunk_start"]), duration=30.0)
                sf.write(os.path.join(audio_dir, r["file"]), y, sr)
            except Exception as e:
                print(f"  could not write {r['file']}: {e}")
        print(f"wrote {len(rows)} clips -> {audio_dir}")

    # report
    summary = {
        "arm": args.arm, "tradition": args.tradition, "feature": args.feature,
        "n_chunks": int(len(df)), "n_recordings": int(df["mbid"].nunique()), "n_bags": int(len(H)),
        "bag_size": B,
        "entropy": {"mean": float(H.mean()), "std": float(H.std()), "median": float(H.median()),
                    "min": float(H.min()), "frac_bags_H_gt_0.95": float((H > 0.95).mean()),
                    "frac_bags_H_gt_0.99": float((H > 0.99).mean())},
        "max_alpha_x_B": {"mean": float(max_alpha.mean()), "median": float(max_alpha.median())},
        "position": {"decile_mean_alpha_x_B": pos_all["mean"].round(4).tolist(),
                     "decile_ci95": pos_all["ci95"].round(4).tolist(),
                     "linear_slope_per_decile": slope},
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"\nCollapse check: normalised entropy H = {H.mean():.3f} +/- {H.std():.3f} "
          f"(median {H.median():.3f}; {100 * (H > 0.95).mean():.0f}% of bags > 0.95)")
    print("  H ~ 1.0 => attention is ~uniform and MIL has degenerated to mean pooling")
    print(f"  mean max(alpha)*B per bag = {max_alpha.mean():.2f}  (1.0 = uniform, {B} = one-hot)")
    print("\nPosition (alpha x B per decile, 95% CI over recordings):")
    for d, r in pos_all.iterrows():
        print(f"  {d * 10:3d}-{d * 10 + 10:3d}%  {r['mean']:.3f} +/- {r['ci95']:.3f}  (n={int(r['n_recordings'])})")
    print(f"  linear slope {slope:+.4f} per decile  (> 0: later sections get more attention)")
    print(f"\n-> {out_dir}")


if __name__ == "__main__":
    main()
