"""05 - Demo: one recording in, rāga prediction out.

Loads the trained models for the cross-validation fold in which the chosen
recording was in the TEST set (so no model has seen it in training), runs all
three arms on it and shows:

    INPUT   recording metadata, tonic, chunking, the feature tensor
    OUTPUT  top-3 rāgas + probabilities per arm, the final prediction, and
            arm C's attention over the recording's chunks

and saves a figure (input pitch image, attention timeline, class probabilities)
plus a JSON of the same output to demo/.

Usage:
    python 05_predict.py                          # picks a recording all arms get right
    python 05_predict.py --mbid <mbid>            # any evaluated recording
    python 05_predict.py --list                   # list recordings you can pick from
"""

import argparse
import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("train03", os.path.join(HERE, "03_train.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

ARM_NAMES = {"A": "A · baseline (chunk vote)", "B": "B · MIL mean", "C": "C · MIL attention"}
ARM_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
INK, INK2, RULE = "#12151c", "#4a505c", "#dfe2e8"
SWARAS = ["S", "r", "R", "g", "G", "m", "M", "P", "d", "D", "n", "N"]  # 100-cent steps above the tonic


class EvalArgs:
    amp = False
    eval_batch_chunks = 256


def mmss(sec):
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tradition", default="hindustani")
    ap.add_argument("--feature", default="pitch", choices=["mel", "pitch"])
    ap.add_argument("--protocol", default="album", choices=["none", "album", "artist"])
    ap.add_argument("--mbid", default=None)
    ap.add_argument("--list", action="store_true", help="list evaluated recordings and exit")
    ap.add_argument("--out", default="demo")
    args = ap.parse_args()

    tag = args.tradition if args.protocol == "none" else f"{args.tradition}_{args.protocol}"
    split_dir = os.path.join("splits", tag)
    labels = json.load(open(os.path.join(split_dir, "labels.json"), encoding="utf-8"))
    folds = json.load(open(os.path.join(split_dir, "folds.json")))["folds"]
    bags = json.load(open(os.path.join(split_dir, "bags.json")))["bags"]
    idx2name = {v["index"]: v["name"] for v in labels.values()}
    n_classes = len(labels)
    feat_dir = os.path.join("features", args.tradition, args.feature)
    res_dir = os.path.join("results", tag, args.feature)

    # every evaluated recording, with each arm's stored test prediction
    recs = {}
    for arm in "ABC":
        for k in range(len(folds)):
            p = os.path.join(res_dir, arm, f"fold{k}_recordings.csv")
            for r in pd.read_csv(p).itertuples():
                recs.setdefault(r.mbid, {"fold": k, "true": r.true})[arm] = r.pred

    if args.list:
        print(f"{'mbid':38s} fold  true rāga                 A B C")
        for m, r in sorted(recs.items(), key=lambda kv: (idx2name[kv[1]["true"]], kv[0])):
            ok = " ".join("✓" if r[a] == r["true"] else "·" for a in "ABC")
            print(f"{m:38s} {r['fold']:>4}  {idx2name[r['true']]:24s}  {ok}")
        return

    mbid = args.mbid
    if mbid is None:  # default: a recording every arm gets right, with the most bags
        per_rec = pd.Series([b["mbid"] for b in bags]).value_counts()
        good = [m for m, r in recs.items() if all(r[a] == r["true"] for a in "ABC")]
        mbid = max(good, key=lambda m: (per_rec.get(m, 0), m))
    if mbid not in recs:
        raise SystemExit(f"{mbid} is not an evaluated recording; see --list")
    fold = recs[mbid]["fold"]
    meta = json.load(open(os.path.join(feat_dir, f"{mbid}_meta.json"), encoding="utf-8"))
    true = labels[meta["raga_id"]]["index"]
    rec_bags = [b for b in bags if b["mbid"] == mbid]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = T.FeatureStore(feat_dir, [mbid], device, "cpu")
    X = np.load(os.path.join(feat_dir, f"{mbid}.npy"))
    n = len(X)

    print("\n" + "=" * 72)
    print("INPUT")
    print("=" * 72)
    print(f"  recording   {mbid}")
    print(f"  artist      {meta.get('artist', '?').replace('_', ' ')}")
    print(f"  album       {meta.get('album', '?').split('/')[-1].replace('_', ' ')}")
    print(f"  true rāga   {meta['raga_name']}")
    print(f"  tonic (Sa)  {meta['tonic_hz']:.1f} Hz")
    print(f"  duration    {meta['duration'] / 60:.1f} min  ->  {n} chunks of 30 s  ->  {len(rec_bags)} bag{'' if len(rec_bags) == 1 else 's'} of 16")
    print(f"  features    array {X.shape}: per chunk, 120 pitch bins (10 cents, one octave above Sa) x 256 time steps")
    print(f"  models      fold {fold} of {args.protocol}-grouped CV; this recording was in that fold's TEST set")

    results = {}
    for arm in "ABC":
        model = T.ARMS[arm](n_classes).to(device)
        path = os.path.join(res_dir, arm, f"fold{fold}_model.pt")
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        if arm == "A":
            G = torch.from_numpy(store.gidx(mbid, np.arange(n)))
            probs, _ = T.forward_all(model, store, G, 256, EvalArgs, device)
            votes = np.bincount(probs.argmax(1), minlength=n_classes)
            tied = np.flatnonzero(votes == votes.max())
            pred = int(tied[probs.mean(0)[tied].argmax()])
            rec_prob = votes / votes.sum()          # share of chunk votes
            extra = {"votes": votes}
        else:
            G = torch.from_numpy(np.stack([store.gidx(mbid, b["chunk_indices"]) for b in rec_bags]))
            probs, alpha = T.forward_all(model, store, G, 16, EvalArgs, device)
            rec_prob = probs.mean(0)                # averaged bag probabilities
            pred = int(rec_prob.argmax())
            extra = {"alpha": alpha}
        results[arm] = {"pred": pred, "rec_prob": rec_prob, **extra}

    print("\n" + "=" * 72)
    print("OUTPUT")
    print("=" * 72)
    for arm in "ABC":
        r = results[arm]
        top = np.argsort(r["rec_prob"])[::-1][:3]
        what = "share of chunk votes" if arm == "A" else "mean bag probability"
        mark = "correct" if r["pred"] == true else f"WRONG (true: {idx2name[true]})"
        print(f"\n  {ARM_NAMES[arm]}  ->  {idx2name[r['pred']]}   [{mark}]")
        for i in top:
            bar = "█" * int(round(r["rec_prob"][i] * 30))
            print(f"      {idx2name[i]:24s} {r['rec_prob'][i]:6.1%}  {bar}   ({what})")
        stored = recs[mbid][arm]
        if stored != r["pred"]:
            print(f"      note: differs from the stored CV prediction ({idx2name[stored]})")

    # arm C attention over chunks (alpha x 16; 1.0 = uniform within a bag)
    att = np.full(n, np.nan)
    for b, a in zip(rec_bags, results["C"]["alpha"]):
        att[b["chunk_indices"]] = a * 16
    starts = np.array(meta["chunk_start_times"])
    order = np.argsort(np.nan_to_num(att, nan=-1))[::-1]
    print("\n  Arm C attention (α × 16, 1.0 = uniform):")
    print("      highest: " + ", ".join(f"{mmss(starts[i])} ({att[i]:.1f})" for i in order[:3]))
    lowest = [i for i in order[::-1] if not np.isnan(att[i])][:3]
    print("      lowest:  " + ", ".join(f"{mmss(starts[i])} ({att[i]:.2f})" for i in lowest))
    print(f"      {int(np.isnan(att).sum())} chunk(s) not in any bag (remainder after cutting bags of 16)")

    # ------------------------------------------------------------------ figure
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "axes.titleweight": "bold", "axes.titlesize": 11})
    fig = plt.figure(figsize=(13, 8.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.55, wspace=0.35)

    # input: pitch image of the most-attended chunk
    top_i = int(order[0])
    ax = fig.add_subplot(gs[0, :2])
    ax.imshow(X[top_i], origin="lower", aspect="auto", cmap="Blues", interpolation="nearest",
              extent=[0, 30, 0, 120], vmin=0, vmax=max(0.05, float(np.quantile(X[top_i], 0.995))))
    ax.set_yticks(np.arange(0, 120, 10) + 0.5, SWARAS)
    ax.set_xlabel("seconds within chunk")
    ax.set_ylabel("pitch above Sa (swara)")
    ax.set_title(f"INPUT: chunk at {mmss(starts[top_i])}, one of {n} (120 pitch bins × 256 time steps)", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)

    # input summary: pitch-class histogram of the whole recording
    ax = fig.add_subplot(gs[0, 2])
    h = X.sum(axis=(0, 2))
    h = h / h.sum()
    ax.barh(np.arange(120), h, height=1.0, color="#6da7ec")
    ax.set_yticks(np.arange(0, 120, 10) + 0.5, SWARAS)
    ax.set_ylim(0, 120)
    ax.set_xlabel("share of voiced time")
    ax.set_title("Pitch distribution, whole recording", loc="left")
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # output: attention timeline
    ax = fig.add_subplot(gs[1, :2])
    x = starts / 60
    inbag = ~np.isnan(att)
    ax.bar(x[inbag], att[inbag], width=0.42, align="edge", color=ARM_COLORS["C"])
    ax.scatter(x[~inbag] + 0.21, np.zeros((~inbag).sum()) + 0.05, marker="x", color=INK2, s=18,
               label="not in a bag")
    ax.axhline(1, color=INK2, ls="--", lw=1.2)
    ax.text(x[-1] + 0.5, 1.05, "uniform", color=INK2, ha="right", va="bottom", fontsize=9)
    ax.annotate(f"{att[top_i]:.1f}", (x[top_i] + 0.21, att[top_i]), textcoords="offset points",
                xytext=(0, 4), ha="center", color=INK, fontweight="bold", fontsize=9)
    ax.set_xlabel("position in recording (minutes)")
    ax.set_ylabel("attention α × 16")
    ax.set_xlim(0, x[-1] + 0.5)
    ax.set_title("OUTPUT: arm C attention per 30 s chunk", loc="left")
    ax.grid(axis="y", color=RULE)
    ax.set_axisbelow(True)
    if (~inbag).any():
        ax.legend(frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # output: top-5 rāgas per arm
    ax = fig.add_subplot(gs[1, 2])
    cand = list(dict.fromkeys([true] + [int(i) for a in "ABC" for i in np.argsort(results[a]["rec_prob"])[::-1][:2]]))[:5]
    ypos = np.arange(len(cand))
    for j, arm in enumerate("ABC"):
        vals = [results[arm]["rec_prob"][c] for c in cand]
        ax.barh(ypos + (j - 1) * 0.27, vals, height=0.25, color=ARM_COLORS[arm], label=arm)
    ax.set_yticks(ypos, [idx2name[c] + ("  (true)" if c == true else "") for c in cand])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("OUTPUT: rāga scores per arm", loc="left")
    ax.legend(frameon=False, ncols=3, loc="lower right", fontsize=9)
    ax.grid(axis="x", color=RULE)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.suptitle(f"{meta['raga_name']} · {meta.get('artist', '').replace('_', ' ')} · "
                 f"predicted  A: {idx2name[results['A']['pred']]}   B: {idx2name[results['B']['pred']]}   "
                 f"C: {idx2name[results['C']['pred']]}", x=0.06, ha="left", fontsize=13, fontweight="bold", color=INK)
    png = os.path.join(args.out, f"{mbid}.png")
    fig.savefig(png, dpi=130, bbox_inches="tight")

    out = {"mbid": mbid, "true": meta["raga_name"], "fold": fold, "protocol": args.protocol,
           "artist": meta.get("artist"), "n_chunks": n, "n_bags": len(rec_bags),
           "predictions": {a: {"pred": idx2name[results[a]["pred"]],
                               "top3": [[idx2name[int(i)], round(float(results[a]["rec_prob"][i]), 4)]
                                        for i in np.argsort(results[a]["rec_prob"])[::-1][:3]]} for a in "ABC"},
           "attention_x16": {mmss(starts[i]): round(float(att[i]), 3) for i in range(n) if inbag[i]}}
    with open(os.path.join(args.out, f"{mbid}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"\n  saved figure -> {png}")
    print(f"  saved output -> {os.path.join(args.out, mbid + '.json')}\n")


if __name__ == "__main__":
    main()
