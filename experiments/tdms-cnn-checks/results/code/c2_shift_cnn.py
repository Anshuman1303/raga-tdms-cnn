"""Check 2 step 2: evaluate the saved full TDMS-CNN of every fold (protocol D, seed 42; train_fold.py
--save-weights) on its test clips with the input surface rolled by s bins along both axes.

Roll: torch.roll(x, (s, s), dims=(1, 2)) on the 120 x 120 network input (the torus-folded sqrt(14400 x)
surface): new[i, j] = old[i - s, j - s] (mod 120). The melody moves up by s bins (every pitch reads 10 s cents
higher, as when the tonic is estimated 10 s cents too low); s = +50 (= -70) is the surface obtained with Pa as
the tonic, s = +70 (= -50) with Ma as the tonic. The coordinate channels are not rolled (they are added inside
the model). The model is in eval mode with the BatchNorm statistics saved with the weights; test clips are
evaluated in the same order and batch size (512) as train_fold.predict.
Asserted: s = 0 gives the same predicted class as the stored test probabilities of the fold (fold<k>.npz) for
every test clip; the largest absolute probability difference is recorded.

Writes work/shift/cnn_<ds>_clips.csv.gz (one row per clip and shift) and work/shift/cnn_<ds>.csv (pooled clip
and vote accuracy per shift; written last, marks the dataset done).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CNN2D, PILOT_RES, PILOT_WORK, WORK, clip_table, label_map, model_votes, split
from train_fold import EVAL_BATCH, TDMSCNN

SHIFTS = [0, 1, -1, 2, -2, 3, -3, 5, -5, 10, -10, 20, -20, 50, 70]


@torch.inference_mode()
def predict_shift(model, X, idx, s):
    model.eval()
    out = []
    for st in range(0, len(idx), EVAL_BATCH):
        xb = X[idx[st:st + EVAL_BATCH]]
        if s:
            xb = torch.roll(xb, shifts=(s, s), dims=(1, 2))
        out.append(torch.softmax(model(xb).float(), -1))
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    ds = a.dataset
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.45)
    os.makedirs(os.path.join(WORK, "shift"), exist_ok=True)
    ct, ok = clip_table(ds)
    lab, ragas = label_map(ct)
    C, N = len(ragas), len(ct)
    X = torch.from_numpy(np.load(os.path.join(PILOT_WORK, f"x_{ds}.npy"))).to(dev)
    run = os.path.join(WORK, "runs", ds, "D", CNN2D, "seed42")
    probs = {s: np.zeros((N, C), dtype=np.float32) for s in SHIFTS}
    has = np.zeros(N, dtype=bool)
    s0 = []
    for k in range(5):
        tr, va, te, kv = split(ct, "D", k)
        z = np.load(os.path.join(run, f"fold{k}.npz"))
        assert np.array_equal(z["test_idx"], te)
        model = TDMSCNN(C, 0.3, "full").to(dev)
        model.load_state_dict(torch.load(os.path.join(run, f"fold{k}_model.pt"), map_location=dev))
        te_t = torch.tensor(te, device=dev)
        for s in SHIFTS:
            p = predict_shift(model, X, te_t, s)
            if s == 0:
                same = bool(np.array_equal(p.argmax(1), z["test_prob"].argmax(1)))
                d = float(np.abs(p - z["test_prob"]).max())
                s0.append({"fold": k, "same_argmax": same, "max_abs_prob_diff": d})
                print(f"{ds} fold {k} s=0: same argmax {same}, max |dp| {d:.3g}", flush=True)
                if not same:
                    json.dump(s0, open(os.path.join(WORK, "shift", f"cnn_{ds}_s0_FAILED.json"), "w"), indent=1)
                    sys.exit(f"{ds} fold {k}: s = 0 does not reproduce the stored test predictions")
            probs[s][te] = p
        has[te] = True
        del model
    assert np.array_equal(has, ct.tdms_ok.values == 1)
    rows, clips = [], []
    for s in SHIFTS:
        pred = np.where(has, np.array(ragas)[probs[s].argmax(1)], "<none>")
        df = pd.DataFrame({"mbid": ct.mbid, "chunk_index": ct.chunk_index, "fold": ct.fold_recording.values,
                           "true": ct.raga_id, "pred": pred, "tdms_ok": ct.tdms_ok})
        df["correct"] = (df.pred == df.true).astype(int)
        df["prob_pred"] = np.where(has, probs[s].max(1), np.nan)
        votes = model_votes(df, probs[s], lab)
        rows.append({"dataset": ds, "method": "TDMS-CNN", "shift": s, "clip_acc": 100 * df.correct.mean(),
                     "vote_acc": 100 * votes.correct.mean(), "n_clips": N, "n_recordings": len(votes)})
        clips.append(df.assign(dataset=ds, shift=s))
        print(rows[-1], flush=True)
        if s == 0:  # retrained seed-42 model against the original seed-42 run (pilot summary.csv)
            pil = pd.read_csv(os.path.join(PILOT_RES, "summary.csv"))
            q = pil[(pil.dataset == ds) & (pil.variant_or_setting == CNN2D) & (pil.protocol == "D")
                    & (pil.fold == "pooled")]
            assert len(q) == 1
            diff = rows[-1]["clip_acc"] - float(q.clip_acc.iloc[0])
            rows[-1]["original_seed42_clip_acc"] = float(q.clip_acc.iloc[0])
            rows[-1]["original_seed42_vote_acc"] = float(q.vote_acc.iloc[0])
            print(f"{ds}: retrained {rows[-1]['clip_acc']:.4f} vs original {float(q.clip_acc.iloc[0]):.4f} "
                  f"(diff {diff:+.4f})", flush=True)
            if abs(diff) > 1.0:
                json.dump(rows[-1], open(os.path.join(WORK, "shift", f"cnn_{ds}_MISMATCH.json"), "w"), indent=1)
                sys.exit(f"{ds}: retrained pooled accuracy differs from the original by {diff:+.2f} points")
    pd.concat(clips).to_csv(os.path.join(WORK, "shift", f"cnn_{ds}_clips.csv.gz"), index=False, compression="gzip")
    json.dump(s0, open(os.path.join(WORK, "shift", f"cnn_{ds}_s0_check.json"), "w"), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(WORK, "shift", f"cnn_{ds}.csv"), index=False)


if __name__ == "__main__":
    main()
