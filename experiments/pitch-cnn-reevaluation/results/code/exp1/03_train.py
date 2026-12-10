"""03 - Train and evaluate the three arms with 5-fold rotation.

    A  baseline      chunk-level CNN, recording = majority vote over all chunks
    B  MIL mean      bag of 16 -> mean-pooled embedding -> classifier
    C  MIL attention bag of 16 -> gated attention (Ilse et al. 2018) -> classifier

All arms share the same ChunkEncoder. For fold k: test = k, val = (k+1) % 5,
train = remaining three. Early stopping on recording-level val macro-F1.

Evaluation set: recordings with >= 1 bag (identical for all arms, so the arms
are compared on exactly the same recordings). Arm A still trains on and votes
over ALL chunks of a recording, as specified.

Outputs in results/{tradition}/{feature}/{arm}/:
    fold{k}_model.pt, fold{k}_history.json, fold{k}_metrics.json,
    fold{k}_recordings.csv   mbid, true, pred
    fold{k}_chunks.csv       mbid, chunk_idx, chunk_start, duration, bag_idx,
                             alpha, unit_pred, rec_pred, true   (test fold only)
    summary.json             per-fold + mean/std accuracy and macro-F1

Performance: the whole feature set is cached on the GPU in fp16 (auto-falls back
to host RAM if VRAM is tight), batched evaluation. channels_last only with --amp
(it is 5x slower than the default layout in fp32).
Training is fp32 by default: bf16 autocast (--amp) is ~1.7x faster but badly hurt
accuracy on the sparse pitch features. BatchNorm running stats are recalibrated
on the training set before every evaluation (precise BN; --no-bn-recal to skip).

Usage:
    python 03_train.py --feature mel --arms A B C
    python 03_train.py --feature pitch --arms C --folds 0
"""

import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


# ----------------------------------------------------------------------------- models

class ChunkEncoder(nn.Module):
    def __init__(self, d=128):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)]

        self.net = nn.Sequential(
            *block(1, 32), *block(32, 64), *block(64, 128), *block(128, 128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, d), nn.ReLU(inplace=True),
        )

    def forward(self, x):  # (N, 1, F, T) -> (N, 128)
        x = x.to(self.net[0].weight.dtype)  # fp16 feature cache -> fp32 (autocast re-casts to bf16)
        if torch.is_autocast_enabled():
            # channels_last: 1.2x faster in bf16, but 5x SLOWER in fp32 (measured, RTX 3070 Ti)
            x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x)


class ChunkClassifier(nn.Module):
    """Arm A."""
    is_mil = False

    def __init__(self, n_classes):
        super().__init__()
        self.encoder = ChunkEncoder()
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):  # (N, 1, F, T)
        return self.classifier(self.encoder(x)), None


class MeanMIL(nn.Module):
    """Arm B."""
    is_mil = True

    def __init__(self, n_classes):
        super().__init__()
        self.encoder = ChunkEncoder()
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):  # (b, B, 1, F, T)
        b, B = x.shape[:2]
        h = self.encoder(x.flatten(0, 1)).view(b, B, -1)
        return self.classifier(h.mean(dim=1)), None


class AttentionMIL(nn.Module):
    """Arm C: gated attention, Ilse et al. 2018."""
    is_mil = True

    def __init__(self, n_classes, d_att=64):
        super().__init__()
        self.encoder = ChunkEncoder()
        self.V = nn.Linear(128, d_att)
        self.U = nn.Linear(128, d_att)
        self.w = nn.Linear(d_att, 1)
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):  # (b, B, 1, F, T)
        b, B = x.shape[:2]
        h = self.encoder(x.flatten(0, 1)).view(b, B, -1)          # (b, B, 128)
        A = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))  # (b, B, 1)
        alpha = torch.softmax(A, dim=1)                             # softmax within each bag
        z = (alpha * h).sum(dim=1)                                  # (b, 128)
        return self.classifier(z), alpha.squeeze(-1)                # alpha: (b, B)


ARMS = {"A": ChunkClassifier, "B": MeanMIL, "C": AttentionMIL}


# ----------------------------------------------------------------------------- data

class FeatureStore:
    """All chunks of all recordings in one (N_total, F, T) float16 tensor.

    cache="gpu": the tensor lives in VRAM and batches are gathered by index on
    the GPU - no host->device copies, no Python loops over chunks. The full
    Hindustani mel set is ~0.9 GB in fp16. fp16 storage loses nothing because
    the convolutions run in bf16 under autocast anyway.
    cache="cpu": same tensor in (pinned) host RAM; batches are gathered on the
    CPU and copied over. Used automatically when VRAM is too tight.
    """

    def __init__(self, feat_dir, mbids, device, cache="auto"):
        self.meta, self.offset, self.count = {}, {}, {}
        shapes = {}
        for m in mbids:
            with open(os.path.join(feat_dir, f"{m}_meta.json")) as f:
                self.meta[m] = json.load(f)
            shapes[m] = np.load(os.path.join(feat_dir, f"{m}.npy"), mmap_mode="r").shape
        total = 0
        for m in mbids:
            self.offset[m], self.count[m] = total, shapes[m][0]
            total += shapes[m][0]
        self.F, self.T = shapes[mbids[0]][1:]
        nbytes = total * self.F * self.T * 2

        if cache == "auto":
            cache = "cpu"
            if device.type == "cuda":
                free, _ = torch.cuda.mem_get_info()
                # headroom for training (~1.7 GB at batch 128 in bf16) + eval + cuDNN workspace
                if nbytes + 4e9 < free:
                    cache = "gpu"
        self.cache, self.device = cache, device
        target = device if cache == "gpu" else torch.device("cpu")
        self.data = torch.empty((total, self.F, self.T), dtype=torch.float16, device=target,
                                pin_memory=(cache == "cpu" and device.type == "cuda"))
        for m in mbids:  # fill one recording at a time -> low peak host memory
            arr = np.load(os.path.join(feat_dir, f"{m}.npy"), mmap_mode="r")
            o = self.offset[m]
            self.data[o:o + len(arr)] = torch.from_numpy(np.asarray(arr, dtype=np.float16)).to(target)
        print(f"feature cache: {cache}, {total} chunks, {nbytes / 1e9:.2f} GB fp16")

    def n_chunks(self, mbid):
        return self.count[mbid]

    def gidx(self, mbid, local_idx):
        return self.offset[mbid] + np.asarray(local_idx, dtype=np.int64)

    def fetch(self, gidx):
        """gidx: LongTensor (N,) or (b, B) on self.data.device -> float16 (..., 1, F, T) on device."""
        x = self.data[gidx]
        if self.cache == "cpu":
            x = x.to(self.device, non_blocking=True)
        return x.unsqueeze(-3)  # channel dim


def autocast(args, device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda")


# ----------------------------------------------------------------------------- train / eval

def train_epoch(model, store, G, Y, batch_size, opt, crit, args, gen, device):
    """G: LongTensor (n,) chunk ids (arm A) or (n, B) bag chunk ids (B/C); Y: (n,) labels on device."""
    model.train()
    perm = torch.randperm(len(G), generator=gen).to(G.device)
    tot = torch.zeros((), device=device)
    for s in range(0, len(perm), batch_size):
        idx = perm[s:s + batch_size]
        X, y = store.fetch(G[idx]), Y[idx.to(Y.device)]
        opt.zero_grad(set_to_none=True)
        with autocast(args, device):
            logits, _ = model(X)
            loss = crit(logits.float(), y)
        loss.backward()
        opt.step()
        tot += loss.detach() * len(y)
    return tot.item() / max(len(G), 1)  # single GPU sync per epoch


@torch.no_grad()
def recalibrate_bn(model, store, G, batch_size, args, device, gen):
    """Precise BN: recompute BatchNorm running stats as an exact average over the
    training set with the current weights. The default EMA (momentum 0.1) lags
    behind weights that move fast at lr 1e-3; on Hindustani pitch features the
    stale stats cut test chunk accuracy from 46% to 42% (fp32). Weights untouched."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average
    model.train()
    perm = torch.randperm(len(G), generator=gen).to(G.device)
    for s in range(0, len(perm), batch_size):
        with autocast(args, device):
            model(store.fetch(G[perm[s:s + batch_size]]))
    for bn in bns:
        bn.momentum = 0.1
    model.eval()


@torch.inference_mode()
def forward_all(model, store, G, batch_size, args, device):
    """Batched forward over all units in G -> (probs (n, C), alpha (n, B) or None) as numpy."""
    probs, alphas = [], []
    for s in range(0, len(G), batch_size):
        with autocast(args, device):
            logits, alpha = model(store.fetch(G[s:s + batch_size]))
        probs.append(torch.softmax(logits.float(), -1))
        if alpha is not None:
            alphas.append(alpha.float())
    probs = torch.cat(probs).cpu().numpy()
    return probs, (torch.cat(alphas).cpu().numpy() if alphas else None)


def evaluate(model, store, mbids, bags_by_rec, rec_label, n_classes, args, device, collect_chunks=False):
    """Recording-level evaluation, batched across recordings.

    A:   softmax per chunk, majority vote over all chunks (ties -> highest mean prob)
    B/C: softmax per bag, average probability vectors over the recording's bags, argmax
    """
    model.eval()
    dev = store.data.device
    y_true, y_pred, chunk_rows = [], [], []
    if model.is_mil:
        rec_bags = [bags_by_rec[m] for m in mbids]
        G = torch.from_numpy(np.stack([store.gidx(m, b["chunk_indices"])
                                       for m, bs in zip(mbids, rec_bags) for b in bs])).to(dev)
        B = G.shape[1]
        probs, alphas = forward_all(model, store, G, max(1, args.eval_batch_chunks // B), args, device)
        if alphas is None:  # arm B: mean pooling == uniform weights
            alphas = np.full((len(G), B), 1.0 / B)
        s = 0
        for mbid, bs in zip(mbids, rec_bags):
            p, a = probs[s:s + len(bs)], alphas[s:s + len(bs)]
            s += len(bs)
            pred, true = int(p.mean(0).argmax()), rec_label[mbid]
            y_true.append(true)
            y_pred.append(pred)
            if collect_chunks:
                meta = store.meta[mbid]
                for bi, bag in enumerate(bs):
                    unit_pred = int(p[bi].argmax())
                    for ci, al in zip(bag["chunk_indices"], a[bi]):
                        chunk_rows.append((mbid, ci, meta["chunk_start_times"][ci], meta["duration"],
                                           bi, float(al), unit_pred, pred, true))
    else:
        G = torch.from_numpy(np.concatenate([store.gidx(m, np.arange(store.n_chunks(m)))
                                             for m in mbids])).to(dev)
        probs, _ = forward_all(model, store, G, args.eval_batch_chunks, args, device)
        s = 0
        for mbid in mbids:
            n = store.n_chunks(mbid)
            p = probs[s:s + n]
            s += n
            chunk_pred = p.argmax(1)
            votes = np.bincount(chunk_pred, minlength=n_classes)
            tied = np.flatnonzero(votes == votes.max())
            pred, true = int(tied[p.mean(0)[tied].argmax()]), rec_label[mbid]
            y_true.append(true)
            y_pred.append(pred)
            if collect_chunks:
                meta = store.meta[mbid]
                for ci in range(n):
                    chunk_rows.append((mbid, ci, meta["chunk_start_times"][ci], meta["duration"],
                                       -1, float("nan"), int(chunk_pred[ci]), pred, true))
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # averaged over ragas present in these recordings: identical to all-class macro-F1 when
        # every raga is present (stratified folds); grouped folds can lack a raga in test
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   labels=np.unique(y_true), zero_division=0)),
        "n_recordings": len(mbids),
        "n_ragas_present": int(len(np.unique(y_true))),
    }
    return metrics, list(zip(mbids, y_true, y_pred)), chunk_rows


def run_fold(arm, fold, folds, store, bags, rec_label, n_classes, args, out_dir, device):
    K = len(folds)
    test_f, val_f = fold, (fold + 1) % K
    train_recs = [m for k in range(K) if k not in (test_f, val_f) for m in folds[k]]

    bags_by_rec = {}
    for b in bags:
        bags_by_rec.setdefault(b["mbid"], []).append(b)
    evaluable = set(bags_by_rec)  # recordings with >= 1 bag
    val_recs = [m for m in folds[val_f] if m in evaluable]
    test_recs = [m for m in folds[test_f] if m in evaluable]

    torch.manual_seed(args.seed + fold)
    gen = torch.Generator().manual_seed(args.seed + fold)
    model = ARMS[arm](n_classes).to(device)
    if device.type == "cuda" and args.amp:
        model = model.to(memory_format=torch.channels_last)
    dev = store.data.device
    if model.is_mil:
        units = [b for m in train_recs for b in bags_by_rec.get(m, [])]
        G = torch.from_numpy(np.stack([store.gidx(b["mbid"], b["chunk_indices"]) for b in units])).to(dev)
        Y = torch.tensor([b["label"] for b in units], device=device)
        batch_size = args.bags_per_batch
    else:
        G = torch.from_numpy(np.concatenate([store.gidx(m, np.arange(store.n_chunks(m)))
                                             for m in train_recs])).to(dev)
        Y = torch.tensor([rec_label[m] for m in train_recs for _ in range(store.n_chunks(m))], device=device)
        batch_size = args.chunks_per_batch

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    crit = nn.CrossEntropyLoss()

    unseen = {rec_label[m] for m in test_recs} - {rec_label[m] for m in train_recs}
    if unseen:
        print(f"  NOTE: {len(unseen)} test raga(s) have no training recordings in this fold")
    print(f"\n=== arm {arm} fold {fold}: train {len(train_recs)} rec / {len(G)} "
          f"{'bags' if model.is_mil else 'chunks'}, val {len(val_recs)} rec, test {len(test_recs)} rec")

    best_f1, best_state, best_epoch, bad, history = -1.0, None, -1, 0, []
    for epoch in range(args.epochs):
        t0 = time.time()
        loss = train_epoch(model, store, G, Y, batch_size, opt, crit, args, gen, device)
        if args.bn_recal:
            recalibrate_bn(model, store, G, batch_size, args, device, gen)
        val, _, _ = evaluate(model, store, val_recs, bags_by_rec, rec_label, n_classes, args, device)
        sched.step(val["macro_f1"])
        lr = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "loss": loss, "val_acc": val["accuracy"],
                        "val_f1": val["macro_f1"], "lr": lr})
        improved = val["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad = val["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        print(f"  ep {epoch:02d} loss {loss:.4f} val acc {val['accuracy']:.3f} f1 {val['macro_f1']:.3f} "
              f"lr {lr:.1e} {time.time() - t0:.1f}s{' *' if improved else ''}")
        if bad >= args.patience:
            print(f"  early stop (best epoch {best_epoch})")
            break

    model.load_state_dict(best_state)
    test, rec_rows, chunk_rows = evaluate(model, store, test_recs, bags_by_rec, rec_label,
                                          n_classes, args, device, collect_chunks=True)
    test.update({"fold": fold, "val_fold": val_f, "best_epoch": best_epoch, "best_val_f1": best_f1})
    print(f"  TEST acc {test['accuracy']:.3f} macro-F1 {test['macro_f1']:.3f}")

    torch.save(best_state, os.path.join(out_dir, f"fold{fold}_model.pt"))
    with open(os.path.join(out_dir, f"fold{fold}_history.json"), "w") as f:
        json.dump(history, f, indent=1)
    with open(os.path.join(out_dir, f"fold{fold}_metrics.json"), "w") as f:
        json.dump(test, f, indent=1)
    with open(os.path.join(out_dir, f"fold{fold}_recordings.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mbid", "true", "pred"])
        w.writerows(rec_rows)
    with open(os.path.join(out_dir, f"fold{fold}_chunks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mbid", "chunk_idx", "chunk_start", "duration", "bag_idx",
                    "alpha", "unit_pred", "rec_pred", "true"])
        w.writerows(chunk_rows)
    return test


def summarize(out_dir, arm):
    per_fold = []
    for k in range(100):
        p = os.path.join(out_dir, f"fold{k}_metrics.json")
        if os.path.exists(p):
            with open(p) as f:
                per_fold.append(json.load(f))
    acc = np.array([m["accuracy"] for m in per_fold])
    f1 = np.array([m["macro_f1"] for m in per_fold])
    summ = {
        "arm": arm, "n_folds": len(per_fold),
        "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else None,
        "macro_f1_mean": float(f1.mean()), "macro_f1_std": float(f1.std(ddof=1)) if len(f1) > 1 else None,
        "per_fold": per_fold,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    return summ


def fmt(mean, std):
    return f"{100 * mean:.1f} +/- {100 * std:.1f}" if std is not None else f"{100 * mean:.1f} (1 fold)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tradition", default="hindustani", choices=["hindustani", "carnatic", "saraga_carnatic", "saraga_hindustani"])
    ap.add_argument("--feature", default="mel", choices=["mel", "pitch"])
    ap.add_argument("--protocol", default="none", choices=["none", "album", "artist"],
                    help="which split to use: none = splits/<tradition>, else splits/<tradition>_<protocol> "
                         "(from 02 --group); results go to results/<tradition>[_<protocol>]/")
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C"], choices=list(ARMS))
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="default: all")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--bags-per-batch", type=int, default=8)
    ap.add_argument("--chunks-per-batch", type=int, default=128)
    ap.add_argument("--eval-batch-chunks", type=int, default=256, help="chunks per forward pass at eval")
    ap.add_argument("--cache", default="auto", choices=["auto", "gpu", "cpu"],
                    help="where the feature tensor lives (auto: GPU if it fits with headroom)")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast (~1.7x faster). OFF by default: on the sparse pitch features "
                         "it cut fold-0 test chunk accuracy from 42%% to 23%%")
    ap.add_argument("--no-bn-recal", dest="bn_recal", action="store_false",
                    help="skip precise-BN recalibration before each evaluation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    # full fp32: TF32 gave no speed-up here (measured) and reduced precision hurt pitch features
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        args.amp = False
    if device.type == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}, bf16 autocast {'on' if args.amp else 'off'}")
    else:
        print("device: cpu (no CUDA GPU found - this will be slow)")

    tag = args.tradition if args.protocol == "none" else f"{args.tradition}_{args.protocol}"
    split_dir = os.path.join(args.splits, tag)
    with open(os.path.join(split_dir, "labels.json")) as f:
        labels = json.load(f)
    with open(os.path.join(split_dir, "bags.json")) as f:
        bags = json.load(f)["bags"]
    with open(os.path.join(split_dir, "folds.json")) as f:
        folds = json.load(f)["folds"]
    n_classes = len(labels)

    feat_dir = os.path.join(args.features, args.tradition, args.feature)
    all_recs = [m for fold in folds for m in fold]
    store = FeatureStore(feat_dir, all_recs, device, args.cache)
    rec_label = {m: labels[store.meta[m]["raga_id"]]["index"] for m in all_recs}

    # bags were built from one feature's chunk counts; make sure this feature agrees
    for b in bags:
        if max(b["chunk_indices"]) >= store.n_chunks(b["mbid"]):
            raise SystemExit(f"bag {b['bag_id']} indexes past {args.feature} chunks; "
                             f"chunk counts differ between features - rebuild splits")
    print(f"{len(all_recs)} recordings, {n_classes} classes, feature {args.feature} F={store.F}, {len(bags)} bags")

    fold_ids = args.folds if args.folds is not None else list(range(len(folds)))
    summaries = {}
    for arm in args.arms:
        out_dir = os.path.join(args.results, tag, args.feature, arm)
        os.makedirs(out_dir, exist_ok=True)
        for k in fold_ids:
            run_fold(arm, k, folds, store, bags, rec_label, n_classes, args, out_dir, device)
        summaries[arm] = summarize(out_dir, arm)

    print(f"\n{tag} / {args.feature}   (recording-level, mean +/- std over folds)")
    print(f"{'arm':<4}{'folds':>6}  {'accuracy %':>14}  {'macro-F1 %':>14}")
    for arm, s in summaries.items():
        print(f"{arm:<4}{s['n_folds']:>6}  {fmt(s['accuracy_mean'], s['accuracy_std']):>14}  "
              f"{fmt(s['macro_f1_mean'], s['macro_f1_std']):>14}")


if __name__ == "__main__":
    main()
