"""Train and evaluate one (dataset, protocol, model, setting, seed, fold) on per-clip TDMS inputs.

Split (as arm A of the pitch CNN): test = fold k, validation = fold (k + 1) % 5, training = the other three
folds of the protocol's fold column (D fold_recording, E fold_album, F fold_artist). Units = 30 s clips;
label = the recording's raga. Clips without a TDMS are never trained on; at test they get no prediction.

Models
  linear : softmax regression on the flattened 120 x 120 input, each input cell standardised with the
           training clips' mean and sd (sd floored at 1e-3).
  cnn    : TDMS-CNN. Input = 1 surface channel + 4 coordinate channels (sin, cos of 2 pi j / 120 for the
           row and the column bin), so absolute position relative to Sa is visible to every filter.
           4 blocks [Conv 3x3, circular padding (the surface is a torus) -> BatchNorm -> ReLU -> MaxPool],
           32/64/128/128 channels, pools 2, 2, 2, 3 (120 -> 60 -> 30 -> 15 -> 5; every pool tiles the torus
           exactly). Position-aware head: 1x1 conv 128 -> 32 (BN, ReLU), flatten 32 x 5 x 5 = 800,
           dropout, Linear 800 -> 128, ReLU, dropout, Linear 128 -> C. No global average pooling.

Training: Adam, cross-entropy, batch 128 clips, ReduceLROnPlateau (max, patience 5, factor 0.5) and early
stopping (patience 10, cap 100 epochs) on validation clip macro-F1; best epoch restored. BatchNorm (cnn):
running statistics recomputed as an exact average over the training clips before every evaluation
(precise BN, as arm A's recalibrate_bn), then eval mode.

Load limits (they change speed only): cuDNN autotuning off, GPU memory capped, CPU threads capped,
short pause after every training step; GPU temperature read every epoch, training pauses while it is
above --max-temp.

Writes <out>/<ds>/<protocol>/<model>_<setting>/seed<seed>/fold<k>.npz (val/test row indices and softmax
probabilities), fold<k>_history.json, fold<k>_metrics.json (written last: its presence marks the fold done).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROTOCOL_COL, WORK, clip_table, label_map, macro_f1

SETTINGS = {
    # name: (model, lr, weight_decay, dropout)
    "lin_wd1e-4": ("linear", 1e-3, 1e-4, 0.0),
    "lin_wd1e-3": ("linear", 1e-3, 1e-3, 0.0),
    "lin_wd1e-2": ("linear", 1e-3, 1e-2, 0.0),
    "lin_wd1e-1": ("linear", 1e-3, 1e-1, 0.0),  # added after the first selection picked the grid edge (1e-2)
    "lin_wd1e0": ("linear", 1e-3, 1.0, 0.0),  # added after the second selection picked the grid edge (1e-1)
    "cnn_wd1e-4_do0.3": ("cnn", 1e-3, 1e-4, 0.3),
    "cnn_wd1e-3_do0.5": ("cnn", 1e-3, 1e-3, 0.5),
}
BATCH = 128
EVAL_BATCH = 512
N_BINS = 120


def gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        t, u, m = [float(v) for v in r.stdout.strip().split(",")]
        return t, u, m
    except Exception:
        return float("nan"), float("nan"), float("nan")


def cblock(i, o, pool):
    return [nn.Conv2d(i, o, 3, padding=1, padding_mode="circular"), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.MaxPool2d(pool)]


class TDMSCNN(nn.Module):
    def __init__(self, n_classes, dropout):
        super().__init__()
        a = 2 * np.pi * np.arange(N_BINS) / N_BINS
        r = torch.tensor(a, dtype=torch.float32)[:, None].expand(N_BINS, N_BINS)
        c = torch.tensor(a, dtype=torch.float32)[None, :].expand(N_BINS, N_BINS)
        self.register_buffer("coords", torch.stack([r.sin(), r.cos(), c.sin(), c.cos()])[None])
        self.features = nn.Sequential(*cblock(5, 32, 2), *cblock(32, 64, 2), *cblock(64, 128, 2),
                                      *cblock(128, 128, 3),
                                      nn.Conv2d(128, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(32 * 5 * 5, 128),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):  # (B, 120, 120)
        x = x[:, None]
        x = torch.cat([x, self.coords.expand(len(x), -1, -1, -1)], 1)
        return self.head(self.features(x))


class Linear(nn.Module):
    def __init__(self, n_classes, mean, sd):
        super().__init__()
        self.register_buffer("mean", mean.reshape(1, -1))
        self.register_buffer("sd", sd.reshape(1, -1))
        self.fc = nn.Linear(N_BINS * N_BINS, n_classes)

    def forward(self, x):
        return self.fc((x.reshape(len(x), -1) - self.mean) / self.sd)


@torch.no_grad()
def precise_bn(model, X, idx, gen):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    model.train()
    perm = idx[torch.randperm(len(idx), generator=gen, device=idx.device)]
    for s in range(0, len(perm), BATCH):
        model(X[perm[s:s + BATCH]])
    for bn in bns:
        bn.momentum = 0.1


@torch.inference_mode()
def predict(model, X, idx):
    model.eval()
    out = [torch.softmax(model(X[idx[s:s + EVAL_BATCH]]).float(), -1) for s in range(0, len(idx), EVAL_BATCH)]
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--protocol", required=True, choices=list(PROTOCOL_COL))
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--mem-fraction", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--throttle-ms", type=float, default=10.0)
    ap.add_argument("--max-temp", type=float, default=85.0)
    ap.add_argument("--resume-temp", type=float, default=75.0)
    ap.add_argument("--out", default=os.path.join(WORK, "runs"))
    a = ap.parse_args()

    kind, lr, wd, dropout = SETTINGS[a.setting]
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    seed = a.seed + a.fold
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    ct, ok = clip_table(a.dataset)
    lab, ragas = label_map(ct)
    C = len(ragas)
    y_all = torch.tensor(ct.raga_id.map(lab).values, device=device)
    fold = ct[PROTOCOL_COL[a.protocol]].values
    okm = ct.tdms_ok.values == 1
    k, kv = a.fold, (a.fold + 1) % 5
    tr = np.flatnonzero(okm & (fold != k) & (fold != kv))
    va = np.flatnonzero(okm & (fold == kv))
    te = np.flatnonzero(okm & (fold == k))
    # split checks: no recording (and, for E / F, no album / artist) in more than one of the three parts
    group = {"D": "mbid", "E": "album_id", "F": "artist_id"}[a.protocol]
    for col in sorted({"mbid", group}):
        g = [set(ct[col].values[v]) for v in (tr, va, te)]
        assert not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2]), f"{col} shared between splits"
    X = torch.from_numpy(np.load(os.path.join(WORK, f"x_{a.dataset}.npy"))).to(device)
    tr_t, va_t, te_t = (torch.tensor(v, device=device) for v in (tr, va, te))

    if kind == "linear":
        flat = X[tr_t].reshape(len(tr), -1)
        mean, sd = flat.mean(0), flat.std(0).clamp_min(1e-3)
        del flat
        model = Linear(C, mean, sd).to(device)
    else:
        model = TDMSCNN(C, dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    crit = nn.CrossEntropyLoss()

    out_dir = os.path.join(a.out, a.dataset, a.protocol, a.setting, f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    hist, best, best_state, bad = [], -1.0, None, 0
    y_va = y_all[va_t].cpu().numpy()
    t0 = time.time()
    paused_s = 0.0
    for ep in range(1, a.epochs + 1):
        te0 = time.time()
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), generator=gen, device=device)]
        tot = torch.zeros((), device=device)
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(X[idx]), y_all[idx])
            loss.backward()
            opt.step()
            tot += loss.detach() * len(idx)
            if a.throttle_ms > 0:
                torch.cuda.synchronize()
                time.sleep(a.throttle_ms / 1000)
        precise_bn(model, X, tr_t, gen)
        pv = predict(model, X, va_t)
        f1 = macro_f1(y_va, pv.argmax(1))
        acc = 100 * float((pv.argmax(1) == y_va).mean())
        sched.step(f1)
        improved = f1 > best
        if improved:
            best, bad = f1, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
            best_ep = ep
        else:
            bad += 1
        temp, util, mem = gpu_temp()
        hist.append({"epoch": ep, "train_loss": tot.item() / len(tr), "val_f1": f1, "val_acc": acc,
                     "lr": opt.param_groups[0]["lr"], "epoch_s": time.time() - te0, "gpu_temp": temp,
                     "gpu_util": util, "gpu_mem_mb": mem})
        print(f"{a.dataset} {a.protocol} {a.setting} f{k} ep {ep} loss {hist[-1]['train_loss']:.3f} "
              f"val f1 {f1:.2f} acc {acc:.2f} lr {hist[-1]['lr']:.1e} {hist[-1]['epoch_s']:.1f}s "
              f"T {temp:.0f}C{' *' if improved else ''}", flush=True)
        if temp == temp and temp > a.max_temp:
            tp = time.time()
            print(f"GPU {temp:.0f} C > {a.max_temp:.0f} C: pausing", flush=True)
            while temp == temp and temp > a.resume_temp:
                time.sleep(20)
                temp = gpu_temp()[0]
            paused_s += time.time() - tp
        if bad >= a.patience:
            break
    train_s = time.time() - t0 - paused_s
    model.load_state_dict(best_state)
    precise_bn(model, X, tr_t, gen)  # statistics for the restored weights (deterministic up to cuDNN)
    pv = predict(model, X, va_t)
    pt = predict(model, X, te_t)
    y_te = y_all[te_t].cpu().numpy()
    np.savez_compressed(os.path.join(out_dir, f"fold{k}.npz"), val_idx=va, val_prob=pv.astype(np.float32),
                        test_idx=te, test_prob=pt.astype(np.float32))
    json.dump(hist, open(os.path.join(out_dir, f"fold{k}_history.json"), "w"), indent=1)
    met = {"dataset": a.dataset, "protocol": a.protocol, "setting": a.setting, "model": kind, "lr": lr,
           "weight_decay": wd, "dropout": dropout, "seed": a.seed, "fold": k, "val_fold": kv,
           "n_train": len(tr), "n_val": len(va), "n_test_with_tdms": len(te), "n_params": n_params,
           "best_epoch": best_ep, "epochs_run": len(hist), "best_val_f1_during_training": best,
           "val_f1_restored": macro_f1(y_va, pv.argmax(1)),
           "test_acc_with_tdms": 100 * float((pt.argmax(1) == y_te).mean()),
           "train_seconds": train_s, "paused_seconds": paused_s, "labels": ragas,
           "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0)}
    json.dump(met, open(os.path.join(out_dir, f"fold{k}_metrics.json"), "w"), indent=1)
    print(f"done: best ep {best_ep} val f1 {best:.2f} (restored {met['val_f1_restored']:.2f}) "
          f"test acc (TDMS clips) {met['test_acc_with_tdms']:.2f} {train_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
