"""Train and evaluate one unit on the TRF clip TDMS inputs: (task, setting, seed, fold).

task thaat : one 10-class model.
task raga  : one model per thaat over that thaat's ragas (raga within thaat: the true thaat is given, as in the
             TRF pitch control, where test clips are compared only with reference clips of their own thaat,
             and as the per-thaat raga models of Majumder & Bhattacharya). All 10 models in one process.

Split (work/splits.csv): test = the fold's held-out songs (song_index == fold); validation = one training song
per raga (song-disjoint from training and test); training = the remaining training songs. For raga models the
same split restricted to the thaat's clips. Clips without a TDMS are never trained on; at test they get no
prediction.

Models and training: copied unchanged from the CompMusic TDMS-CNN pilot (train_fold.py there): settings
lin_wd1e-1 (linear softmax, Adam lr 1e-3, weight decay 1e-1) and cnn_wd1e-4_do0.3 (TDMS-CNN, Adam lr 1e-3,
weight decay 1e-4, dropout 0.3); batch 128, ReduceLROnPlateau (max, patience 5, factor 0.5), early stopping
(patience 10, cap 100 epochs) on validation clip macro-F1, best epoch restored, precise BatchNorm over the
training clips before every evaluation. PyTorch seeded with seed + fold before each model.

Writes <out>/<task>/<setting>/seed<seed>/fold<k>.npz (per model: test row indices, test probabilities,
val row indices, val probabilities), fold<k>_history.json and fold<k>_metrics.json (written last: marks the
unit done).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, clip_index, macro_f1_es, thaats

SETTINGS = {
    # name: (model, lr, weight_decay, dropout); the CompMusic-selected settings, unchanged
    "lin_wd1e-1": ("linear", 1e-3, 1e-1, 0.0),
    "cnn_wd1e-4_do0.3": ("cnn", 1e-3, 1e-4, 0.3),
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


def train_one(name, kind, lr, wd, dropout, X, y_all, tr, va, te, C, seed, device, a, log):
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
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
    hist, best, best_state, bad, best_ep = [], -1.0, None, 0, 0
    y_va = y_all[va_t].cpu().numpy()
    t0, paused_s = time.time(), 0.0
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
            if device.type == "cuda" and a.throttle_ms > 0:
                torch.cuda.synchronize()
                time.sleep(a.throttle_ms / 1000)
        precise_bn(model, X, tr_t, gen)
        pv = predict(model, X, va_t)
        f1 = macro_f1_es(y_va, pv.argmax(1))
        acc = 100 * float((pv.argmax(1) == y_va).mean())
        sched.step(f1)
        improved = f1 > best
        if improved:
            best, bad, best_ep = f1, 0, ep
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            bad += 1
        temp = gpu_temp()[0] if device.type == "cuda" else float("nan")
        hist.append({"model": name, "epoch": ep, "train_loss": tot.item() / len(tr), "val_f1": f1, "val_acc": acc,
                     "lr": opt.param_groups[0]["lr"], "epoch_s": time.time() - te0, "gpu_temp": temp})
        print(f"{name} ep {ep} loss {hist[-1]['train_loss']:.3f} val f1 {f1:.2f} acc {acc:.2f} "
              f"lr {hist[-1]['lr']:.1e} {hist[-1]['epoch_s']:.2f}s{' *' if improved else ''}", file=log, flush=True)
        if temp == temp and temp > a.max_temp:
            tp = time.time()
            while temp == temp and temp > a.resume_temp:
                time.sleep(20)
                temp = gpu_temp()[0]
            paused_s += time.time() - tp
        if bad >= a.patience:
            break
    train_s = time.time() - t0 - paused_s
    model.load_state_dict(best_state)
    precise_bn(model, X, tr_t, gen)
    pv = predict(model, X, va_t)
    pt = predict(model, X, te_t)
    info = {"model": name, "n_classes": C, "n_train": len(tr), "n_val": len(va), "n_test_with_tdms": len(te),
            "n_params": n_params, "best_epoch": best_ep, "epochs_run": len(hist),
            "best_val_f1_during_training": best, "val_f1_restored": macro_f1_es(y_va, pv.argmax(1)),
            "train_seconds": train_s, "paused_seconds": paused_s}
    return pv, pt, hist, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["thaat", "raga"])
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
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
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    seed = a.seed + a.fold

    idx = clip_index()
    sp = pd.read_csv(os.path.join(WORK, "splits.csv"))
    sp = sp[sp.fold == a.fold]
    assert list(zip(sp.song_id, sp.clip_id)) == list(zip(idx.song_id, idx.clip_id))
    role = sp.role.values
    okm = idx.tdms_ok.values == 1
    X = torch.from_numpy(np.load(os.path.join(WORK, "x_trf.npy"))).to(device)

    if a.task == "thaat":
        units = [("thaat", np.ones(len(idx), bool), idx.thaat.values)]
    else:
        units = [(f"raga:{th}", (idx.thaat == th).values, idx.raga.values) for th in thaats(idx)]

    out_dir = os.path.join(a.out, a.task, a.setting, f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    log = sys.stdout
    arrays, hist_all, infos = {}, [], []
    for name, pool, lab in units:
        labels = sorted(set(lab[pool]))
        lmap = {l: i for i, l in enumerate(labels)}
        y = np.full(len(idx), -1)
        y[pool] = [lmap[l] for l in lab[pool]]
        y_all = torch.tensor(y, device=device)
        tr = np.flatnonzero(pool & okm & (role == "train"))
        va = np.flatnonzero(pool & okm & (role == "val"))
        te = np.flatnonzero(pool & okm & (role == "test"))
        for g in ("song_id",):
            s = [set(idx[g].values[v]) for v in (tr, va, te)]
            assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]), "song shared between splits"
        assert set(idx.song_index.values[te]) <= {a.fold} and a.fold not in set(idx.song_index.values[tr])
        pv, pt, hist, info = train_one(name, kind, lr, wd, dropout, X, y_all, tr, va, te, len(labels), seed,
                                       device, a, log)
        arrays[f"{name}|val_idx"], arrays[f"{name}|val_prob"] = va, pv.astype(np.float32)
        arrays[f"{name}|test_idx"], arrays[f"{name}|test_prob"] = te, pt.astype(np.float32)
        info["labels"] = labels
        info["test_acc_with_tdms"] = 100 * float((np.array(labels)[pt.argmax(1)] == lab[te]).mean())
        infos.append(info)
        hist_all += hist
        print(f"done {name}: best ep {info['best_epoch']} val f1 {info['best_val_f1_during_training']:.2f} "
              f"test acc (TDMS clips) {info['test_acc_with_tdms']:.2f} {info['train_seconds']:.1f}s", flush=True)
    np.savez_compressed(os.path.join(out_dir, f"fold{a.fold}.npz"), **arrays)
    json.dump(hist_all, open(os.path.join(out_dir, f"fold{a.fold}_history.json"), "w"), indent=1)
    met = {"task": a.task, "setting": a.setting, "model": kind, "lr": lr, "weight_decay": wd, "dropout": dropout,
           "seed": a.seed, "torch_seed": seed, "fold": a.fold, "device": a.device, "threads": a.threads,
           "torch": torch.__version__,
           "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "train_seconds": sum(i["train_seconds"] for i in infos), "models": infos}
    json.dump(met, open(os.path.join(out_dir, f"fold{a.fold}_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
