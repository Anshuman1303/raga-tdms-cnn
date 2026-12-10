"""Check 1: train and evaluate one (input, dataset, protocol, setting, seed, fold) on a 120-bin 1-D pitch
distribution per 30 s clip.

Inputs (work/in1d_<input>_<ds>.npy, N x 120, sum 1 for clips with a TDMS, rows in clip-table order):
  marg : the 120-bin marginal of the clip's folded TDMS surface (c00_marginals.py)
  hist : the clip's 120-bin tonic-normalised, octave-folded pitch histogram from the pitch track (c01_pitch_hist.py)
Network input: sqrt(120 m) (square-root map scaled by the bin count, analogous to the 2-D model's
sqrt(14400 x); mean value about 0.9).

Split: as train_fold.py (test fold k, validation fold (k + 1) % 5, training = the other three folds of the
protocol's fold column; disjointness asserted in common.split). Clips without a TDMS are never trained on and
get no prediction at test.

Models
  linear : softmax regression; each of the 120 inputs standardised with the training clips' mean and sd
           (sd floored at 1e-3), as the 2-D linear baseline.
  mlp    : 120 -> 256 -> 128 -> C, ReLU, dropout after each hidden layer.
  cnn1d  : 1-D analogue of the TDMS-CNN. Input = 1 distribution channel + 2 coordinate channels (sin, cos of
           2 pi j / 120). 4 blocks [Conv1d k 3, circular padding -> BatchNorm -> ReLU -> MaxPool], 32/64/128/128
           channels, pools 2, 2, 2, 3 (120 -> 60 -> 30 -> 15 -> 5; every pool tiles the circle exactly).
           Position-aware head: 1x1 conv 128 -> 32 (BN, ReLU), flatten 32 x 5 = 160, dropout, Linear 160 -> 128,
           ReLU, dropout, Linear 128 -> C. No global average pooling.

Training (as train_fold.py): Adam lr 1e-3, cross-entropy, batch 128 clips, ReduceLROnPlateau (max, patience 5,
factor 0.5) and early stopping (patience 10, cap 100 epochs) on validation clip macro-F1, best epoch restored.
BatchNorm (cnn1d): running statistics recomputed as an exact average over the training clips before every
evaluation (precise BN), then eval mode. PyTorch seeded with seed + fold.

Writes <work>/runs1d/<input>/<ds>/<protocol>/<setting>/seed<seed>/fold<k>.npz (val/test row indices and softmax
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_BINS, WORK, clip_table, label_map, macro_f1, split

SETTINGS1D = {
    # name: (model, lr, weight_decay, dropout)
    "lin_wd1e-4": ("linear", 1e-3, 1e-4, 0.0),
    "lin_wd1e-3": ("linear", 1e-3, 1e-3, 0.0),
    "lin_wd1e-2": ("linear", 1e-3, 1e-2, 0.0),
    "lin_wd1e-1": ("linear", 1e-3, 1e-1, 0.0),
    "mlp_wd1e-4_do0.1": ("mlp", 1e-3, 1e-4, 0.1),
    "mlp_wd1e-4_do0.3": ("mlp", 1e-3, 1e-4, 0.3),
    "mlp_wd1e-3_do0.3": ("mlp", 1e-3, 1e-3, 0.3),
    "mlp_wd1e-3_do0.5": ("mlp", 1e-3, 1e-3, 0.5),
    "c1d_wd1e-4_do0.1": ("cnn1d", 1e-3, 1e-4, 0.1),
    "c1d_wd1e-4_do0.3": ("cnn1d", 1e-3, 1e-4, 0.3),
    "c1d_wd1e-3_do0.5": ("cnn1d", 1e-3, 1e-3, 0.5),
}
INPUTS = ("marg", "hist")
BATCH = 128
EVAL_BATCH = 1024


def run_dir1d(inp, ds, p, setting, seed):
    return os.path.join(WORK, "runs1d", inp, ds, p, setting, f"seed{seed}")


def gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return float(r.stdout.strip())
    except Exception:
        return float("nan")


def cblock1d(i, o, pool):
    return [nn.Conv1d(i, o, 3, padding=1, padding_mode="circular"), nn.BatchNorm1d(o), nn.ReLU(inplace=True),
            nn.MaxPool1d(pool)]


class CNN1D(nn.Module):
    def __init__(self, n_classes, dropout):
        super().__init__()
        a = torch.tensor(2 * np.pi * np.arange(N_BINS) / N_BINS, dtype=torch.float32)
        self.register_buffer("coords", torch.stack([a.sin(), a.cos()])[None])
        self.features = nn.Sequential(*cblock1d(3, 32, 2), *cblock1d(32, 64, 2), *cblock1d(64, 128, 2),
                                      *cblock1d(128, 128, 3), nn.Conv1d(128, 32, 1), nn.BatchNorm1d(32),
                                      nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(32 * 5, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):  # (B, 120)
        x = torch.cat([x[:, None], self.coords.expand(len(x), -1, -1)], 1)
        return self.head(self.features(x))


class MLP(nn.Module):
    def __init__(self, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_BINS, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(128, n_classes))

    def forward(self, x):
        return self.net(x)


class Linear(nn.Module):
    def __init__(self, n_classes, mean, sd):
        super().__init__()
        self.register_buffer("mean", mean.reshape(1, -1))
        self.register_buffer("sd", sd.reshape(1, -1))
        self.fc = nn.Linear(N_BINS, n_classes)

    def forward(self, x):
        return self.fc((x - self.mean) / self.sd)


@torch.no_grad()
def precise_bn(model, X, idx, gen):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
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


_CACHE = {}


def load_data(inp, ds):
    if (inp, ds) not in _CACHE:
        ct, ok = clip_table(ds)
        m = np.load(os.path.join(WORK, f"in1d_{inp}_{ds}.npy"))
        assert m.shape == (len(ct), N_BINS)
        _CACHE[(inp, ds)] = (ct, np.sqrt(N_BINS * np.clip(m, 0, None)).astype(np.float32))
    return _CACHE[(inp, ds)]


def run_fold(inp, ds, protocol, setting, seed, k, device="cpu", threads=2, epochs=100, patience=10,
             max_temp=85.0, resume_temp=75.0, mem_fraction=0.45, verbose=False):
    kind, lr, wd, dropout = SETTINGS1D[setting]
    out_dir = run_dir1d(inp, ds, protocol, setting, seed)
    if os.path.exists(os.path.join(out_dir, f"fold{k}_metrics.json")):
        return None
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(mem_fraction)
    sd_ = seed + k
    np.random.seed(sd_)
    torch.manual_seed(sd_)
    gen = torch.Generator(device=dev)
    gen.manual_seed(sd_)

    ct, Xn = load_data(inp, ds)
    lab, ragas = label_map(ct)
    C = len(ragas)
    y_all = torch.tensor(ct.raga_id.map(lab).values, device=dev)
    tr, va, te, kv = split(ct, protocol, k)
    X = torch.from_numpy(Xn).to(dev)
    tr_t, va_t, te_t = (torch.tensor(v, device=dev) for v in (tr, va, te))
    if kind == "linear":
        mean, sd = X[tr_t].mean(0), X[tr_t].std(0).clamp_min(1e-3)
        model = Linear(C, mean, sd).to(dev)
    elif kind == "mlp":
        model = MLP(C, dropout).to(dev)
    else:
        model = CNN1D(C, dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    crit = nn.CrossEntropyLoss()
    os.makedirs(out_dir, exist_ok=True)
    hist, best, best_state, bad, best_ep = [], -1.0, None, 0, 0
    y_va = y_all[va_t].cpu().numpy()
    t0, paused_s = time.time(), 0.0
    for ep in range(1, epochs + 1):
        te0 = time.time()
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), generator=gen, device=dev)]
        tot = torch.zeros((), device=dev)
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(X[idx]), y_all[idx])
            loss.backward()
            opt.step()
            tot += loss.detach() * len(idx)
        precise_bn(model, X, tr_t, gen)
        pv = predict(model, X, va_t)
        f1 = macro_f1(y_va, pv.argmax(1))
        acc = 100 * float((pv.argmax(1) == y_va).mean())
        sched.step(f1)
        improved = f1 > best
        if improved:
            best, bad, best_ep = f1, 0, ep
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            bad += 1
        temp = gpu_temp() if dev.type == "cuda" else float("nan")
        hist.append({"epoch": ep, "train_loss": tot.item() / len(tr), "val_f1": f1, "val_acc": acc,
                     "lr": opt.param_groups[0]["lr"], "epoch_s": time.time() - te0, "gpu_temp": temp})
        if verbose:
            print(f"{inp} {ds} {protocol} {setting} s{seed} f{k} ep {ep} loss {hist[-1]['train_loss']:.3f} "
                  f"val f1 {f1:.2f} acc {acc:.2f} lr {hist[-1]['lr']:.1e} {hist[-1]['epoch_s']:.2f}s"
                  f"{' *' if improved else ''}", flush=True)
        if temp == temp and temp > max_temp:
            tp = time.time()
            print(f"GPU {temp:.0f} C > {max_temp:.0f} C: pausing", flush=True)
            while temp == temp and temp > resume_temp:
                time.sleep(20)
                temp = gpu_temp()
            paused_s += time.time() - tp
        if bad >= patience:
            break
    train_s = time.time() - t0 - paused_s
    model.load_state_dict(best_state)
    precise_bn(model, X, tr_t, gen)
    pv = predict(model, X, va_t)
    pt = predict(model, X, te_t)
    y_te = y_all[te_t].cpu().numpy()
    np.savez_compressed(os.path.join(out_dir, f"fold{k}.npz"), val_idx=va, val_prob=pv.astype(np.float32),
                        test_idx=te, test_prob=pt.astype(np.float32))
    json.dump(hist, open(os.path.join(out_dir, f"fold{k}_history.json"), "w"), indent=1)
    met = {"input": inp, "dataset": ds, "protocol": protocol, "setting": setting, "model": kind, "lr": lr,
           "weight_decay": wd, "dropout": dropout, "seed": seed, "fold": k, "val_fold": kv,
           "n_train": len(tr), "n_val": len(va), "n_test_with_tdms": len(te), "n_params": n_params,
           "best_epoch": best_ep, "epochs_run": len(hist), "best_val_f1_during_training": best,
           "val_f1_restored": macro_f1(y_va, pv.argmax(1)),
           "test_acc_with_tdms": 100 * float((pt.argmax(1) == y_te).mean()),
           "train_seconds": train_s, "paused_seconds": paused_s, "device": device, "threads": threads,
           "labels": ragas, "torch": torch.__version__}
    json.dump(met, open(os.path.join(out_dir, f"fold{k}_metrics.json"), "w"), indent=1)
    return met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, choices=INPUTS)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--protocol", required=True, choices=["D", "E", "F"])
    ap.add_argument("--setting", required=True, choices=list(SETTINGS1D))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    met = run_fold(a.input, a.dataset, a.protocol, a.setting, a.seed, a.fold, device=a.device, threads=a.threads,
                   verbose=True)
    if met:
        print(f"done: best ep {met['best_epoch']} val f1 {met['best_val_f1_during_training']:.2f} "
              f"(restored {met['val_f1_restored']:.2f}) test acc (TDMS clips) {met['test_acc_with_tdms']:.2f} "
              f"{met['train_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
