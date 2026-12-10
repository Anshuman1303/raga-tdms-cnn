"""Resumable CPU driver for check 1, models h1 (linear) and h2 (MLP), both inputs (marg, hist).

  1. grid: every linear and MLP setting, protocol D, seed 42, folds 0-4, both datasets
  2. selection (c03_select.py)
  3. final: the selected linear and MLP setting, protocols D, E, F x seeds 42, 142, 242 x folds 0-4
Folds run in this process (train1d.run_fold, CPU, --threads torch threads); a fold is done when its
fold<k>_metrics.json exists; a failed fold is retried once. Events go to work/cpu_events.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, PROTOCOLS, SEEDS, WORK
from train1d import SETTINGS1D, run_dir1d, run_fold

HERE = os.path.dirname(os.path.abspath(__file__))


def event(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(WORK, "cpu_events.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(kw, flush=True)


def do(job, threads):
    inp, ds, p, st, seed, k = job
    if os.path.exists(os.path.join(run_dir1d(inp, ds, p, st, seed), f"fold{k}_metrics.json")):
        return
    for attempt in (1, 2):
        try:
            t0 = time.time()
            m = run_fold(inp, ds, p, st, seed, k, device="cpu", threads=threads)
            event(msg="fold done", job=list(job), seconds=round(time.time() - t0, 1),
                  val_f1=m["val_f1_restored"] if m else None)
            return
        except Exception:
            event(msg="fold failed", job=list(job), attempt=attempt, error=traceback.format_exc()[-800:])
            if attempt == 2:
                raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=["marg", "hist"])
    ap.add_argument("--families", nargs="*", default=["linear", "mlp"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    event(msg="cpu driver start", pid=os.getpid(), inputs=a.inputs, families=a.families)
    for inp in a.inputs:
        for ds in DATASETS:
            for st, v in SETTINGS1D.items():
                if v[0] in a.families:
                    for k in range(5):
                        do((inp, ds, "D", st, 42, k), a.threads)
    r = subprocess.run([sys.executable, os.path.join(HERE, "c03_select.py")], capture_output=True, text=True)
    event(msg="selection", returncode=r.returncode, out=r.stdout[-3000:], err=r.stderr[-1000:])
    if r.returncode != 0:
        sys.exit("selection failed")
    for inp in a.inputs:
        sel = json.load(open(os.path.join(WORK, f"selected_{inp}.json")))
        for seed in SEEDS:
            for p in PROTOCOLS:
                for ds in DATASETS:
                    for fam in a.families:
                        for k in range(5):
                            do((inp, ds, p, sel[ds][fam], seed, k), a.threads)
    event(msg="cpu driver done")


if __name__ == "__main__":
    main()
