"""Resumable driver: one process per fold; folds whose fold<k>_metrics.json exists are skipped.

Jobs (in this order):
  seeds     : selected TDMS-CNN and linear settings, seeds 142 and 242, protocols D, E, F, both datasets
  priority  : protocol D, both datasets: variant zpnc with seeds 42, 142, 242, then zpnc48 with seed 42
  ablations : protocol D, both datasets; seed 42 for every variant in --ablation-variants-42, then seeds
              142 and 242 for every variant in --ablation-variants
  extra     : zpnc48 with seeds 142 and 242
Seed 42 of the selected settings is the pilot's run (copied by s01_copy_seed42.py, never re-run).

Before each fold the driver takes the shared GPU lock (gpulock.py), waits while the GPU is above 80 C, runs
the fold, and releases the lock when the fold process ends. GPU temperature / utilisation / memory are
logged every 30 s to work/gpu_log.csv (nvidia-smi). Events go to work/driver_events.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpulock
from common import DATASETS, SEL, WORK, run_dir
from train_fold import SETTINGS, VARIANTS, gpu_temp

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER = "robustness"


def event(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(WORK, "driver_events.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(kw, flush=True)


def jobs_for(a):
    jobs = []
    if "seeds" in a.phases:
        for seed in (142, 242):
            for p in ("D", "E", "F"):
                for ds in DATASETS:
                    for st in (SEL["cnn"], SEL["linear"]):
                        jobs += [(ds, p, st, seed, k) for k in range(5)]
    if "priority" in a.phases:
        for seed in (42, 142, 242):
            for ds in DATASETS:
                jobs += [(ds, "D", f"{SEL['cnn']}_zpnc", seed, k) for k in range(5)]
        for ds in DATASETS:
            jobs += [(ds, "D", f"{SEL['cnn']}_zpnc48", 42, k) for k in range(5)]
    if "ablations" in a.phases:
        for v in a.ablation_variants_42:
            for ds in DATASETS:
                jobs += [(ds, "D", f"{SEL['cnn']}_{v}", 42, k) for k in range(5)]
        for seed in (142, 242):
            for v in a.ablation_variants:
                for ds in DATASETS:
                    jobs += [(ds, "D", f"{SEL['cnn']}_{v}", seed, k) for k in range(5)]
    if "extra" in a.phases:
        for seed in (142, 242):
            for ds in DATASETS:
                jobs += [(ds, "D", f"{SEL['cnn']}_zpnc48", seed, k) for k in range(5)]
    for j in jobs:
        assert j[2] in SETTINGS, j
    return jobs


def run_fold(ds, p, st, seed, k):
    lp = os.path.join(WORK, "logs", f"{ds}_{p}_{st}_seed{seed}_fold{k}.log")
    with open(lp, "w") as lf:
        r = subprocess.run([sys.executable, os.path.join(HERE, "train_fold.py"), "--dataset", ds, "--protocol", p,
                            "--setting", st, "--fold", str(k), "--seed", str(seed),
                            "--throttle-ms", os.environ.get("TDMS_THROTTLE_MS", "10")],
                           stdout=lf, stderr=subprocess.STDOUT,
                           env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    return r.returncode, lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="*", default=["seeds", "priority", "ablations", "extra"])
    base = ["zeropad", "nocoord", "gap", "plain", "nosqrt"]
    ap.add_argument("--ablation-variants-42", nargs="*", default=base)
    ap.add_argument("--ablation-variants", nargs="*", default=[v for v in base if v != "nosqrt"])
    a = ap.parse_args()
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    jobs = jobs_for(a)
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir(*j[:4]), f"fold{j[4]}_metrics.json"))]
    event(msg="driver start", pid=os.getpid(), n_jobs=len(jobs), n_todo=len(todo))

    log = open(os.path.join(WORK, "gpu_log.csv"), "a")
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw",
                            "--format=csv,noheader", "-l", "30"], stdout=log, stderr=subprocess.DEVNULL)
    try:
        for ds, p, st, seed, k in todo:
            waited = gpulock.acquire(OWNER, log=lambda m: event(msg=m))
            try:
                while True:
                    t = gpu_temp()[0]
                    if not (t == t and t > 80):
                        break
                    event(msg="waiting for GPU to cool", temp=t)
                    time.sleep(30)
                event(msg="start", dataset=ds, protocol=p, setting=st, seed=seed, fold=k, temp=t,
                      lock_wait_seconds=waited)
                t0 = time.time()
                rc, lp = run_fold(ds, p, st, seed, k)
                if rc != 0:
                    event(msg="fold failed, retrying once", dataset=ds, protocol=p, setting=st, seed=seed, fold=k,
                          returncode=rc, log=os.path.basename(lp))
                    time.sleep(60)
                    rc, lp = run_fold(ds, p, st, seed, k)
                event(msg="end", dataset=ds, protocol=p, setting=st, seed=seed, fold=k, returncode=rc,
                      seconds=round(time.time() - t0, 1))
            finally:
                gpulock.release()
            if rc != 0:
                sys.exit(f"fold failed: {lp}")
            time.sleep(5)
        event(msg="driver done")
    finally:
        mon.terminate()
        log.close()


if __name__ == "__main__":
    main()
