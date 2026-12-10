"""Resumable driver: one process per fold; folds whose fold<k>_metrics.json exists are skipped.

Usage:
  python run_all.py --phase select      # protocol D, every setting, both datasets
  python run_all.py --phase final --settings hmd:<lin>,<cnn> cmd:<lin>,<cnn> --protocols F E

GPU temperature / utilisation / memory are logged every 30 s to work/gpu_log.csv (nvidia-smi) while the
driver runs. Before each fold the driver waits while the GPU is above 80 C. Events go to
work/driver_events.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK
from train_fold import SETTINGS, gpu_temp

HERE = os.path.dirname(os.path.abspath(__file__))


def event(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(WORK, "driver_events.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(kw, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["select", "final"], required=True)
    ap.add_argument("--settings", nargs="*", default=[])
    ap.add_argument("--protocols", nargs="*", default=["F", "E"])
    ap.add_argument("--datasets", nargs="*", default=["hmd", "cmd"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    jobs = []
    if a.phase == "select":
        for ds in a.datasets:
            for st in SETTINGS:
                for k in range(5):
                    jobs.append((ds, "D", st, k))
    else:
        chosen = dict(s.split(":") for s in a.settings)
        for p in a.protocols:
            for ds in a.datasets:
                for st in chosen[ds].split(","):
                    for k in range(5):
                        jobs.append((ds, p, st, k))

    log = open(os.path.join(WORK, "gpu_log.csv"), "a")
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw",
                            "--format=csv,noheader", "-l", "30"], stdout=log, stderr=subprocess.DEVNULL)
    try:
        for ds, p, st, k in jobs:
            out_dir = os.path.join(WORK, "runs", ds, p, st, f"seed{a.seed}")
            if os.path.exists(os.path.join(out_dir, f"fold{k}_metrics.json")):
                continue
            while True:
                t = gpu_temp()[0]
                if not (t == t and t > 80):
                    break
                event(msg="waiting for GPU to cool", temp=t)
                time.sleep(30)
            os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
            lp = os.path.join(WORK, "logs", f"{ds}_{p}_{st}_fold{k}.log")
            event(msg="start", dataset=ds, protocol=p, setting=st, fold=k, temp=t)
            t0 = time.time()
            with open(lp, "w") as lf:
                r = subprocess.run([sys.executable, os.path.join(HERE, "train_fold.py"), "--dataset", ds,
                                    "--protocol", p, "--setting", st, "--fold", str(k), "--seed", str(a.seed)],
                                   stdout=lf, stderr=subprocess.STDOUT,
                                   env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
            event(msg="end", dataset=ds, protocol=p, setting=st, fold=k, returncode=r.returncode,
                  seconds=round(time.time() - t0, 1))
            if r.returncode != 0:
                sys.exit(f"fold failed: {lp}")
            time.sleep(5)
    finally:
        mon.terminate()
        log.close()


if __name__ == "__main__":
    main()
