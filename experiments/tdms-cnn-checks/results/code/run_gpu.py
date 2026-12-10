"""Resumable GPU driver for the checks: one process per fold; a fold is done when its fold<k>_metrics.json
exists (written last by the fold script); restarts skip done folds; a failed fold is retried once.

Phases (in the order given by --phases):
  c2      : check 2 step 1. Full TDMS-CNN (cnn_wd1e-4_do0.3), protocol D, seed 42, HMD and CMD, folds 0-4,
            train_fold.py --save-weights (weights of the restored best epoch kept as fold<k>_model.pt)
  c2eval  : check 2 step 2. Shift evaluation of the saved models (c2_shift_cnn.py), one process per dataset;
            done when work/shift/cnn_<ds>.csv exists
  h3sel   : check 1, 1-D CNN (h3) setting grid, protocol D, seed 42, input given by --inputs
  h3final : check 1, h3 with the selected setting (work/selected_<input>.json), D/E/F x seeds 42/142/242
Before each process the driver takes the shared GPU lock (gpulock.py, owner 'checks'), waits while the GPU is
above 80 C, runs the process and releases the lock when it ends. GPU temperature / utilisation / memory are
logged every 30 s to work/gpu_log.csv. Events go to work/driver_events.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpulock
from common import CNN2D, DATASETS, PROTOCOLS, SEEDS, WORK

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER = "checks"
PY = sys.executable


def gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return float(r.stdout.strip())
    except Exception:
        return float("nan")


def event(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(WORK, "driver_events.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(kw, flush=True)


def jobs_for(a):
    """(name, argv, done_file)"""
    jobs = []
    for ph in a.phases:
        if ph == "c2":
            for ds in DATASETS:
                for k in range(5):
                    out = os.path.join(WORK, "runs", ds, "D", CNN2D, "seed42", f"fold{k}_metrics.json")
                    jobs.append((f"c2_{ds}_D_{CNN2D}_seed42_fold{k}",
                                 [os.path.join(HERE, "train_fold.py"), "--dataset", ds, "--protocol", "D",
                                  "--setting", CNN2D, "--fold", str(k), "--seed", "42", "--save-weights",
                                  "--throttle-ms", "0"], out))
        elif ph == "c2eval":
            for ds in DATASETS:
                jobs.append((f"c2eval_{ds}", [os.path.join(HERE, "c2_shift_cnn.py"), "--dataset", ds],
                             os.path.join(WORK, "shift", f"cnn_{ds}.csv")))
        elif ph in ("h3sel", "h3final"):
            sys.path.insert(0, HERE)
            from train1d import SETTINGS1D, run_dir1d
            for inp in a.inputs:
                if ph == "h3sel":
                    combos = [(ds, "D", st, 42) for ds in DATASETS for st in SETTINGS1D if SETTINGS1D[st][0] == "cnn1d"]
                else:
                    combos = []
                    for seed in SEEDS:
                        for p in PROTOCOLS:
                            for ds in DATASETS:
                                sel = json.load(open(os.path.join(WORK, f"selected_{inp}.json")))[ds]["cnn1d"]
                                combos.append((ds, p, sel, seed))
                for ds, p, st, seed in combos:
                    for k in range(5):
                        out = os.path.join(run_dir1d(inp, ds, p, st, seed), f"fold{k}_metrics.json")
                        jobs.append((f"{ph}_{inp}_{ds}_{p}_{st}_seed{seed}_fold{k}",
                                     [os.path.join(HERE, "train1d.py"), "--input", inp, "--dataset", ds,
                                      "--protocol", p, "--setting", st, "--seed", str(seed), "--fold", str(k),
                                      "--device", "cuda"], out))
    seen, uniq = set(), []
    for j in jobs:
        if j[2] not in seen:
            seen.add(j[2])
            uniq.append(j)
    return uniq


def run_job(name, argv):
    lp = os.path.join(WORK, "logs", f"{name}.log")
    with open(lp, "w") as lf:
        r = subprocess.run([PY, *argv], stdout=lf, stderr=subprocess.STDOUT,
                           env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                                "OPENBLAS_NUM_THREADS": "4"})
    return r.returncode, lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="*", default=["c2", "c2eval"])
    ap.add_argument("--inputs", nargs="*", default=["marg"])
    a = ap.parse_args()
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    jobs = jobs_for(a)
    todo = [j for j in jobs if not os.path.exists(j[2])]
    event(msg="driver start", pid=os.getpid(), phases=a.phases, inputs=a.inputs, n_jobs=len(jobs), n_todo=len(todo))
    log = open(os.path.join(WORK, "gpu_log.csv"), "a")
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw",
                            "--format=csv,noheader", "-l", "30"], stdout=log, stderr=subprocess.DEVNULL)
    try:
        for name, argv, done in todo:
            if os.path.exists(done):
                continue
            waited = gpulock.acquire(OWNER, log=lambda m: event(msg=m))
            if os.path.exists(done):  # finished by another process while waiting for the lock
                gpulock.release()
                continue
            try:
                while True:
                    t = gpu_temp()
                    if not (t == t and t > 80):
                        break
                    event(msg="waiting for GPU to cool", temp=t)
                    time.sleep(30)
                event(msg="start", job=name, temp=t, lock_wait_seconds=waited)
                t0 = time.time()
                rc, lp = run_job(name, argv)
                if rc != 0 or not os.path.exists(done):
                    event(msg="job failed, retrying once", job=name, returncode=rc, log=os.path.basename(lp))
                    time.sleep(60)
                    rc, lp = run_job(name, argv)
                ok = rc == 0 and os.path.exists(done)
                event(msg="end", job=name, returncode=rc, ok=ok, seconds=round(time.time() - t0, 1))
            finally:
                gpulock.release()
            if not ok:
                event(msg="driver stopped: job failed twice", job=name)
                sys.exit(f"job failed: {lp}")
            time.sleep(3)
        event(msg="driver done", phases=a.phases)
    finally:
        mon.terminate()
        log.close()


if __name__ == "__main__":
    main()
